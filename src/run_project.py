"""Entry point for the Ingenious automatic score calculator."""

import argparse
import os
import sys
import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Allow running from either repo root or inside src/
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from parameters import Parameters
from utils import (
    list_game_images,
    load_move_ground_truth,
    write_move_prediction,
    write_scoreboard_mapping,
    show_image,
)
from evaluate import evaluate_predictions
from board_extraction import (
    extract_board,
    compute_border_alignment_score,
    draw_board_debug,
)
from hex_grid import (
    fit_hex_grid,
    is_adjacent,
    draw_hex_grid_debug,
    render_label_mask_debug,
)
from occupancy import (
    compute_cell_occupancy_scores,
    detect_new_piece_positions,
    draw_occupancy_debug,
)
from color_classifier import (
    build_symbol_templates,
    load_symbol_templates,
    classify_cell_color,
    draw_piece_classification_debug,
)
from scoring import (
    create_initial_board_matrix,
    apply_move_and_score,
    create_player_scores,
    update_cumulative_score,
)
from scoreboard_reader import (
    extract_scoreboard,
    detect_scoreboard_grid,
    index_scoreboard_pool,
    match_scoreboard_image,
    draw_scoreboard_debug,
)


def build_contact_sheet(tiles, cols=4, tile_size=400):
    """Arrange a list of (label, bgr_image) pairs into a single grid image."""
    if not tiles:
        return None
    header_h = 28
    cell_h = tile_size + header_h
    rows = int(np.ceil(len(tiles) / float(cols)))
    canvas = np.full((rows * cell_h, cols * tile_size, 3), 25, dtype=np.uint8)
    for idx, (label, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        resized = cv.resize(img, (tile_size, tile_size))
        y0, x0 = r * cell_h, c * tile_size
        cv.putText(
            canvas, label, (x0 + 8, y0 + 20),
            cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv.LINE_AA,
        )
        canvas[y0 + header_h:y0 + cell_h, x0:x0 + tile_size] = resized
    return canvas


def run_board_extraction_check(params, splits=('train', 'fake_test')):
    """Run Step 1.1 on all requested splits, print stats/margins, and save visual debug outputs."""
    out_root = os.path.join(params.debug_dir, 'step_1_1')
    os.makedirs(out_root, exist_ok=True)

    # Extract warped empty board as reference for border-emblem alignment scoring
    ref_img = cv.imread(params.empty_board_path)
    if ref_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, ref_corners, _ = extract_board(ref_img, params)
    if params.save_debug:
        cv.imwrite(
            os.path.join(out_root, 'empty_ref.jpg'),
            draw_board_debug(ref_img, ref_corners, ref_warped, 'empty_ref (tabla_joc_1.jpg)'),
        )

    all_records = []
    warped_accum = np.zeros((params.board_size, params.board_size, 3), dtype=np.float64)
    total_count = 0

    for split in splits:
        board_dir, _, _ = params.get_split_dirs(split)
        games = list_game_images(board_dir)
        split_out = os.path.join(out_root, split)
        if params.save_debug:
            os.makedirs(split_out, exist_ok=True)

        split_corrs = []
        split_min_corrs = []
        split_aspects = []
        split_corners = []
        warnings = []

        for game_id, moves in games.items():
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                img = cv.imread(img_path)
                warped, corners, info = extract_board(img, params)
                mean_corr, min_corr = compute_border_alignment_score(warped, ref_warped)

                split_corrs.append(mean_corr)
                split_min_corrs.append(min_corr)
                split_aspects.append(info['aspect_ratio'])
                split_corners.append(corners)

                warped_accum += warped.astype(np.float64)
                total_count += 1

                if info['area_ratio'] < params.min_board_area_ratio or mean_corr < params.min_border_corr:
                    warnings.append((tag, mean_corr, min_corr, info['aspect_ratio']))

                all_records.append({
                    'split': split,
                    'tag': tag,
                    'mean_corr': mean_corr,
                    'min_corr': min_corr,
                    'aspect': info['aspect_ratio'],
                    'warped': warped,
                })

                if params.save_debug:
                    label = '%s/%s | corr=%.4f (min=%.4f) | aspect=%.4f' % (
                        split, tag, mean_corr, min_corr, info['aspect_ratio']
                    )
                    vis = draw_board_debug(img, corners, warped, label)
                    cv.imwrite(os.path.join(split_out, tag + '.jpg'), vis)

                # if params.show_images:
                #     show_image(tag, warped, scale=0.6)

        corners_arr = np.array(split_corners)
        max_spread = float((corners_arr.max(axis=0) - corners_arr.min(axis=0)).max())
        print(
            '[%s] %d images | border_corr mean=%.4f min=%.4f (worst corner=%.4f) '
            '| aspect=[%.4f, %.4f] | max_corner_spread=%.1f px | warnings=%d'
            % (
                split, len(split_corrs),
                float(np.mean(split_corrs)), float(np.min(split_corrs)),
                float(np.min(split_min_corrs)),
                float(np.min(split_aspects)), float(np.max(split_aspects)),
                max_spread, len(warnings),
            )
        )
        if warnings:
            print('  Warnings:', warnings)

    # Report the 6 lowest border-alignment images overall
    all_records.sort(key=lambda r: r['mean_corr'])
    print('Lowest 6 border-alignment images overall:')
    for rec in all_records[:6]:
        print(
            '  %s/%s: mean_corr=%.4f, min_corner_corr=%.4f, aspect=%.4f'
            % (rec['split'], rec['tag'], rec['mean_corr'], rec['min_corr'], rec['aspect'])
        )

    if params.save_debug and total_count > 0:
        mean_board = np.clip(warped_accum / float(total_count), 0, 255).astype(np.uint8)
        cv.imwrite(os.path.join(out_root, 'mean_warped_all_%d.jpg' % total_count), mean_board)

        worst_tiles = [
            ('%s/%s c=%.4f' % (r['split'], r['tag'], r['mean_corr']), r['warped'])
            for r in all_records[:12]
        ]
        sheet = build_contact_sheet(worst_tiles, cols=4, tile_size=400)
        if sheet is not None:
            cv.imwrite(os.path.join(out_root, 'worst_12_alignments.jpg'), sheet)
        print('Saved debug images to:', out_root)


def run_hex_grid_check(params, splits=('train', 'fake_test')):
    """Run Step 1.2: calibrate the 91-cell hex grid, verify GT adjacency, and save visual overlays."""
    out_root = os.path.join(params.debug_dir, 'step_1_2')
    os.makedirs(out_root, exist_ok=True)

    ref_img = cv.imread(params.empty_board_path)
    if ref_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_img, params)
    grid = fit_hex_grid(ref_warped, params)

    print(
        '[grid] board=%dx%d | dx=%.2f px, dy=%.2f px (dy/dx=%.4f) | hex_R=%.2f px, inner_R=%.2f px (buffer=%.1f px)'
        % (
            grid['board_size'], grid['board_size'],
            grid['dx'], grid['dy'], grid['dy'] / grid['dx'],
            grid['hex_radius'], grid['inner_radius'], grid['safety_buffer_px'],
        )
    )
    print(
        '[grid] 6-corner affine fit error: mean=%.2f px, max=%.2f px | per-corner=%s'
        % (
            grid['fit_mean_err_px'],
            grid['fit_max_err_px'],
            {k: round(v, 2) for k, v in grid['fit_residuals'].items()},
        )
    )
    sample_pixels = len(grid['cell_pixels'][1][0])
    print('[grid] playable cells=%d, inner-mask pixels per cell=%d' % (len(grid['playable_ids']), sample_pixels))

    # Verify GT adjacency across all splits + build 1260x1260 mean warped board across all 120 images
    warped_accum = np.zeros((params.board_size, params.board_size, 3), dtype=np.float64)
    total_count = 0
    late_tiles = []
    spot_checks = {
        ('train', '2_10'): 'train_2_10_worst_warp.jpg',
        ('train', '3_20'): 'train_3_20.jpg',
        ('fake_test', '1_20'): 'fake_test_1_20.jpg',
    }

    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        games = list_game_images(board_dir)
        gt_total = 0
        gt_valid = 0
        gt_failures = []

        for game_id, moves in games.items():
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                img = cv.imread(img_path)
                warped, _, _ = extract_board(img, params)
                warped_accum += warped.astype(np.float64)
                total_count += 1

                if gt_dir is not None:
                    gt_path = os.path.join(gt_dir, tag + '.txt')
                    if os.path.exists(gt_path):
                        segments, _ = load_move_ground_truth(gt_path)
                        p1, p2 = segments[0][0], segments[1][0]
                        gt_total += 1
                        if p1 in grid['centers'] and p2 in grid['centers'] and is_adjacent(grid, p1, p2):
                            gt_valid += 1
                        else:
                            gt_failures.append((tag, p1, p2))

                if move_idx == 20:
                    overlay = draw_hex_grid_debug(warped, grid, show_inner_masks=True, show_ids=False)
                    late_tiles.append(('%s/%s' % (split, tag), overlay))

                if params.save_debug and (split, tag) in spot_checks:
                    label = '%s/%s | dx=%.1f px | inner=%.0f%% (buf=%.1f px)' % (
                        split, tag, grid['dx'], params.inner_mask_ratio * 100.0, grid['safety_buffer_px']
                    )
                    vis = draw_hex_grid_debug(warped, grid, show_inner_masks=True, show_ids=True, label_text=label)
                    cv.imwrite(os.path.join(out_root, spot_checks[(split, tag)]), vis)

        print('[%s] GT adjacency sanity check: %d / %d valid' % (split, gt_valid, gt_total))
        if gt_failures:
            print('  INVALID GT pairs:', gt_failures)

    if params.save_debug and total_count > 0:
        empty_label = 'empty_ref | dx=%.2f px | fit_max_err=%.2f px | inner=%.0f%%' % (
            grid['dx'], grid['fit_max_err_px'], params.inner_mask_ratio * 100.0
        )
        cv.imwrite(
            os.path.join(out_root, 'grid_on_empty_ref.jpg'),
            draw_hex_grid_debug(ref_warped, grid, show_inner_masks=True, show_ids=True, label_text=empty_label),
        )

        mean_board = np.clip(warped_accum / float(total_count), 0, 255).astype(np.uint8)
        mean_label = 'mean of all %d warped boards (%dx%d) + hex grid' % (
            total_count, params.board_size, params.board_size
        )
        cv.imwrite(
            os.path.join(out_root, 'grid_on_mean_%d.jpg' % total_count),
            draw_hex_grid_debug(mean_board, grid, show_inner_masks=True, show_ids=True, label_text=mean_label),
        )

        cv.imwrite(os.path.join(out_root, 'grid_label_mask.jpg'), render_label_mask_debug(grid))

        sheet = build_contact_sheet(late_tiles, cols=3, tile_size=500)
        if sheet is not None:
            cv.imwrite(os.path.join(out_root, 'grid_on_late_games.jpg'), sheet)

        print('Saved Step 1.2 debug images to:', out_root)


def save_occupancy_margin_plot(out_path, empty_scores, occupied_scores, move_margins, thresh):
    """Save a 2-panel plot of cell-level empty vs occupied scores and move-level margins."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    bins = np.linspace(0.0, 1.0, 51)
    axes[0].hist(empty_scores, bins=bins, color='#4c78a8', alpha=0.8, label='Empty (n=%d)' % len(empty_scores))
    axes[0].hist(occupied_scores, bins=bins, color='#e45756', alpha=0.8, label='Occupied (n=%d)' % len(occupied_scores))
    axes[0].axvline(thresh, color='black', linestyle='--', linewidth=1.5, label='Threshold = %.2f' % thresh)
    axes[0].set_title('Cell occupancy score (non-white ratio in 70% inner hex)')
    axes[0].set_xlabel('Score')
    axes[0].set_ylabel('Cell count')
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    sorted_m = sorted(move_margins)
    axes[1].plot(range(1, len(sorted_m) + 1), sorted_m, color='#2ca02c', linewidth=2)
    axes[1].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[1].set_title('Move-level cell margin across all %d moves (sorted)' % len(sorted_m))
    axes[1].set_xlabel('Move rank (tightest -> widest)')
    axes[1].set_ylabel('min(new pair) - max(other empty)')
    axes[1].set_ylim(-0.05, 1.0)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def run_positions_check(params, splits=('train', 'fake_test')):
    """Run Steps 1.3 + 1.4: cell occupancy & new adjacent pair detection across all splits."""
    out_root = os.path.join(params.debug_dir, 'step_1_3_4')
    os.makedirs(out_root, exist_ok=True)

    ref_img = cv.imread(params.empty_board_path)
    if ref_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_img, params)
    grid = fit_hex_grid(ref_warped, params)

    all_empty_scores = []
    all_occ_scores = []
    all_empty_dark = []
    all_occ_dark = []
    all_records = []
    fake_test_tiles = []

    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        games = list_game_images(board_dir)

        total_moves = 0
        pos_correct = 0
        exact_set_ok = 0
        first_move_ok = 0
        first_move_total = 0
        failed_moves = []

        for game_id, moves in games.items():
            occupied_prev = set()
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                img = cv.imread(img_path)
                warped, _, _ = extract_board(img, params)
                scores, dark_ratios = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, info = detect_new_piece_positions(
                    scores, occupied_prev, grid, params, move_idx=move_idx
                )

                gt_pair = None
                is_ok = True
                if gt_dir is not None:
                    gt_path = os.path.join(gt_dir, tag + '.txt')
                    if os.path.exists(gt_path):
                        segments, _ = load_move_ground_truth(gt_path)
                        gt_pair = tuple(sorted([segments[0][0], segments[1][0]]))
                        is_ok = (pred_pair == gt_pair)

                total_moves += 1
                if is_ok:
                    pos_correct += 1
                else:
                    failed_moves.append((tag, pred_pair, gt_pair, info['cell_margin']))

                if info['exact_set_ok']:
                    exact_set_ok += 1
                if move_idx == 1:
                    first_move_total += 1
                    if info['touches_printed']:
                        first_move_ok += 1

                # Record cell-level score distributions against the updated board state
                occupied_now = set(occupied_prev) | set(pred_pair)
                for cid in grid['playable_ids']:
                    if cid in occupied_now:
                        all_occ_scores.append(scores[cid])
                        all_occ_dark.append(dark_ratios[cid])
                    else:
                        all_empty_scores.append(scores[cid])
                        all_empty_dark.append(dark_ratios[cid])

                record = {
                    'split': split,
                    'tag': tag,
                    'pred_pair': pred_pair,
                    'gt_pair': gt_pair,
                    'ok': is_ok,
                    'cell_margin': info['cell_margin'],
                    'pair_margin': info['pair_margin'],
                    'cell_scores': info['cell_scores'],
                    'other_free_max': info['other_free_max'],
                    'exact_set_ok': info['exact_set_ok'],
                    'warped': warped,
                    'scores': scores,
                    'occupied_prev': set(occupied_prev),
                }
                all_records.append(record)

                if split == 'fake_test' and params.save_debug:
                    overlay = draw_occupancy_debug(
                        warped, grid, scores, occupied_prev, pred_pair, gt_pair=gt_pair
                    )
                    fake_test_tiles.append(
                        ('m%02d %s m=%.2f' % (move_idx, pred_pair, info['cell_margin']), overlay)
                    )

                # Advance predicted game state (never peeking at GT)
                occupied_prev = occupied_now

        split_recs = [r for r in all_records if r['split'] == split]
        min_cm = min(r['cell_margin'] for r in split_recs)
        med_cm = float(np.median([r['cell_margin'] for r in split_recs]))
        min_pm = min(r['pair_margin'] for r in split_recs)
        print(
            '[%s] Positions: %3d / %3d (%.1f%%) | exact_occ_set: %d / %d | first_move_rule: %d / %d '
            '| cell_margin min=%.4f med=%.4f | pair_margin min=%.4f'
            % (
                split, pos_correct, total_moves, 100.0 * pos_correct / max(1, total_moves),
                exact_set_ok, total_moves, first_move_ok, first_move_total,
                min_cm, med_cm, min_pm,
            )
        )
        if failed_moves:
            print('  FAILED MOVES:', failed_moves)

    print(
        '[cells] non_white (n_emp=%d, n_occ=%d): emp_max=%.4f | occ_min=%.4f | GAP=%.4f'
        % (
            len(all_empty_scores), len(all_occ_scores),
            max(all_empty_scores), min(all_occ_scores),
            min(all_occ_scores) - max(all_empty_scores),
        )
    )
    print(
        '[cells] dark_gray (g<%d):               emp_max=%.4f | occ_min=%.4f | GAP=%.4f'
        % (
            params.occ_gray_thresh,
            max(all_empty_dark), min(all_occ_dark),
            min(all_occ_dark) - max(all_empty_dark),
        )
    )

    all_records.sort(key=lambda r: r['cell_margin'])
    print('Tightest 6 move margins overall:')
    for rec in all_records[:6]:
        print(
            '  %s/%s: pred=%s gt=%s | scores=(%.3f, %.3f) vs other_max=%.3f | cell_margin=%.4f | pair_margin=%.4f'
            % (
                rec['split'], rec['tag'], rec['pred_pair'], rec['gt_pair'],
                rec['cell_scores'][0], rec['cell_scores'][1], rec['other_free_max'],
                rec['cell_margin'], rec['pair_margin'],
            )
        )

    if params.save_debug and all_records:
        worst_tiles = []
        for rec in all_records[:12]:
            ov = draw_occupancy_debug(
                rec['warped'], grid, rec['scores'], rec['occupied_prev'],
                rec['pred_pair'], gt_pair=rec['gt_pair'],
            )
            lbl = '%s/%s %s m=%.2f' % (rec['split'], rec['tag'], rec['pred_pair'], rec['cell_margin'])
            worst_tiles.append((lbl, ov))
        sheet = build_contact_sheet(worst_tiles, cols=4, tile_size=420)
        if sheet is not None:
            cv.imwrite(os.path.join(out_root, 'worst_12_margins.jpg'), sheet)

        # Save full-res overlay of the single tightest-margin move
        tightest = all_records[0]
        t_label = 'TIGHTEST: %s/%s pred=%s gt=%s | scores=(%.3f,%.3f) other_max=%.3f margin=%.3f' % (
            tightest['split'], tightest['tag'], tightest['pred_pair'], tightest['gt_pair'],
            tightest['cell_scores'][0], tightest['cell_scores'][1],
            tightest['other_free_max'], tightest['cell_margin'],
        )
        cv.imwrite(
            os.path.join(out_root, 'tightest_margin.jpg'),
            draw_occupancy_debug(
                tightest['warped'], grid, tightest['scores'], tightest['occupied_prev'],
                tightest['pred_pair'], gt_pair=tightest['gt_pair'], label_text=t_label,
            ),
        )

        if fake_test_tiles:
            ft_sheet = build_contact_sheet(fake_test_tiles, cols=5, tile_size=340)
            if ft_sheet is not None:
                cv.imwrite(os.path.join(out_root, 'fake_test_all_20.jpg'), ft_sheet)

        save_occupancy_margin_plot(
            os.path.join(out_root, 'occupancy_margins.png'),
            all_empty_scores, all_occ_scores,
            [r['cell_margin'] for r in all_records],
            params.occ_score_thresh,
        )
        print('Saved Step 1.3 & 1.4 debug outputs to:', out_root)


def save_templates_preview(out_path, templates, counts, color_order):
    """Save a 1x6 enlarged preview of the averaged grayscale symbol templates."""
    fig, axes = plt.subplots(1, len(color_order), figsize=(12, 2.5))
    for ax, col in zip(axes, color_order):
        ax.imshow(templates[col], cmap='gray', vmin=0, vmax=255)
        cnt = counts.get(col, 0) if counts else 0
        title = '%s (n=%d)' % (col, cnt) if cnt else col
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')
    plt.suptitle('Averaged 45x45 Grayscale Symbol Templates (from train)', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def save_color_margin_plot(out_path, seg_records, color_order):
    """Save a 2-panel plot: HSV margin per color and sorted fused margin across all new segments."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    by_col = [[r['hsv_margin'] for r in seg_records if r['pred'] == c] for c in color_order]
    axes[0].boxplot(by_col, tick_labels=color_order, patch_artist=True)
    axes[0].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[0].set_title('Gate 1 (HSV inRange) margin per color (n=%d new segments)' % len(seg_records))
    axes[0].set_xlabel('Predicted color')
    axes[0].set_ylabel('top1_ratio - top2_ratio')
    axes[0].grid(alpha=0.25)

    sorted_fm = sorted(r['fused_margin'] for r in seg_records)
    axes[1].plot(range(1, len(sorted_fm) + 1), sorted_fm, color='#2ca02c', linewidth=2)
    axes[1].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[1].set_title('Fused (A + T) z-score margin across all %d segments' % len(sorted_fm))
    axes[1].set_xlabel('Segment rank (tightest -> widest)')
    axes[1].set_ylabel('top1_fused - top2_fused')
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def render_segment_card(rec, size=240):
    """Render a zoomed 81x81 cell patch with Gate 1, Gate 2, and fused classification details."""
    patch_vis = cv.resize(rec['patch'], (size, size), interpolation=cv.INTER_NEAREST)
    # Draw sampling circle (radius 28 in 81x81) to show exact HSV voting region
    scale = size / float(rec['patch'].shape[0])
    cv.circle(patch_vis, (size // 2, size // 2), int(round(28 * scale)), (0, 255, 0), 1, cv.LINE_AA)

    footer = np.full((74, size, 3), 25, dtype=np.uint8)
    status_col = (0, 230, 0) if rec['ok'] else (0, 0, 255)
    line1 = '%s/%s c%d: %s (GT:%s)' % (rec['split'][:2], rec['tag'], rec['cid'], rec['pred'], rec['gt'] or '?')
    line2 = 'A:%s(%.2f) > %s | m=%.2f' % (rec['pred_hsv'], rec['hsv_top1'], rec['hsv_top2'], rec['hsv_margin'])
    line3 = 'T:%s(%.2f) | fm=%.2f %s' % (
        rec['pred_shape'], rec['shape_top1'], rec['fused_margin'],
        'OK' if rec['group_agree'] else 'DIFF!',
    )
    cv.putText(footer, line1, (6, 20), cv.FONT_HERSHEY_SIMPLEX, 0.48, status_col, 1, cv.LINE_AA)
    cv.putText(footer, line2, (6, 43), cv.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv.LINE_AA)
    cv.putText(footer, line3, (6, 65), cv.FONT_HERSHEY_SIMPLEX, 0.45, (180, 235, 255), 1, cv.LINE_AA)
    return np.vstack([patch_vis, footer])


def run_colors_check(params, splits=('train', 'fake_test'), rebuild_templates=False):
    """Run Step 1.5: end-to-end Part 1 detection (positions + A+T double-gate colors)."""
    out_root = os.path.join(params.debug_dir, 'step_1_5')
    os.makedirs(out_root, exist_ok=True)

    ref_img = cv.imread(params.empty_board_path)
    if ref_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_img, params)
    grid = fit_hex_grid(ref_warped, params)

    tpl_files_exist = all(
        os.path.exists(os.path.join(params.templates_dir, '%s.png' % c))
        for c in params.color_order
    )
    tpl_counts = None
    if rebuild_templates or not tpl_files_exist:
        print('[templates] Building 6 averaged 45x45 grayscale templates from train...')
        templates, tpl_counts = build_symbol_templates(params, grid, save=True)
        print('[templates] Saved to %s | counts=%s' % (params.templates_dir, tpl_counts))
    else:
        templates = load_symbol_templates(params)
        print('[templates] Loaded 6 templates from %s' % params.templates_dir)

    if params.save_debug:
        save_templates_preview(
            os.path.join(out_root, 'templates_preview.png'),
            templates, tpl_counts, params.color_order,
        )

    all_seg_records = []
    fake_test_tiles = []

    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        games = list_game_images(board_dir)

        total_moves = 0
        pos_ok = 0
        col_move_ok = 0
        seg_ok = 0
        seg_total = 0
        group_agree_cnt = 0
        exact_agree_cnt = 0
        failed_moves = []

        # Also check all occupied cells across every board as an extra stress test
        all_occ_ok = 0
        all_occ_total = 0

        for game_id, moves in games.items():
            occupied_prev = set()
            gt_board_state = {}
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                occ_scores, _ = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, _ = detect_new_piece_positions(
                    occ_scores, occupied_prev, grid, params, move_idx=move_idx
                )

                pred_segments = []
                seg_infos = []
                for cid in pred_pair:
                    pred_col, cinfo = classify_cell_color(warped, cid, grid, templates, params)
                    pred_segments.append((cid, pred_col))
                    seg_infos.append((cid, pred_col, cinfo))

                gt_segments = None
                move_pos_ok = True
                move_col_ok = True
                if gt_dir is not None:
                    gt_path = os.path.join(gt_dir, tag + '.txt')
                    if os.path.exists(gt_path):
                        gt_segments, _ = load_move_ground_truth(gt_path)
                        gt_segments = sorted(gt_segments, key=lambda x: x[0])
                        for gp, gc in gt_segments:
                            gt_board_state[gp] = gc
                        move_pos_ok = ([p for p, _ in pred_segments] == [p for p, _ in gt_segments])
                        move_col_ok = ([c for _, c in pred_segments] == [c for _, c in gt_segments])

                total_moves += 1
                pos_ok += int(move_pos_ok)
                col_move_ok += int(move_col_ok)
                if not (move_pos_ok and move_col_ok):
                    failed_moves.append((tag, pred_segments, gt_segments))

                gt_map = dict(gt_segments) if gt_segments is not None else {}
                for cid, pred_col, cinfo in seg_infos:
                    gt_col = gt_map.get(cid)
                    is_seg_ok = (gt_col is None) or (pred_col == gt_col)
                    seg_total += 1
                    seg_ok += int(is_seg_ok)
                    group_agree_cnt += int(cinfo['gates_group_agree'])
                    exact_agree_cnt += int(cinfo['gates_exact_agree'])

                    all_seg_records.append({
                        'split': split,
                        'tag': tag,
                        'cid': cid,
                        'pred': pred_col,
                        'gt': gt_col,
                        'ok': is_seg_ok,
                        'pred_hsv': cinfo['pred_hsv'],
                        'pred_shape': cinfo['pred_shape'],
                        'hsv_top1': cinfo['hsv_top1'],
                        'hsv_top2': cinfo['hsv_top2_label'],
                        'hsv_margin': cinfo['hsv_margin'],
                        'shape_top1': cinfo['shape_top1'],
                        'fused_margin': cinfo['fused_margin'],
                        'fused_top2': cinfo['fused_top2_label'],
                        'group_agree': cinfo['gates_group_agree'],
                        'patch': cinfo['patch'],
                    })

                # Extra check on every occupied cell on this board against GT state
                for occ_cid, occ_gt_col in gt_board_state.items():
                    occ_pred, _ = classify_cell_color(warped, occ_cid, grid, templates, params)
                    all_occ_total += 1
                    all_occ_ok += int(occ_pred == occ_gt_col)

                if split == 'fake_test' and params.save_debug:
                    ov = draw_piece_classification_debug(
                        warped, grid, occupied_prev, pred_segments, gt_segments=gt_segments
                    )
                    lbl = 'm%02d %d:%s %d:%s' % (
                        move_idx,
                        pred_segments[0][0], pred_segments[0][1],
                        pred_segments[1][0], pred_segments[1][1],
                    )
                    fake_test_tiles.append((lbl, ov))

                occupied_prev = set(occupied_prev) | set(pred_pair)

        split_segs = [r for r in all_seg_records if r['split'] == split]
        min_hm = min(r['hsv_margin'] for r in split_segs)
        min_ht1 = min(r['hsv_top1'] for r in split_segs)
        min_fm = min(r['fused_margin'] for r in split_segs)
        med_fm = float(np.median([r['fused_margin'] for r in split_segs]))
        print(
            '[%s] Moves pos=%d/%d (%.1f%%) col=%d/%d (%.1f%%) | New segs=%d/%d | All occ cells=%d/%d (%.2f%%)'
            % (
                split, pos_ok, total_moves, 100.0 * pos_ok / max(1, total_moves),
                col_move_ok, total_moves, 100.0 * col_move_ok / max(1, total_moves),
                seg_ok, seg_total, all_occ_ok, all_occ_total,
                100.0 * all_occ_ok / max(1, all_occ_total),
            )
        )
        print(
            '[%s] Margins: hsv_top1_min=%.3f | hsv_margin_min=%.3f | fused_margin min=%.2f med=%.2f '
            '| gate_group_agree=%d/%d (%.1f%%)'
            % (
                split, min_ht1, min_hm, min_fm, med_fm,
                group_agree_cnt, seg_total, 100.0 * group_agree_cnt / max(1, seg_total),
            )
        )
        if failed_moves:
            print('  FAILED MOVES:', failed_moves)

    # Tightest 6 newly placed segments overall
    all_seg_records.sort(key=lambda r: r['fused_margin'])
    print('Tightest 6 newly placed segments overall (by fused margin):')
    for rec in all_seg_records[:6]:
        print(
            '  %s/%s cell=%2d: pred=%s gt=%s | A:%s(%.3f) vs %s (m=%.3f) | T:%s(%.3f) | fused_m=%.2f (2nd=%s) | grp_agree=%s'
            % (
                rec['split'], rec['tag'], rec['cid'], rec['pred'], rec['gt'],
                rec['pred_hsv'], rec['hsv_top1'], rec['hsv_top2'], rec['hsv_margin'],
                rec['pred_shape'], rec['shape_top1'], rec['fused_margin'], rec['fused_top2'],
                rec['group_agree'],
            )
        )

    if params.save_debug and all_seg_records:
        # Build 3x4 grid of the 12 tightest segment cards
        cards = [render_segment_card(r, size=240) for r in all_seg_records[:12]]
        rows_img = []
        for row_i in range(0, len(cards), 4):
            row_cards = cards[row_i:row_i + 4]
            while len(row_cards) < 4:
                row_cards.append(np.full_like(cards[0], 25))
            rows_img.append(np.hstack(row_cards))
        cv.imwrite(os.path.join(out_root, 'worst_12_color_margins.jpg'), np.vstack(rows_img))

        save_color_margin_plot(
            os.path.join(out_root, 'color_margins.png'),
            all_seg_records, params.color_order,
        )

        if fake_test_tiles:
            ft_sheet = build_contact_sheet(fake_test_tiles, cols=5, tile_size=340)
            if ft_sheet is not None:
                cv.imwrite(os.path.join(out_root, 'fake_test_all_20_colors.jpg'), ft_sheet)

        print('Saved Step 1.5 debug outputs to:', out_root)


def run_score_check(params, splits=('train', 'fake_test')):
    """Run Steps 2.1-2.3: pure-logic GT scoring check + end-to-end Part 1 + move scoring."""
    ref_img = cv.imread(params.empty_board_path)
    if ref_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_img, params)
    grid = fit_hex_grid(ref_warped, params)
    templates = load_symbol_templates(params)

    # 1) Pure logic validation directly on ground-truth positions & colors
    print('=== 1. Pure scoring-logic validation on GT inputs ===')
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        if gt_dir is None:
            continue
        games = list_game_images(board_dir)
        ok = 0
        total = 0
        max_cum = 0
        fails = []
        game1_history = []

        for game_id, moves in games.items():
            board = create_initial_board_matrix(params.hex_board_radius)
            player_scores = create_player_scores(params.color_order)
            for move_idx, _ in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                gt_segs, gt_score_tokens = load_move_ground_truth(os.path.join(gt_dir, tag + '.txt'))
                pts_by_col, pred_tokens = apply_move_and_score(
                    board, gt_segs, grid, params.color_order, radius=params.hex_board_radius
                )
                player_id, cum_vec = update_cumulative_score(
                    player_scores, move_idx, pts_by_col, params.color_order,
                    max_track=params.max_score_track,
                )
                max_cum = max(max_cum, max(cum_vec))
                total += 1
                if pred_tokens == gt_score_tokens:
                    ok += 1
                else:
                    fails.append((tag, pred_tokens, gt_score_tokens))

                if split == 'train' and game_id == 1 and move_idx <= 8:
                    game1_history.append((move_idx, player_id, pred_tokens, cum_vec))

        print('[%s GT-logic] Move scores: %d / %d (%.1f%%) | max cumulative score=%d'
              % (split, ok, total, 100.0 * ok / max(1, total), max_cum))
        if fails:
            print('  FAILED SCORES:', fails)
        if game1_history:
            print('  Train Game 1 moves 1-8 (compare with Tema1.pdf pp.6-8):')
            for midx, pid, toks, vec in game1_history:
                print('    move %d (P%d): %-8s -> t%d = %s' % (midx, pid, ' '.join(toks), pid, vec))

    # 2) Full end-to-end Part 1 detections -> Part 2 scoring -> write txt files -> evaluate
    print('\n=== 2. End-to-end (CV detection + scoring) evaluation ===')
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        pred_dir = os.path.join(params.predictions_dir, split)
        os.makedirs(pred_dir, exist_ok=True)
        games = list_game_images(board_dir)

        for game_id, moves in games.items():
            board = create_initial_board_matrix(params.hex_board_radius)
            player_scores = create_player_scores(params.color_order)
            occupied_prev = set()

            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                occ_scores, _ = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, _ = detect_new_piece_positions(
                    occ_scores, occupied_prev, grid, params, move_idx=move_idx
                )
                pred_segments = []
                for cid in pred_pair:
                    pred_col, _ = classify_cell_color(warped, cid, grid, templates, params)
                    pred_segments.append((cid, pred_col))

                pts_by_col, pred_tokens = apply_move_and_score(
                    board, pred_segments, grid, params.color_order, radius=params.hex_board_radius
                )
                update_cumulative_score(
                    player_scores, move_idx, pts_by_col, params.color_order,
                    max_track=params.max_score_track,
                )

                write_move_prediction(
                    os.path.join(pred_dir, tag + '.txt'), pred_segments, pred_tokens
                )
                occupied_prev = set(occupied_prev) | set(pred_pair)

        if gt_dir is not None:
            evaluate_predictions(pred_dir, board_dir, gt_dir, split_name=split)


def run_full_pipeline(params, splits=('train', 'fake_test'), out_dir_override=None, rebuild_templates=False):
    """Run the complete end-to-end pipeline (Steps 1.1-2.5) and write submission txt files."""
    # 1. Calibrate hex grid from empty board
    ref_board_img = cv.imread(params.empty_board_path)
    if ref_board_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_board_img, params)
    grid = fit_hex_grid(ref_warped, params)

    # 2. Load (or build) the 6 symbol templates
    tpl_ok = all(
        os.path.exists(os.path.join(params.templates_dir, '%s.png' % c))
        for c in params.color_order
    )
    if rebuild_templates or not tpl_ok:
        templates, _ = build_symbol_templates(params, grid, save=True)
    else:
        templates = load_symbol_templates(params)

    # 3. Calibrate 6x19 scoreboard grid from empty scoreboard
    ref_sb_img = cv.imread(params.empty_scoreboard_path)
    if ref_sb_img is None:
        raise FileNotFoundError('Missing empty scoreboard: %s' % params.empty_scoreboard_path)
    ref_sb_warped, _, _ = extract_scoreboard(ref_sb_img, params)
    sb_grid = detect_scoreboard_grid(ref_sb_warped, params)

    out_debug = os.path.join(params.debug_dir, 'step_2_4')
    if params.save_debug:
        os.makedirs(out_debug, exist_ok=True)
        cv.imwrite(
            os.path.join(out_debug, 'scoreboard_grid_ref.jpg'),
            draw_scoreboard_debug(
                ref_sb_warped, sb_grid, (0, 0, 0, 0, 0, 0), params.color_order,
                label_text='empty ref (tabla_scor_1.jpg)',
            ),
        )

    for split in splits:
        board_dir, score_dir, gt_dir = params.get_split_dirs(split)
        pred_dir = out_dir_override if out_dir_override else os.path.join(params.predictions_dir, split)
        os.makedirs(pred_dir, exist_ok=True)

        # Scan this split's table-scor/ folder ONCE (never hardcoded across splits)
        print('\n[%s] Indexing scoreboard pool in %s ...' % (split, score_dir))
        pool = index_scoreboard_pool(score_dir, sb_grid, params)
        recs = sorted(pool['file_records'], key=lambda r: r['min_margin'])
        worst = recs[0]
        print(
            '[%s] Indexed %d scoreboards -> %d unique vectors | collisions=%d | '
            'tightest col margin=%.1f (ratio=%.2fx) on %s %s'
            % (
                split, pool['total_images'], pool['unique_vectors'], len(pool['collisions']),
                worst['min_margin'], worst['min_ratio'], worst['filename'], worst['vector'],
            )
        )
        if pool['collisions']:
            print('  Scoreboard vector collisions:', pool['collisions'])

        if params.save_debug and split == splits[0]:
            # Save a crisp row of the 8 tightest-margin scoreboards for eye check
            cards = []
            for r in recs[:8]:
                lbl = '%s %s m=%.0f' % (r['filename'][:-4], ''.join(str(x) for x in r['vector']), r['min_margin'])
                vis = draw_scoreboard_debug(r['warped'], sb_grid, r['vector'], params.color_order, label_text=lbl)
                cards.append(cv.resize(vis, (240, 620)))
            grid_vis = np.vstack([np.hstack(cards[:4]), np.hstack(cards[4:8])])
            cv.imwrite(os.path.join(out_debug, 'worst_8_scoreboards.jpg'), grid_vis)
            print('  Saved Step 2.4 debug visuals to:', out_debug)

        games = list_game_images(board_dir)
        non_exact_matches = []

        for game_id, moves in games.items():
            board = create_initial_board_matrix(params.hex_board_radius)
            player_scores = create_player_scores(params.color_order)
            occupied_prev = set()
            mapping_pairs = []

            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                occ_scores, _ = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, _ = detect_new_piece_positions(
                    occ_scores, occupied_prev, grid, params, move_idx=move_idx
                )
                pred_segments = []
                for cid in pred_pair:
                    pred_col, _ = classify_cell_color(warped, cid, grid, templates, params)
                    pred_segments.append((cid, pred_col))

                pts_by_col, pred_tokens = apply_move_and_score(
                    board, pred_segments, grid, params.color_order, radius=params.hex_board_radius
                )
                _, cum_vec = update_cumulative_score(
                    player_scores, move_idx, pts_by_col, params.color_order,
                    max_track=params.max_score_track,
                )

                sb_fname, exact, l1_dist = match_scoreboard_image(cum_vec, pool)
                if not exact:
                    non_exact_matches.append((tag, cum_vec, sb_fname, l1_dist))

                write_move_prediction(
                    os.path.join(pred_dir, tag + '.txt'), pred_segments, pred_tokens
                )
                mapping_pairs.append((tag + '.jpg', sb_fname))
                occupied_prev = set(occupied_prev) | set(pred_pair)

            write_scoreboard_mapping(
                os.path.join(pred_dir, '%d_mapare_table_scor.txt' % game_id), mapping_pairs
            )

        if non_exact_matches:
            print('[%s] WARNING: %d moves had no exact scoreboard match: %s'
                  % (split, len(non_exact_matches), non_exact_matches[:10]))
        else:
            print('[%s] All moves matched an exact scoreboard vector in the pool!' % split)

        print('[%s] Predictions written to: %s' % (split, pred_dir))
        if gt_dir is not None:
            evaluate_predictions(pred_dir, board_dir, gt_dir, split_name=split)


def main():
    parser = argparse.ArgumentParser(description='Ingenious board scanner')
    parser.add_argument(
        '--stage', default='all', choices=['board', 'grid', 'positions', 'colors', 'score', 'all'],
        help='Pipeline stage to run (default: all = full end-to-end Steps 1.1-2.5)',
    )
    parser.add_argument(
        '--splits', nargs='+', default=['train', 'fake_test'],
        choices=['train', 'fake_test', 'test'],
    )
    parser.add_argument(
        '--data-root', default=None,
        help='Optional dataset root containing antrenare/, evaluare/, testare/, imagini_auxiliare/',
    )
    parser.add_argument('--out-dir', default=None, help='Optional custom output directory for txt files')
    parser.add_argument('--rebuild-templates', action='store_true', help='Rebuild symbol templates from train')
    parser.add_argument('--no-debug', action='store_true', help='Skip saving debug images')
    args = parser.parse_args()

    params = Parameters(data_root=args.data_root)
    params.save_debug = not args.no_debug

    if args.stage == 'board':
        run_board_extraction_check(params, splits=args.splits)
    elif args.stage == 'grid':
        run_hex_grid_check(params, splits=args.splits)
    elif args.stage == 'positions':
        run_positions_check(params, splits=args.splits)
    elif args.stage == 'colors':
        run_colors_check(params, splits=args.splits, rebuild_templates=args.rebuild_templates)
    elif args.stage == 'score':
        run_score_check(params, splits=args.splits)
    elif args.stage == 'all':
        run_full_pipeline(
            params, splits=args.splits, out_dir_override=args.out_dir,
            rebuild_templates=args.rebuild_templates,
        )


if __name__ == '__main__':
    main()
