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
from utils import list_game_images, load_move_ground_truth, show_image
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


def main():
    parser = argparse.ArgumentParser(description='Ingenious board scanner')
    parser.add_argument(
        '--stage', default='positions', choices=['board', 'grid', 'positions'],
        help='Pipeline stage to run (board=1.1, grid=1.2, positions=1.3+1.4)',
    )
    parser.add_argument(
        '--splits', nargs='+', default=['train', 'fake_test'],
        choices=['train', 'fake_test', 'test'],
    )
    parser.add_argument('--no-debug', action='store_true', help='Skip saving debug images')
    args = parser.parse_args()

    params = Parameters()
    params.save_debug = not args.no_debug

    if args.stage == 'board':
        run_board_extraction_check(params, splits=args.splits)
    elif args.stage == 'grid':
        run_hex_grid_check(params, splits=args.splits)
    elif args.stage == 'positions':
        run_positions_check(params, splits=args.splits)


if __name__ == '__main__':
    main()
