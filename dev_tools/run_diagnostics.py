"""Development diagnostic runner: per-step visual overlays, margin plots, and sanity checks.

Usage:
    python dev_tools/run_diagnostics.py --stage board
    python dev_tools/run_diagnostics.py --stage grid
    python dev_tools/run_diagnostics.py --stage positions
    python dev_tools/run_diagnostics.py --stage colors
    python dev_tools/run_diagnostics.py --stage score
    python dev_tools/run_diagnostics.py --stage scoreboard
"""

import argparse
import os
import sys
import cv2 as cv
import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TOOLS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, 'src')
for path in (SRC_DIR, TOOLS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from parameters import Parameters
from utils import list_game_images, load_move_ground_truth
from board_extraction import extract_board
from hex_grid import fit_hex_grid, is_adjacent
from occupancy import compute_cell_occupancy_scores, detect_new_piece_positions
from color_classifier import build_symbol_templates, load_symbol_templates, classify_cell_color
from scoring import (
    create_initial_board_matrix,
    apply_move_and_score,
    create_player_scores,
    update_cumulative_score,
)
from scoreboard_reader import extract_scoreboard, detect_scoreboard_grid, index_scoreboard_pool
from visuals import (
    build_contact_sheet,
    compute_border_alignment_score,
    draw_board_debug,
    draw_hex_grid_debug,
    render_label_mask_debug,
    draw_occupancy_debug,
    save_occupancy_margin_plot,
    draw_piece_classification_debug,
    save_templates_preview,
    save_color_margin_plot,
    render_segment_card,
    draw_scoreboard_debug,
)


def _debug_root(params, step_name):
    out_dir = os.path.join(TOOLS_DIR, 'debug_output', step_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def run_board_diagnostics(params, splits=('train', 'fake_test')):
    """Step 1.1 visual & alignment check."""
    out_root = _debug_root(params, 'step_1_1')
    ref_img = cv.imread(params.empty_board_path)
    ref_warped, ref_corners, _ = extract_board(ref_img, params)
    cv.imwrite(
        os.path.join(out_root, 'empty_ref.jpg'),
        draw_board_debug(ref_img, ref_corners, ref_warped, 'empty_ref (tabla_joc_1.jpg)'),
    )

    all_records = []
    warped_accum = np.zeros((params.board_size, params.board_size, 3), dtype=np.float64)
    total_count = 0

    for split in splits:
        board_dir, _, _ = params.get_split_dirs(split)
        split_out = os.path.join(out_root, split)
        os.makedirs(split_out, exist_ok=True)

        split_corrs, split_min_corrs, split_aspects, split_corners, warnings = [], [], [], [], []
        for game_id, moves in list_game_images(board_dir).items():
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
                    'split': split, 'tag': tag,
                    'mean_corr': mean_corr, 'min_corr': min_corr,
                    'aspect': info['aspect_ratio'], 'warped': warped,
                })
                label = '%s/%s | corr=%.4f (min=%.4f) | aspect=%.4f' % (
                    split, tag, mean_corr, min_corr, info['aspect_ratio']
                )
                cv.imwrite(os.path.join(split_out, tag + '.jpg'), draw_board_debug(img, corners, warped, label))

        corners_arr = np.array(split_corners)
        max_spread = float((corners_arr.max(axis=0) - corners_arr.min(axis=0)).max())
        print(
            '[%s] %d images | border_corr mean=%.4f min=%.4f (worst corner=%.4f) '
            '| aspect=[%.4f, %.4f] | max_spread=%.1f px | warnings=%d'
            % (
                split, len(split_corrs), float(np.mean(split_corrs)), float(np.min(split_corrs)),
                float(np.min(split_min_corrs)), float(np.min(split_aspects)), float(np.max(split_aspects)),
                max_spread, len(warnings),
            )
        )

    all_records.sort(key=lambda r: r['mean_corr'])
    mean_board = np.clip(warped_accum / float(max(1, total_count)), 0, 255).astype(np.uint8)
    cv.imwrite(os.path.join(out_root, 'mean_warped_all_%d.jpg' % total_count), mean_board)
    sheet = build_contact_sheet(
        [('%s/%s c=%.4f' % (r['split'], r['tag'], r['mean_corr']), r['warped']) for r in all_records[:12]],
        cols=4, tile_size=400,
    )
    if sheet is not None:
        cv.imwrite(os.path.join(out_root, 'worst_12_alignments.jpg'), sheet)
    print('Saved Step 1.1 debug visuals to:', out_root)


def run_grid_diagnostics(params, splits=('train', 'fake_test')):
    """Step 1.2 hex grid calibration & GT adjacency check."""
    out_root = _debug_root(params, 'step_1_2')
    ref_warped, _, _ = extract_board(cv.imread(params.empty_board_path), params)
    grid = fit_hex_grid(ref_warped, params)

    print(
        '[grid] board=%dx%d | dx=%.2f px, dy=%.2f px (dy/dx=%.4f) | fit max_err=%.2f px | buffer=%.1f px'
        % (
            grid['board_size'], grid['board_size'],
            grid['dx'], grid['dy'], grid['dy'] / grid['dx'],
            grid['fit_max_err_px'], grid['safety_buffer_px'],
        )
    )

    warped_accum = np.zeros((params.board_size, params.board_size, 3), dtype=np.float64)
    total_count = 0
    late_tiles = []
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        gt_valid = gt_total = 0
        for game_id, moves in list_game_images(board_dir).items():
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                warped_accum += warped.astype(np.float64)
                total_count += 1
                if gt_dir is not None:
                    gt_path = os.path.join(gt_dir, tag + '.txt')
                    if os.path.exists(gt_path):
                        segs, _ = load_move_ground_truth(gt_path)
                        gt_total += 1
                        gt_valid += int(is_adjacent(grid, segs[0][0], segs[1][0]))
                if move_idx == 20:
                    ov = draw_hex_grid_debug(warped, grid, show_inner_masks=True, show_ids=False)
                    late_tiles.append(('%s/%s' % (split, tag), ov))
        print('[%s] GT adjacency sanity check: %d / %d valid' % (split, gt_valid, gt_total))

    cv.imwrite(
        os.path.join(out_root, 'grid_on_empty_ref.jpg'),
        draw_hex_grid_debug(ref_warped, grid, show_inner_masks=True, show_ids=True),
    )
    mean_board = np.clip(warped_accum / float(max(1, total_count)), 0, 255).astype(np.uint8)
    cv.imwrite(
        os.path.join(out_root, 'grid_on_mean_%d.jpg' % total_count),
        draw_hex_grid_debug(mean_board, grid, show_inner_masks=True, show_ids=True),
    )
    cv.imwrite(os.path.join(out_root, 'grid_label_mask.jpg'), render_label_mask_debug(grid))
    sheet = build_contact_sheet(late_tiles, cols=3, tile_size=500)
    if sheet is not None:
        cv.imwrite(os.path.join(out_root, 'grid_on_late_games.jpg'), sheet)
    print('Saved Step 1.2 debug visuals to:', out_root)


def run_positions_diagnostics(params, splits=('train', 'fake_test')):
    """Steps 1.3 & 1.4 occupancy margin plots & overlays."""
    out_root = _debug_root(params, 'step_1_3_4')
    ref_warped, _, _ = extract_board(cv.imread(params.empty_board_path), params)
    grid = fit_hex_grid(ref_warped, params)

    all_empty, all_occ, all_records, fake_tiles = [], [], [], []
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        pos_ok = total = exact_set = 0
        for game_id, moves in list_game_images(board_dir).items():
            occupied_prev = set()
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                scores, _ = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, info = detect_new_piece_positions(
                    scores, occupied_prev, grid, params, move_idx=move_idx
                )
                gt_pair = None
                ok = True
                if gt_dir is not None:
                    segs, _ = load_move_ground_truth(os.path.join(gt_dir, tag + '.txt'))
                    gt_pair = tuple(sorted([segs[0][0], segs[1][0]]))
                    ok = (pred_pair == gt_pair)
                total += 1
                pos_ok += int(ok)
                exact_set += int(info['exact_set_ok'])

                occ_now = set(occupied_prev) | set(pred_pair)
                for cid in grid['playable_ids']:
                    (all_occ if cid in occ_now else all_empty).append(scores[cid])

                all_records.append({
                    'split': split, 'tag': tag, 'pred_pair': pred_pair, 'gt_pair': gt_pair,
                    'cell_margin': info['cell_margin'], 'warped': warped,
                    'scores': scores, 'occupied_prev': set(occupied_prev),
                })
                if split == 'fake_test':
                    ov = draw_occupancy_debug(warped, grid, scores, occupied_prev, pred_pair, gt_pair=gt_pair)
                    fake_tiles.append(('m%02d %s m=%.2f' % (move_idx, pred_pair, info['cell_margin']), ov))
                occupied_prev = occ_now

        print('[%s] Positions: %d/%d | exact_occ_set: %d/%d' % (split, pos_ok, total, exact_set, total))

    print('[cells] emp_max=%.4f | occ_min=%.4f | GAP=%.4f' % (max(all_empty), min(all_occ), min(all_occ) - max(all_empty)))
    all_records.sort(key=lambda r: r['cell_margin'])
    sheet = build_contact_sheet(
        [
            ('%s/%s %s m=%.2f' % (r['split'], r['tag'], r['pred_pair'], r['cell_margin']),
             draw_occupancy_debug(r['warped'], grid, r['scores'], r['occupied_prev'], r['pred_pair'], r['gt_pair']))
            for r in all_records[:12]
        ],
        cols=4, tile_size=420,
    )
    if sheet is not None:
        cv.imwrite(os.path.join(out_root, 'worst_12_margins.jpg'), sheet)
    if fake_tiles:
        cv.imwrite(os.path.join(out_root, 'fake_test_all_20.jpg'), build_contact_sheet(fake_tiles, cols=5, tile_size=340))
    save_occupancy_margin_plot(
        os.path.join(out_root, 'occupancy_margins.png'),
        all_empty, all_occ, [r['cell_margin'] for r in all_records], params.occ_score_thresh,
    )
    print('Saved Step 1.3 & 1.4 debug visuals to:', out_root)


def run_colors_diagnostics(params, splits=('train', 'fake_test'), rebuild_templates=False):
    """Step 1.5 template previews, color margin plots, and zoomed segment cards."""
    out_root = _debug_root(params, 'step_1_5')
    ref_warped, _, _ = extract_board(cv.imread(params.empty_board_path), params)
    grid = fit_hex_grid(ref_warped, params)

    tpl_exists = all(os.path.exists(os.path.join(params.templates_dir, '%s.png' % c)) for c in params.color_order)
    counts = None
    if rebuild_templates or not tpl_exists:
        templates, counts = build_symbol_templates(params, grid, save=True)
    else:
        templates = load_symbol_templates(params)
    save_templates_preview(os.path.join(out_root, 'templates_preview.png'), templates, counts, params.color_order)

    all_segs, fake_tiles = [], []
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        pos_ok = col_ok = total = agree = 0
        for game_id, moves in list_game_images(board_dir).items():
            occupied_prev = set()
            for move_idx, img_path in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                warped, _, _ = extract_board(cv.imread(img_path), params)
                scores, _ = compute_cell_occupancy_scores(warped, grid, params)
                pred_pair, _ = detect_new_piece_positions(scores, occupied_prev, grid, params, move_idx=move_idx)
                pred_segs = []
                infos = []
                for cid in pred_pair:
                    col, cinfo = classify_cell_color(warped, cid, grid, templates, params)
                    pred_segs.append((cid, col))
                    infos.append((cid, col, cinfo))

                gt_segs = None
                if gt_dir is not None:
                    gt_segs, _ = load_move_ground_truth(os.path.join(gt_dir, tag + '.txt'))
                    gt_segs = sorted(gt_segs, key=lambda x: x[0])
                    pos_ok += int([p for p, _ in pred_segs] == [p for p, _ in gt_segs])
                    col_ok += int([c for _, c in pred_segs] == [c for _, c in gt_segs])
                total += 1

                gt_map = dict(gt_segs) if gt_segs else {}
                for cid, col, cinfo in infos:
                    agree += int(cinfo['gates_group_agree'])
                    all_segs.append({
                        'split': split, 'tag': tag, 'cid': cid, 'pred': col, 'gt': gt_map.get(cid),
                        'ok': (gt_map.get(cid) is None or col == gt_map.get(cid)),
                        'pred_hsv': cinfo['pred_hsv'], 'pred_shape': cinfo['pred_shape'],
                        'hsv_top1': cinfo['hsv_top1'], 'hsv_top2': cinfo['hsv_top2_label'],
                        'hsv_margin': cinfo['hsv_margin'], 'shape_top1': cinfo['shape_top1'],
                        'fused_margin': cinfo['fused_margin'], 'group_agree': cinfo['gates_group_agree'],
                        'patch': cinfo['patch'],
                    })
                if split == 'fake_test':
                    ov = draw_piece_classification_debug(warped, grid, occupied_prev, pred_segs, gt_segments=gt_segs)
                    lbl = 'm%02d %d:%s %d:%s' % (move_idx, pred_segs[0][0], pred_segs[0][1], pred_segs[1][0], pred_segs[1][1])
                    fake_tiles.append((lbl, ov))
                occupied_prev = set(occupied_prev) | set(pred_pair)

        print('[%s] Moves pos=%d/%d col=%d/%d | gate_group_agree=%d/%d' % (split, pos_ok, total, col_ok, total, agree, total * 2))

    all_segs.sort(key=lambda r: r['fused_margin'])
    cards = [render_segment_card(r, size=240) for r in all_segs[:12]]
    rows = [np.hstack(cards[i:i + 4]) for i in range(0, len(cards), 4) if len(cards[i:i + 4]) == 4]
    if rows:
        cv.imwrite(os.path.join(out_root, 'worst_12_color_margins.jpg'), np.vstack(rows))
    save_color_margin_plot(os.path.join(out_root, 'color_margins.png'), all_segs, params.color_order)
    if fake_tiles:
        cv.imwrite(os.path.join(out_root, 'fake_test_all_20_colors.jpg'), build_contact_sheet(fake_tiles, cols=5, tile_size=340))
    print('Saved Step 1.5 debug visuals to:', out_root)


def run_score_logic_diagnostics(params, splits=('train', 'fake_test')):
    """Steps 2.1-2.3 pure GT scoring logic verification."""
    ref_warped, _, _ = extract_board(cv.imread(params.empty_board_path), params)
    grid = fit_hex_grid(ref_warped, params)
    for split in splits:
        board_dir, _, gt_dir = params.get_split_dirs(split)
        if gt_dir is None:
            continue
        ok = total = 0
        for game_id, moves in list_game_images(board_dir).items():
            board = create_initial_board_matrix(params.hex_board_radius)
            player_scores = create_player_scores(params.color_order)
            for move_idx, _ in moves:
                tag = '%d_%02d' % (game_id, move_idx)
                gt_segs, gt_tokens = load_move_ground_truth(os.path.join(gt_dir, tag + '.txt'))
                pts, pred_tokens = apply_move_and_score(
                    board, gt_segs, grid, params.color_order, radius=params.hex_board_radius
                )
                update_cumulative_score(player_scores, move_idx, pts, params.color_order, params.max_score_track)
                total += 1
                ok += int(pred_tokens == gt_tokens)
        print('[%s GT-logic] Move scores: %d / %d (%.1f%%)' % (split, ok, total, 100.0 * ok / max(1, total)))


def run_scoreboard_diagnostics(params, split='train'):
    """Step 2.4 scoreboard grid + worst-8 cube margin visual overlays."""
    out_root = _debug_root(params, 'step_2_4')
    ref_sb = extract_scoreboard(cv.imread(params.empty_scoreboard_path), params)[0]
    sb_grid = detect_scoreboard_grid(ref_sb, params)
    cv.imwrite(
        os.path.join(out_root, 'scoreboard_grid_ref.jpg'),
        draw_scoreboard_debug(ref_sb, sb_grid, (0, 0, 0, 0, 0, 0), params.color_order, 'empty ref (tabla_scor_1.jpg)'),
    )

    _, score_dir, _ = params.get_split_dirs(split)
    pool = index_scoreboard_pool(score_dir, sb_grid, params, keep_warped=True)
    recs = sorted(pool['file_records'], key=lambda r: r['min_margin'])
    print(
        '[%s] Indexed %d scoreboards -> %d unique | collisions=%d | tightest margin=%.1f (%.2fx) on %s'
        % (
            split, pool['total_images'], pool['unique_vectors'], len(pool['collisions']),
            recs[0]['min_margin'], recs[0]['min_ratio'], recs[0]['filename'],
        )
    )
    cards = []
    for r in recs[:8]:
        lbl = '%s %s m=%.0f' % (r['filename'][:-4], ''.join(str(x) for x in r['vector']), r['min_margin'])
        vis = draw_scoreboard_debug(r['warped'], sb_grid, r['vector'], params.color_order, label_text=lbl)
        cards.append(cv.resize(vis, (240, 620)))
    cv.imwrite(os.path.join(out_root, 'worst_8_scoreboards.jpg'), np.vstack([np.hstack(cards[:4]), np.hstack(cards[4:8])]))
    print('Saved Step 2.4 debug visuals to:', out_root)


def main():
    parser = argparse.ArgumentParser(description='Development diagnostics & visual checks for Ingenious scanner')
    parser.add_argument(
        '--stage', required=True,
        choices=['board', 'grid', 'positions', 'colors', 'score', 'scoreboard'],
    )
    parser.add_argument('--splits', nargs='+', default=['train', 'fake_test'], choices=['train', 'fake_test'])
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--rebuild-templates', action='store_true')
    args = parser.parse_args()

    params = Parameters(data_root=args.data_root)
    if args.stage == 'board':
        run_board_diagnostics(params, splits=args.splits)
    elif args.stage == 'grid':
        run_grid_diagnostics(params, splits=args.splits)
    elif args.stage == 'positions':
        run_positions_diagnostics(params, splits=args.splits)
    elif args.stage == 'colors':
        run_colors_diagnostics(params, splits=args.splits, rebuild_templates=args.rebuild_templates)
    elif args.stage == 'score':
        run_score_logic_diagnostics(params, splits=args.splits)
    elif args.stage == 'scoreboard':
        run_scoreboard_diagnostics(params, split=args.splits[0])


if __name__ == '__main__':
    main()
