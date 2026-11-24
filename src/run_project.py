"""Entry point for the Ingenious automatic score calculator (production solution).

Usage:
    python src/run_project.py --splits test --out-dir results/
    python src/run_project.py --splits train fake_test
    python src/run_project.py --splits test --data-root /path/to/CAVA-2026-TEMA1 --out-dir results/
"""

import argparse
import os
import sys
import cv2 as cv

# Allow running from either repo root or inside src/
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from parameters import Parameters
from utils import list_game_images, write_move_prediction, write_scoreboard_mapping
from evaluate import evaluate_predictions
from board_extraction import extract_board
from hex_grid import fit_hex_grid
from occupancy import compute_cell_occupancy_scores, detect_new_piece_positions
from color_classifier import build_symbol_templates, load_symbol_templates, classify_cell_color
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
)


def run_full_pipeline(params, splits=('train', 'fake_test'), out_dir_override=None, rebuild_templates=False):
    """Run the complete end-to-end solution and write evalueaza_solutie.py-compatible txt files."""
    # 1. Calibrate the 91-cell hex grid once from the empty board reference
    ref_board_img = cv.imread(params.empty_board_path)
    if ref_board_img is None:
        raise FileNotFoundError('Missing empty reference board: %s' % params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_board_img, params)
    grid = fit_hex_grid(ref_warped, params)

    # 2. Load (or build from antrenare/) the 6 averaged 45x45 grayscale symbol templates
    tpl_ok = all(
        os.path.exists(os.path.join(params.templates_dir, '%s.png' % c))
        for c in params.color_order
    )
    if rebuild_templates or not tpl_ok:
        templates, _ = build_symbol_templates(params, grid, save=True)
    else:
        templates = load_symbol_templates(params)

    # 3. Calibrate the 6x19 scoreboard grid once from the empty scoreboard reference
    ref_sb_img = cv.imread(params.empty_scoreboard_path)
    if ref_sb_img is None:
        raise FileNotFoundError('Missing empty scoreboard: %s' % params.empty_scoreboard_path)
    ref_sb_warped, _, _ = extract_scoreboard(ref_sb_img, params)
    sb_grid = detect_scoreboard_grid(ref_sb_warped, params)

    # 4. Process each requested dataset split
    for split in splits:
        board_dir, score_dir, gt_dir = params.get_split_dirs(split)
        pred_dir = out_dir_override if out_dir_override else os.path.join(params.predictions_dir, split)
        os.makedirs(pred_dir, exist_ok=True)

        # Scan this split's table-scor/ folder once dynamically (no hardcoded mapping)
        print('\n[%s] Indexing scoreboard pool in %s ...' % (split, score_dir))
        pool = index_scoreboard_pool(score_dir, sb_grid, params, keep_warped=False)
        print(
            '[%s] Indexed %d scoreboards -> %d unique vectors (collisions=%d)'
            % (split, pool['total_images'], pool['unique_vectors'], len(pool['collisions']))
        )

        games = list_game_images(board_dir)
        non_exact = []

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
                    non_exact.append((tag, cum_vec, sb_fname, l1_dist))

                write_move_prediction(
                    os.path.join(pred_dir, tag + '.txt'), pred_segments, pred_tokens
                )
                mapping_pairs.append((tag + '.jpg', sb_fname))
                occupied_prev = set(occupied_prev) | set(pred_pair)

            write_scoreboard_mapping(
                os.path.join(pred_dir, '%d_mapare_table_scor.txt' % game_id), mapping_pairs
            )

        if non_exact:
            print('[%s] WARNING: %d moves had no exact scoreboard match: %s' % (split, len(non_exact), non_exact[:5]))
        print('[%s] Predictions written to: %s' % (split, pred_dir))

        if gt_dir is not None:
            evaluate_predictions(pred_dir, board_dir, gt_dir, split_name=split)


def main():
    parser = argparse.ArgumentParser(description='Ingenious automatic score calculator')
    parser.add_argument(
        '--splits', nargs='+', default=['train', 'fake_test'],
        choices=['train', 'fake_test', 'test'],
        help='Dataset splits to process (default: train fake_test)',
    )
    parser.add_argument(
        '--data-root', default=None,
        help='Optional dataset root containing antrenare/, evaluare/, testare/, imagini_auxiliare/',
    )
    parser.add_argument('--out-dir', default=None, help='Optional custom output directory for txt files')
    parser.add_argument('--rebuild-templates', action='store_true', help='Rebuild symbol templates from train')
    args = parser.parse_args()

    params = Parameters(data_root=args.data_root)
    run_full_pipeline(
        params,
        splits=args.splits,
        out_dir_override=args.out_dir,
        rebuild_templates=args.rebuild_templates,
    )


if __name__ == '__main__':
    main()
