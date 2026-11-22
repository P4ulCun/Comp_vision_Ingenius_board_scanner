import os
from utils import list_game_images


def compare_move_files(pred_path, gt_path):
    """Compare one predicted move txt file against ground truth (mirrors evalueaza_solutie.py)."""
    with open(pred_path, 'rt', encoding='utf-8') as fp:
        pred_lines = fp.readlines()
    with open(gt_path, 'rt', encoding='utf-8') as fg:
        gt_lines = fg.readlines()

    match_positions = 1
    match_colors = 1
    match_score = 1

    for i in range(2):
        pos_gt, color_gt = gt_lines[i].split()
        try:
            pos_p, color_p = pred_lines[i].split()
            if pos_p != pos_gt:
                match_positions = 0
            if color_p != color_gt:
                match_colors = 0
        except Exception:
            match_positions = 0
            match_colors = 0

    try:
        score_p = pred_lines[2].split()
        score_gt = gt_lines[2].split()
        if score_p != score_gt:
            match_score = 0
    except Exception:
        match_score = 0

    return match_positions, match_colors, match_score


def compare_scoreboard_mapping_file(pred_path, gt_path):
    """Compare one g_mapare_table_scor.txt file -> (matches, total, failed_moves)."""
    with open(pred_path, 'rt', encoding='utf-8') as fp:
        pred_lines = fp.readlines()
    with open(gt_path, 'rt', encoding='utf-8') as fg:
        gt_lines = fg.readlines()

    total = len(gt_lines)
    matches = 0
    failed = []
    for i in range(total):
        gt_parts = gt_lines[i].split()
        pred_parts = pred_lines[i].split() if i < len(pred_lines) else []
        if pred_parts == gt_parts:
            matches += 1
        else:
            failed.append((gt_parts[0] if gt_parts else str(i), pred_parts, gt_parts))
    return matches, total, failed


def evaluate_predictions(pred_dir, board_dir, gt_dir, split_name=''):
    """Evaluate all games in pred_dir against gt_dir and print per-task accuracy + failures."""
    games = list_game_images(board_dir)
    total_moves = 0
    pos_ok = 0
    col_ok = 0
    score_ok = 0
    sb_ok = 0
    sb_total = 0

    failed_pos = []
    failed_col = []
    failed_score = []
    failed_sb = []

    for game_id, moves in games.items():
        for move_idx, _ in moves:
            tag = '%d_%02d' % (game_id, move_idx)
            pred_path = os.path.join(pred_dir, tag + '.txt')
            gt_path = os.path.join(gt_dir, tag + '.txt')
            total_moves += 1

            if not os.path.exists(pred_path):
                failed_pos.append(tag)
                failed_col.append(tag)
                failed_score.append(tag)
                continue

            mp, mc, ms = compare_move_files(pred_path, gt_path)
            pos_ok += mp
            col_ok += mc
            score_ok += ms
            if not mp:
                failed_pos.append(tag)
            if not mc:
                failed_col.append(tag)
            if not ms:
                failed_score.append(tag)

        sb_pred = os.path.join(pred_dir, '%d_mapare_table_scor.txt' % game_id)
        sb_gt = os.path.join(gt_dir, '%d_mapare_table_scor.txt' % game_id)
        if os.path.exists(sb_gt):
            if os.path.exists(sb_pred):
                m, t, fails = compare_scoreboard_mapping_file(sb_pred, sb_gt)
                sb_ok += m
                sb_total += t
                failed_sb.extend([f[0] for f in fails])
            else:
                with open(sb_gt, 'rt', encoding='utf-8') as f:
                    n_lines = len(f.readlines())
                sb_total += n_lines
                failed_sb.append('game_%d_missing' % game_id)

    points = 0.03 * pos_ok + 0.01 * col_ok + 0.02 * score_ok + 0.02 * sb_ok
    max_points = 0.08 * total_moves

    header = '[%s]' % split_name if split_name else '[eval]'
    print('%s Positions:  %3d / %3d (%.1f%%)' % (header, pos_ok, total_moves, 100.0 * pos_ok / max(1, total_moves)))
    print('%s Colors:     %3d / %3d (%.1f%%)' % (header, col_ok, total_moves, 100.0 * col_ok / max(1, total_moves)))
    print('%s Move score: %3d / %3d (%.1f%%)' % (header, score_ok, total_moves, 100.0 * score_ok / max(1, total_moves)))
    if sb_total > 0:
        print('%s Scoreboard: %3d / %3d (%.1f%%)' % (header, sb_ok, sb_total, 100.0 * sb_ok / sb_total))
    print('%s Points:     %.2f / %.2f' % (header, points, max_points))

    if failed_pos:
        print('%s Failed positions (%d): %s' % (header, len(failed_pos), ', '.join(failed_pos[:20])))
    if failed_col:
        print('%s Failed colors (%d): %s' % (header, len(failed_col), ', '.join(failed_col[:20])))
    if failed_score:
        print('%s Failed move scores (%d): %s' % (header, len(failed_score), ', '.join(failed_score[:20])))
    if failed_sb:
        print('%s Failed scoreboards (%d): %s' % (header, len(failed_sb), ', '.join(failed_sb[:20])))

    return {
        'total_moves': total_moves,
        'positions_ok': pos_ok,
        'colors_ok': col_ok,
        'score_ok': score_ok,
        'scoreboard_ok': sb_ok,
        'points': points,
        'max_points': max_points,
        'failed_pos': failed_pos,
        'failed_col': failed_col,
        'failed_score': failed_score,
        'failed_sb': failed_sb,
    }
