import cv2 as cv
import numpy as np


def compute_cell_occupancy_scores(warped_board, grid, params):
    """Compute per-cell occupancy score (1..85) as fraction of non-white pixels in inner hex mask.

    Empty board cells are bright and unsaturated. Placed tiles are black hexagons (low V) with
    colored symbols (high S), so (V < occ_v_thresh) | (S > occ_s_thresh) cleanly separates them.
    """
    hsv = cv.cvtColor(warped_board, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(warped_board, cv.COLOR_BGR2GRAY)
    non_white = (hsv[:, :, 2] < params.occ_v_thresh) | (hsv[:, :, 1] > params.occ_s_thresh)
    dark = gray < params.occ_gray_thresh

    scores = {}
    dark_ratios = {}
    for cell_id in grid['playable_ids']:
        ys, xs = grid['cell_pixels'][cell_id]
        scores[cell_id] = float(np.mean(non_white[ys, xs]))
        dark_ratios[cell_id] = float(np.mean(dark[ys, xs]))
    return scores, dark_ratios


def classify_occupied_cells(scores, params):
    """Return the set of playable cell IDs whose occupancy score exceeds params.occ_score_thresh."""
    return {cid for cid, sc in scores.items() if sc > params.occ_score_thresh}


def detect_new_piece_positions(scores, occupied_prev, grid, params, move_idx=None):
    """Find the newly placed adjacent pair (pos1, pos2) with pos1 < pos2.

    Among all adjacent playable pairs not yet occupied in occupied_prev, pick the pair maximizing
    pair_score = min(score[a], score[b]) + 0.5 * (score[a] + score[b]).
    """
    candidates = []
    for cell_a in grid['playable_ids']:
        if cell_a in occupied_prev:
            continue
        sa = scores[cell_a]
        for cell_b in grid['neighbors'][cell_a]:
            if not isinstance(cell_b, int) or cell_b <= cell_a or cell_b in occupied_prev:
                continue
            sb = scores[cell_b]
            pair_score = min(sa, sb) + 0.5 * (sa + sb)
            candidates.append((pair_score, cell_a, cell_b, sa, sb))

    if not candidates:
        raise RuntimeError('No free adjacent cell pairs left on the board.')

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else (0.0, -1, -1, 0.0, 0.0)

    pos1, pos2 = best[1], best[2]

    # diagnostics 
    pair_margin = float(best[0] - second[0])

    chosen_min = float(min(best[3], best[4]))
    other_free_scores = [
        sc for cid, sc in scores.items()
        if cid not in occupied_prev and cid != pos1 and cid != pos2
    ]
    other_free_max = float(max(other_free_scores)) if other_free_scores else 0.0
    cell_margin = chosen_min - other_free_max

    detected_set = classify_occupied_cells(scores, params)
    expected_set = set(occupied_prev) | {pos1, pos2}
    touches_printed = any(
        not isinstance(nb, int)
        for nb in (grid['neighbors'][pos1] + grid['neighbors'][pos2])
    )
    # end of diagnostics

    info = {
        'pair_score': float(best[0]),
        'second_pair': (second[1], second[2]),
        'second_pair_score': float(second[0]),
        'pair_margin': pair_margin,
        'cell_scores': (float(best[3]), float(best[4])),
        'chosen_min': chosen_min,
        'other_free_max': other_free_max,
        'cell_margin': cell_margin,
        'detected_count': len(detected_set),
        'expected_count': len(expected_set),
        'count_ok': (len(detected_set) == len(expected_set)),
        'exact_set_ok': (detected_set == expected_set),
        'touches_printed': touches_printed if move_idx == 1 else True,
    }
    return (pos1, pos2), info
