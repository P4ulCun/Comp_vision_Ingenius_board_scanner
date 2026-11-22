import cv2 as cv
import numpy as np


def compute_cell_occupancy_scores(warped_board, grid, params):
    """Compute per-cell occupancy score (1..85) as fraction of non-white pixels in inner hex mask.

    Empty board cells are bright and unsaturated (white/pale blue-white). Placed tiles are black
    hexagons (low V) with colored symbols (high S), so (V < occ_v_thresh) | (S > occ_s_thresh)
    separates occupied from empty cells cleanly even under top-right glare.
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
    pair_score = min(score[a], score[b]) + 0.5 * (score[a] + score[b]), so both cells must show
    strong occupancy evidence.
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
    pair_margin = float(best[0] - second[0])

    # Cell-level margin on currently free cells: lowest of the chosen pair vs highest other free cell
    chosen_min = float(min(best[3], best[4]))
    other_free_scores = [
        sc for cid, sc in scores.items()
        if cid not in occupied_prev and cid != pos1 and cid != pos2
    ]
    other_free_max = float(max(other_free_scores)) if other_free_scores else 0.0
    cell_margin = chosen_min - other_free_max

    # Sanity checks
    detected_set = classify_occupied_cells(scores, params)
    expected_set = set(occupied_prev) | {pos1, pos2}
    count_ok = (len(detected_set) == len(expected_set))
    exact_set_ok = (detected_set == expected_set)

    # First move in Ingenious must touch a printed corner symbol (diagnostic only)
    touches_printed = any(
        not isinstance(nb, int)
        for nb in (grid['neighbors'][pos1] + grid['neighbors'][pos2])
    )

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
        'count_ok': count_ok,
        'exact_set_ok': exact_set_ok,
        'touches_printed': touches_printed if move_idx == 1 else True,
    }
    return (pos1, pos2), info


def draw_occupancy_debug(warped_board, grid, scores, occupied_prev, new_pair, gt_pair=None, label_text=''):
    """Draw previous occupied cells (cyan), newly detected pair (bright yellow/red), and cell scores."""
    vis = warped_board.copy()

    # Previous occupied cells: thin cyan outline
    for cid in occupied_prev:
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=(255, 220, 40), thickness=2, lineType=cv.LINE_AA,
        )

    # Newly detected 2-cell piece: thick green if matching GT (or no GT), red if mismatch
    is_match = (gt_pair is None) or (tuple(sorted(new_pair)) == tuple(sorted(gt_pair)))
    new_color = (0, 255, 0) if is_match else (0, 0, 255)
    for cid in new_pair:
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=new_color, thickness=5, lineType=cv.LINE_AA,
        )
        cx, cy = grid['centers'][cid]
        txt = '%d (%.2f)' % (cid, scores[cid])
        (tw, th), _ = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = int(round(cx - tw * 0.5))
        ty = int(round(cy - grid['hex_radius'] - 6))
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, new_color, 2, cv.LINE_AA)

    # If GT disagrees, also draw GT cells in magenta
    if not is_match and gt_pair is not None:
        for cid in gt_pair:
            cv.polylines(
                vis, [grid['inner_polygons'][cid]], isClosed=True,
                color=(255, 0, 255), thickness=4, lineType=cv.LINE_AA,
            )

    if label_text:
        header = np.full((38, vis.shape[1], 3), 25, dtype=np.uint8)
        cv.putText(
            header, label_text, (14, 26),
            cv.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv.LINE_AA,
        )
        vis = np.vstack([header, vis])
    return vis
