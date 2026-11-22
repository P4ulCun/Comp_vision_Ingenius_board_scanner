import os
import cv2 as cv
import numpy as np

from board_extraction import segment_board_mask, find_board_corners
from hex_grid import COLOR_BGR


def extract_scoreboard(image, params):
    """Detect and warp the vertical Ingenious scoreboard to (sb_width x sb_height)."""
    mask = segment_board_mask(image, params)
    corners, info = find_board_corners(mask, params)

    w, h = params.sb_width, params.sb_height
    destination = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )
    homography = cv.getPerspectiveTransform(corners, destination)
    warped = cv.warpPerspective(image, homography, (w, h))
    info['homography'] = homography
    return warped, corners, info


def _find_grid_line_peaks(profile, min_ratio):
    """Find center positions of contiguous white grid-line bands in a 1D brightness profile."""
    indices = np.where(profile > min_ratio)[0]
    if len(indices) == 0:
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 4)[0] + 1)
    return [float(g[np.argmax(profile[g])]) for g in groups if len(g) > 0]


def detect_scoreboard_grid(empty_sb_warped, params):
    """Auto-detect the 7 vertical and 20 horizontal white grid lines on tabla_scor_1.jpg."""
    gray = cv.cvtColor(empty_sb_warped, cv.COLOR_BGR2GRAY)
    h, _ = gray.shape

    # Vertical grid lines span rows 0..18 (approx y in [40, H - 80])
    col_profile = np.mean(gray[40:h - 80, :] > params.sb_line_gray_thresh, axis=0)
    x_lines = _find_grid_line_peaks(col_profile, params.sb_line_min_ratio)
    if len(x_lines) != 7:
        raise RuntimeError('Expected 7 vertical scoreboard lines, found %d: %s' % (len(x_lines), x_lines))

    # Horizontal grid lines inside the 6-column band, excluding top border glow and bottom symbol strip
    x0, x1 = int(x_lines[0]) + 5, int(x_lines[-1]) - 5
    row_profile = np.mean(gray[:, x0:x1] > params.sb_line_gray_thresh, axis=1)
    y_all = _find_grid_line_peaks(row_profile, params.sb_line_min_ratio)
    y_lines = [y for y in y_all if 15.0 < y < (h - 50.0)]
    if len(y_lines) != 20:
        raise RuntimeError('Expected 20 horizontal scoreboard lines, found %d: %s' % (len(y_lines), y_lines))

    # Precompute shrunk inner sampling rectangles: cell_boxes[(col_idx, score_val)] = (y1, y2, x1, x2)
    # Row 0 (top) corresponds to score 18; row 18 (bottom) corresponds to score 0.
    cell_boxes = {}
    m = params.sb_cell_margin
    for col_idx in range(6):
        cx1, cx2 = x_lines[col_idx], x_lines[col_idx + 1]
        dx = cx2 - cx1
        sx1 = int(round(cx1 + m * dx))
        sx2 = int(round(cx2 - m * dx))
        for row_idx in range(19):
            score_val = 18 - row_idx
            ry1, ry2 = y_lines[row_idx], y_lines[row_idx + 1]
            dy = ry2 - ry1
            sy1 = int(round(ry1 + m * dy))
            sy2 = int(round(ry2 - m * dy))
            cell_boxes[(col_idx, score_val)] = (sy1, sy2, sx1, sx2)

    # Precompute empty-scoreboard reference CIELAB mean per cell (cancels printed red lines at rows 0 & 18)
    ref_lab = cv.cvtColor(empty_sb_warped, cv.COLOR_BGR2LAB).astype(np.float32)
    ref_means = np.zeros((6, 19, 3), dtype=np.float32)
    for col_idx in range(6):
        for score_val in range(19):
            y1, y2, x1, x2 = cell_boxes[(col_idx, score_val)]
            ref_means[col_idx, score_val] = ref_lab[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)

    return {
        'x_lines': x_lines,
        'y_lines': y_lines,
        'cell_boxes': cell_boxes,
        'ref_means': ref_means,
    }


def read_scoreboard_vector(sb_warped, sb_grid, params):
    """Read the 6-color cumulative score vector (R, G, O, B, Y, P) from a warped scoreboard.

    In each column, 18 of 19 squares are empty background and 1 holds the colored wooden cube.
    Subtracting the empty reference Lab mean per cell (then subtracting the column median residual)
    and measuring pure CIELAB chroma distance (a*, b*) makes cube detection immune to vertical
    glare gradients, per-image white-balance shifts, and dark cast shadows directly below cubes.
    """
    lab = cv.cvtColor(sb_warped, cv.COLOR_BGR2LAB).astype(np.float32)
    ref_means = sb_grid['ref_means']
    l_w = params.sb_l_weight

    scores = []
    col_margins = []
    col_ratios = []
    col_dists = []

    for col_idx in range(6):
        means = np.zeros((19, 3), dtype=np.float32)
        for score_val in range(19):
            y1, y2, x1, x2 = sb_grid['cell_boxes'][(col_idx, score_val)]
            means[score_val] = lab[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)

        # Residual vs empty reference, centered by column median (18 empty cells -> 0 residual)
        delta = means - ref_means[col_idx]
        delta = delta - np.median(delta, axis=0)
        dl, da, db = delta[:, 0], delta[:, 1], delta[:, 2]
        dists = np.sqrt(da * da + db * db + l_w * (dl * dl))

        order = np.argsort(dists)[::-1]
        best_val = int(order[0])
        top1 = float(dists[order[0]])
        top2 = float(dists[order[1]])

        scores.append(best_val)
        col_margins.append(top1 - top2)
        col_ratios.append(top1 / max(top2, 0.5))
        col_dists.append((top1, top2, int(order[1])))

    info = {
        'col_margins': col_margins,
        'col_ratios': col_ratios,
        'min_margin': float(min(col_margins)),
        'min_ratio': float(min(col_ratios)),
        'col_dists': col_dists,
    }
    return tuple(scores), info


def index_scoreboard_pool(score_dir, sb_grid, params):
    """Scan all scoreboard images in score_dir once and map score_vector -> [filenames]."""
    files = sorted(f for f in os.listdir(score_dir) if f.lower().endswith('.jpg'))
    vector_to_files = {}
    file_records = []

    for fname in files:
        img = cv.imread(os.path.join(score_dir, fname))
        warped, _, _ = extract_scoreboard(img, params)
        vec, info = read_scoreboard_vector(warped, sb_grid, params)
        vector_to_files.setdefault(vec, []).append(fname)
        file_records.append({
            'filename': fname,
            'vector': vec,
            'min_margin': info['min_margin'],
            'min_ratio': info['min_ratio'],
            'col_margins': info['col_margins'],
            'col_dists': info['col_dists'],
            'warped': warped,
        })

    collisions = {v: fnames for v, fnames in vector_to_files.items() if len(fnames) > 1}
    return {
        'vector_to_files': vector_to_files,
        'file_records': file_records,
        'total_images': len(files),
        'unique_vectors': len(vector_to_files),
        'collisions': collisions,
    }


def match_scoreboard_image(cum_vector, pool_index):
    """Match a cumulative (R, G, O, B, Y, P) score vector to a filename in pool_index."""
    v2f = pool_index['vector_to_files']
    if cum_vector in v2f:
        return v2f[cum_vector][0], True, 0

    # Graceful fallback: pick nearest score vector in L1 distance (flags potential detection bug)
    target = np.array(cum_vector, dtype=np.int32)
    best_dist = 999
    best_file = None
    best_vec = None
    for vec, fnames in v2f.items():
        d = int(np.sum(np.abs(np.array(vec, dtype=np.int32) - target)))
        if d < best_dist:
            best_dist = d
            best_file = fnames[0]
            best_vec = vec
    return best_file, False, best_dist


def draw_scoreboard_debug(sb_warped, sb_grid, score_vector, color_order, label_text=''):
    """Overlay the detected 6x19 grid and highlight the 6 detected cube cells."""
    vis = sb_warped.copy()
    h, w = vis.shape[:2]
    x0, x1 = int(round(sb_grid['x_lines'][0])), int(round(sb_grid['x_lines'][-1]))
    y0, y1 = int(round(sb_grid['y_lines'][0])), int(round(sb_grid['y_lines'][-1]))

    for x in sb_grid['x_lines']:
        cv.line(vis, (int(round(x)), y0), (int(round(x)), y1), (120, 120, 120), 1)
    for y in sb_grid['y_lines']:
        cv.line(vis, (x0, int(round(y))), (x1, int(round(y))), (120, 120, 120), 1)

    for col_idx, (col_char, val) in enumerate(zip(color_order, score_vector)):
        cy1, cy2, cx1, cx2 = sb_grid['cell_boxes'][(col_idx, val)]
        cv.rectangle(vis, (cx1, cy1), (cx2, cy2), COLOR_BGR[col_char], 3)
        cv.putText(
            vis, str(val), (cx1 + 4, cy2 - 4),
            cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv.LINE_AA,
        )
        cv.putText(
            vis, str(val), (cx1 + 4, cy2 - 4),
            cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA,
        )

    if label_text:
        header = np.full((34, w, 3), 25, dtype=np.uint8)
        cv.putText(
            header, label_text, (8, 23),
            cv.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv.LINE_AA,
        )
        vis = np.vstack([header, vis])
    return vis
