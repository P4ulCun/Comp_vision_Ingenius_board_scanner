import os
import cv2 as cv
import numpy as np

from board_extraction import extract_board
from hex_grid import COLOR_BGR
from utils import list_game_images, load_move_ground_truth


# Shape-distinct groups in grayscale (R burst, B 6-point star, P hollow ring, {G,O,Y} solid discs)
SHAPE_GROUPS = {'R': 'R', 'B': 'B', 'P': 'P', 'G': 'GOY', 'O': 'GOY', 'Y': 'GOY'}


def hsv_mask_with_wrap(hsv_img, low, high):
    """Apply cv.inRange with automatic Hue wrap-around when low[0] > high[0] (used for Red)."""
    lh, ls, lv = low
    uh, us, uv = high
    if lh <= uh:
        return cv.inRange(hsv_img, np.array([lh, ls, lv]), np.array([uh, us, uv]))
    mask_hi = cv.inRange(hsv_img, np.array([lh, ls, lv]), np.array([179, us, uv]))
    mask_lo = cv.inRange(hsv_img, np.array([0, ls, lv]), np.array([uh, us, uv]))
    return cv.bitwise_or(mask_hi, mask_lo)


def _circular_mask(half_size, radius):
    """Return a boolean circular mask of given radius inside a (2*half_size+1) square."""
    yy, xx = np.ogrid[-half_size:half_size + 1, -half_size:half_size + 1]
    return (yy * yy + xx * xx) <= (radius * radius)


def extract_cell_patch(warped_board, center, half_size):
    """Extract a (2*half_size+1) square patch around (cx, cy), padding safely near borders."""
    cx, cy = int(round(center[0])), int(round(center[1]))
    h, w = warped_board.shape[:2]
    y1, y2 = cy - half_size, cy + half_size + 1
    x1, x2 = cx - half_size, cx + half_size + 1

    pad_top = max(0, -y1)
    pad_left = max(0, -x1)
    pad_bot = max(0, y2 - h)
    pad_right = max(0, x2 - w)

    patch = warped_board[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pad_top or pad_bot or pad_left or pad_right:
        patch = cv.copyMakeBorder(
            patch, pad_top, pad_bot, pad_left, pad_right, cv.BORDER_REPLICATE
        )
    return patch


def crop_recentered_symbol_gray(patch_bgr, params):
    """Find the bright symbol centroid inside the cell patch and crop a centered grayscale template."""
    half = params.patch_half_size
    tpl_half = params.template_half_size
    circ = _circular_mask(half, params.color_mask_radius)

    gray = cv.cvtColor(patch_bgr, cv.COLOR_BGR2GRAY)
    v_chan = cv.cvtColor(patch_bgr, cv.COLOR_BGR2HSV)[:, :, 2]

    thr = max(params.symbol_min_v, float(np.percentile(v_chan[circ], params.symbol_bright_pct)))
    ys, xs = np.where((v_chan >= thr) & circ)
    if len(ys) == 0:
        cy, cx = half, half
    else:
        cy = int(np.clip(round(float(np.mean(ys))), tpl_half, patch_bgr.shape[0] - tpl_half - 1))
        cx = int(np.clip(round(float(np.mean(xs))), tpl_half, patch_bgr.shape[1] - tpl_half - 1))
    return gray[cy - tpl_half:cy + tpl_half + 1, cx - tpl_half:cx + tpl_half + 1]


def build_symbol_templates(params, grid, save=True):
    """Build 6 averaged 45x45 grayscale symbol templates from the training set (antrenare only)."""
    board_dir, _, gt_dir = params.get_split_dirs('train')
    games = list_game_images(board_dir)
    crops_by_color = {c: [] for c in params.color_order}

    for game_id, moves in games.items():
        state = {}
        for move_idx, img_path in moves:
            tag = '%d_%02d' % (game_id, move_idx)
            segments, _ = load_move_ground_truth(os.path.join(gt_dir, tag + '.txt'))
            for pos, col in segments:
                state[pos] = col

            warped, _, _ = extract_board(cv.imread(img_path), params)
            for cid, col in state.items():
                patch = extract_cell_patch(warped, grid['centers'][cid], params.patch_half_size)
                crop = crop_recentered_symbol_gray(patch, params)
                crops_by_color[col].append(crop.astype(np.float32))

    templates = {}
    counts = {}
    if save:
        os.makedirs(params.templates_dir, exist_ok=True)
    for col in params.color_order:
        counts[col] = len(crops_by_color[col])
        avg = np.mean(crops_by_color[col], axis=0)
        tpl = np.clip(np.round(avg), 0, 255).astype(np.uint8)
        templates[col] = tpl
        if save:
            cv.imwrite(os.path.join(params.templates_dir, '%s.png' % col), tpl)

    return templates, counts


def load_symbol_templates(params):
    """Load the 6 grayscale symbol templates from params.templates_dir."""
    templates = {}
    for col in params.color_order:
        path = os.path.join(params.templates_dir, '%s.png' % col)
        tpl = cv.imread(path, cv.IMREAD_GRAYSCALE)
        if tpl is None:
            raise FileNotFoundError('Missing symbol template: %s' % path)
        templates[col] = tpl
    return templates


def _zscore(vec):
    """Standardize a 6-class score vector to zero mean and unit variance."""
    std = float(np.std(vec))
    if std < 1e-6:
        return np.zeros_like(vec, dtype=np.float32)
    return ((vec - float(np.mean(vec))) / std).astype(np.float32)


def score_hsv_colors(patch_bgr, params):
    """Gate 1 (Lab 7): fraction of pixels inside the cell matching each color's HSV range."""
    hsv = cv.cvtColor(patch_bgr, cv.COLOR_BGR2HSV)
    circ = _circular_mask(params.patch_half_size, params.color_mask_radius)
    scores = []
    for col in params.color_order:
        low, high = params.hsv_color_ranges[col]
        mask = hsv_mask_with_wrap(hsv, low, high)
        scores.append(float(np.mean(mask[circ] > 0)))
    return np.array(scores, dtype=np.float32)


def score_shape_templates(patch_bgr, templates, params):
    """Gate 2 (Lab 6): max normalized cross-correlation of each 45x45 template slid over 81x81."""
    gray = cv.cvtColor(patch_bgr, cv.COLOR_BGR2GRAY)
    scores = []
    offsets = {}
    center_offset = params.patch_half_size - params.template_half_size
    for col in params.color_order:
        corr_map = cv.matchTemplate(gray, templates[col], cv.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv.minMaxLoc(corr_map)
        scores.append(float(max_val))
        offsets[col] = (max_loc[0] - center_offset, max_loc[1] - center_offset)
    return np.array(scores, dtype=np.float32), offsets


def classify_cell_color(warped_board, cell_id, grid, templates, params):
    """Classify one occupied cell's color using fused Gate 1 (HSV inRange) + Gate 2 (Shape template)."""
    patch = extract_cell_patch(warped_board, grid['centers'][cell_id], params.patch_half_size)
    hsv_scores = score_hsv_colors(patch, params)
    shape_scores, offsets = score_shape_templates(patch, templates, params)

    fused_scores = (
        params.color_gate_weight * _zscore(hsv_scores)
        + params.shape_gate_weight * _zscore(shape_scores)
    )

    colors = params.color_order
    best_idx = int(np.argmax(fused_scores))
    pred_color = colors[best_idx]
    pred_hsv = colors[int(np.argmax(hsv_scores))]
    pred_shape = colors[int(np.argmax(shape_scores))]

    hsv_order = np.argsort(hsv_scores)[::-1]
    shape_order = np.argsort(shape_scores)[::-1]
    fused_order = np.argsort(fused_scores)[::-1]

    info = {
        'patch': patch,
        'hsv_scores': {c: float(hsv_scores[i]) for i, c in enumerate(colors)},
        'shape_scores': {c: float(shape_scores[i]) for i, c in enumerate(colors)},
        'fused_scores': {c: float(fused_scores[i]) for i, c in enumerate(colors)},
        'pred_hsv': pred_hsv,
        'pred_shape': pred_shape,
        'hsv_top1': float(hsv_scores[hsv_order[0]]),
        'hsv_top2_label': colors[int(hsv_order[1])],
        'hsv_margin': float(hsv_scores[hsv_order[0]] - hsv_scores[hsv_order[1]]),
        'shape_top1': float(shape_scores[shape_order[0]]),
        'shape_top2_label': colors[int(shape_order[1])],
        'shape_margin': float(shape_scores[shape_order[0]] - shape_scores[shape_order[1]]),
        'fused_margin': float(fused_scores[fused_order[0]] - fused_scores[fused_order[1]]),
        'fused_top2_label': colors[int(fused_order[1])],
        'gates_exact_agree': (pred_hsv == pred_shape),
        'gates_group_agree': (SHAPE_GROUPS[pred_hsv] == SHAPE_GROUPS[pred_shape]),
        'match_offset': offsets[pred_color],
    }
    return pred_color, info


def draw_piece_classification_debug(warped_board, grid, occupied_prev, pred_segments, gt_segments=None, label_text=''):
    """Highlight the newly placed pair with predicted colors and mark any mismatch in red."""
    vis = warped_board.copy()
    for cid in occupied_prev:
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=(170, 170, 170), thickness=2, lineType=cv.LINE_AA,
        )

    gt_map = dict(gt_segments) if gt_segments is not None else None
    for cid, col in pred_segments:
        ok = (gt_map is None) or (gt_map.get(cid) == col)
        border_col = COLOR_BGR[col] if ok else (0, 0, 255)
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=border_col, thickness=5, lineType=cv.LINE_AA,
        )
        cx, cy = grid['centers'][cid]
        txt = '%d:%s' % (cid, col) if ok else '%d:%s(GT:%s)' % (cid, col, gt_map.get(cid, '?'))
        (tw, _), _ = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        tx = int(round(cx - tw * 0.5))
        ty = int(round(cy - grid['hex_radius'] - 6))
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.62, border_col, 2, cv.LINE_AA)

    if label_text:
        header = np.full((38, vis.shape[1], 3), 25, dtype=np.uint8)
        cv.putText(
            header, label_text, (14, 26),
            cv.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv.LINE_AA,
        )
        vis = np.vstack([header, vis])
    return vis
