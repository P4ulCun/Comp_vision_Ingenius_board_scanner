import cv2 as cv
import numpy as np


def segment_board_mask(image, params):
    """Segment the cool-toned Ingenious board from the warm wooden table using B - R."""
    b, _, r = cv.split(image)
    diff = b.astype(np.int16) - r.astype(np.int16)
    mask = (diff > params.br_diff_threshold).astype(np.uint8) * 255

    k = params.morph_kernel_size
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
    # Closing fills the cardboard border slots and any warm tile interiors; opening drops speckles
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    return mask


def _find_extrema_corners(contour):
    """Find rough [TL, TR, BR, BL] corners via x+y and y-x extrema (Lab 6 method)."""
    pts = contour.squeeze()
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).squeeze()
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(d)]
    bottom_left = pts[np.argmax(d)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def _intersect_lines(line1, line2):
    """Intersect two lines returned by cv.fitLine: (vx, vy, x0, y0)."""
    vx1, vy1, x1, y1 = line1.ravel()
    vx2, vy2, x2, y2 = line2.ravel()
    a_mat = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    b_vec = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    t = np.linalg.solve(a_mat, b_vec)[0]
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def find_board_corners(mask, params):
    """Find sub-pixel [TL, TR, BR, BL] board corners by fitting lines to the 4 straight sides."""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError('No board contour found in mask.')

    largest = max(contours, key=cv.contourArea)
    area = float(cv.contourArea(largest))
    rough_corners = _find_extrema_corners(largest)

    pts = largest.squeeze().astype(np.float32)
    edges = [
        (rough_corners[0], rough_corners[1]),  # top
        (rough_corners[1], rough_corners[2]),  # right
        (rough_corners[2], rough_corners[3]),  # bottom
        (rough_corners[3], rough_corners[0]),  # left
    ]

    lines = []
    inlier_counts = []
    for p1, p2 in edges:
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        unit = vec / max(length, 1e-6)
        margin = params.edge_trim_ratio * length
        max_perp = params.edge_perp_ratio * length

        rel = pts - p1
        proj = rel @ unit
        perp = np.abs(rel[:, 0] * (-unit[1]) + rel[:, 1] * unit[0])
        sel = (proj > margin) & (proj < length - margin) & (perp < max_perp)

        if np.count_nonzero(sel) < 20:
            # Fallback to the rough corner segment if an edge has too few inliers
            line = np.array([[unit[0]], [unit[1]], [p1[0]], [p1[1]]], dtype=np.float32)
        else:
            line = cv.fitLine(pts[sel], cv.DIST_HUBER, 0, 0.01, 0.01)
        lines.append(line)
        inlier_counts.append(int(np.count_nonzero(sel)))

    # Intersect adjacent sides: TL=(left,top), TR=(top,right), BR=(right,bottom), BL=(bottom,left)
    tl = _intersect_lines(lines[3], lines[0])
    tr = _intersect_lines(lines[0], lines[1])
    br = _intersect_lines(lines[1], lines[2])
    bl = _intersect_lines(lines[2], lines[3])
    corners = np.array([tl, tr, br, bl], dtype=np.float32)

    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))
    aspect_ratio = ((top_w + bot_w) * 0.5) / max((left_h + right_h) * 0.5, 1e-6)

    info = {
        'area': area,
        'area_ratio': area / float(mask.shape[0] * mask.shape[1]),
        'aspect_ratio': aspect_ratio,
        'inlier_counts': inlier_counts,
        'rough_corners': rough_corners,
    }
    return corners, info


def extract_board(image, params):
    """Detect the Ingenious board and warp it to a fixed square (board_size x board_size)."""
    mask = segment_board_mask(image, params)
    corners, info = find_board_corners(mask, params)

    size = params.board_size
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    homography = cv.getPerspectiveTransform(corners, destination)
    warped = cv.warpPerspective(image, homography, (size, size))

    info['homography'] = homography
    info['mask'] = mask
    return warped, corners, info


def compute_border_alignment_score(warped_board, ref_warped_board):
    """Measure correlation on the 4 printed corner-emblem patches (invariant to placed pieces)."""
    g1 = cv.cvtColor(warped_board, cv.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv.cvtColor(ref_warped_board, cv.COLOR_BGR2GRAY).astype(np.float32)
    s = warped_board.shape[0]
    a, b = int(0.03 * s), int(0.18 * s)
    c, d = int(0.82 * s), int(0.97 * s)

    # Top-left, top-right, bottom-left, bottom-right emblem corners outside the hex grid
    patches1 = [g1[a:b, a:b], g1[a:b, c:d], g1[c:d, a:b], g1[c:d, c:d]]
    patches2 = [g2[a:b, a:b], g2[a:b, c:d], g2[c:d, a:b], g2[c:d, c:d]]
    corrs = []
    for p1, p2 in zip(patches1, patches2):
        corrs.append(float(np.corrcoef(p1.ravel(), p2.ravel())[0, 1]))
    return float(np.mean(corrs)), float(np.min(corrs))


def draw_board_debug(image, corners, warped_board, label_text=''):
    """Build a side-by-side debug image: original with detected quad | warped board with guides."""
    # Crop vertically around the board region on the original so the board is easy to inspect
    h, w = image.shape[:2]
    vis_orig = image.copy()
    pts_int = np.round(corners).astype(np.int32)
    cv.polylines(vis_orig, [pts_int], isClosed=True, color=(0, 255, 0), thickness=6)

    names = ['TL', 'TR', 'BR', 'BL']
    for name, pt in zip(names, pts_int):
        cv.circle(vis_orig, tuple(pt), 18, (0, 0, 255), -1)
        cv.putText(
            vis_orig, name, (pt[0] + 15, pt[1] - 15),
            cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv.LINE_AA,
        )

    y_min = max(0, int(corners[:, 1].min()) - 180)
    y_max = min(h, int(corners[:, 1].max()) + 180)
    orig_crop = vis_orig[y_min:y_max, 0:w]

    # Resize both halves to 600 px height for clean side-by-side viewing
    target_h = 600
    scale_orig = target_h / float(orig_crop.shape[0])
    left = cv.resize(orig_crop, (int(orig_crop.shape[1] * scale_orig), target_h))

    vis_warp = warped_board.copy()
    s = vis_warp.shape[0]
    # Draw subtle center crosshair and border frame to verify squareness and centering
    cv.line(vis_warp, (s // 2, 0), (s // 2, s - 1), (0, 255, 0), 1)
    cv.line(vis_warp, (0, s // 2), (s - 1, s // 2), (0, 255, 0), 1)
    cv.rectangle(vis_warp, (2, 2), (s - 3, s - 3), (0, 255, 0), 2)
    right = cv.resize(vis_warp, (target_h, target_h))

    combined = np.hstack([left, right])
    if label_text:
        header = np.full((36, combined.shape[1], 3), 25, dtype=np.uint8)
        cv.putText(
            header, label_text, (12, 25),
            cv.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv.LINE_AA,
        )
        combined = np.vstack([header, combined])
    return combined
