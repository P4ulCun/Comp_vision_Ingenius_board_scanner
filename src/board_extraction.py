import sys
import cv2 as cv
import numpy as np


def segment_board_mask(image, params):
    """Segment the cool-toned Ingenious board from the warm wooden table using B - R."""
    b, _, r = cv.split(image)
    diff = b.astype(np.int16) - r.astype(np.int16)
    mask = (diff > params.br_diff_threshold).astype(np.uint8) * 255

    k = params.morph_kernel_size
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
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
        (rough_corners[0], rough_corners[1]), # top
        (rough_corners[1], rough_corners[2]), # right
        (rough_corners[2], rough_corners[3]), # bottom
        (rough_corners[3], rough_corners[0]), # left
    ]

    lines = []
    inlier_counts = []
    for p1, p2 in edges:
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        if length == 0:
            raise RuntimeError('Degenerate board edge with zero length.')
        unit = vec / length
        margin = params.edge_trim_ratio * length # width of the box
        max_perp = params.edge_perp_ratio * length # height of the box

        rel = pts - p1 # shift origin to p1
        proj = np.matmul(rel, unit) # projection along the edge
        # in selection, keep points that are in that margin threshold
        perp = np.abs(rel[:, 0] * (-unit[1]) + rel[:, 1] * unit[0]) # perpendicular distance
        # -unit[1], unit[0] is perpendicular vector to unit
        # in selection, keep points that are within max_perp threshold
        sel = (proj > margin) & (proj < length - margin) & (perp < max_perp)

        if np.count_nonzero(sel) < 67: # fallback
            line = np.array([[unit[0]], [unit[1]], [p1[0]], [p1[1]]], dtype=np.float32) # just a line from p1
        else:
            line = cv.fitLine(pts[sel], cv.DIST_HUBER, 0, 0.01, 0.01) # builds new line from points inside the box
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
    avg_h = (left_h + right_h) * 0.5
    aspect_ratio = ((top_w + bot_w) * 0.5) / avg_h if avg_h > 0 else 0.0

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
