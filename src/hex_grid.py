import cv2 as cv
import numpy as np


# Six straight directions in axial coordinates (q, r) for pointy-top hexagons (horizontal rows)
HEX_DIRECTIONS = [
    (1, 0), # East
    (-1, 0), # West
    (0, 1), # South-East
    (0, -1), # North-West
    (1, -1), # North-East
    (-1, 1), # South-West
]

# Axial coordinates of the 6 printed corner symbols on the Ingenious 2-player board (Tema1.pdf Fig. 3)
PRINTED_CORNERS = {
    'R': (0, -5), # top-left (red)
    'G': (5, -5), # top-right (green)
    'P': (-5, 0), # mid-left (pink)
    'B': (5, 0), # mid-right (blue)
    'Y': (-5, 5), # bottom-left (yellow)
    'O': (0, 5), # bottom-right (orange)
}

# Negative label IDs used inside the 2D label_mask for the 6 printed corners
PRINTED_MASK_IDS = {'R': -1, 'G': -2, 'O': -3, 'B': -4, 'Y': -5, 'P': -6}


def build_axial_layout(radius=5):
    """Build the canonical 91-cell axial layout matching Tema1.pdf Fig. 3 (1..85 + 6 corners)."""
    corner_by_coord = {coord: color for color, coord in PRINTED_CORNERS.items()}

    id_to_coord = {}
    coord_to_id = {}
    playable_ids = []
    next_id = 1

    for r in range(-radius, radius + 1):
        q_min = max(-radius, -radius - r)
        q_max = min(radius, radius - r)
        for q in range(q_min, q_max + 1):
            coord = (q, r)
            if coord in corner_by_coord:
                cell_id = corner_by_coord[coord]
            else:
                cell_id = next_id
                playable_ids.append(cell_id)
                next_id += 1
            id_to_coord[cell_id] = coord
            coord_to_id[coord] = cell_id

    neighbors = {}
    for cell_id, (q, r) in id_to_coord.items():
        nbrs = []
        for dq, dr in HEX_DIRECTIONS:
            nb = coord_to_id.get((q + dq, r + dr))
            if nb is not None:
                nbrs.append(nb)
        neighbors[cell_id] = nbrs

    return {
        'id_to_coord': id_to_coord,
        'coord_to_id': coord_to_id,
        'playable_ids': playable_ids,
        'printed_corners': dict(PRINTED_CORNERS),
        'neighbors': neighbors,
    }


def is_adjacent(grid, cell_a, cell_b):
    """Return True if two cell IDs share an edge on the hex board."""
    return cell_b in grid['neighbors'].get(cell_a, ())


def detect_printed_corners(empty_warped, params):
    """Detect the 6 printed corner hex centroids on the warped empty reference board."""
    size = empty_warped.shape[0]
    gray = cv.cvtColor(empty_warped, cv.COLOR_BGR2GRAY)

    dark = (gray < params.printed_gray_thresh).astype(np.uint8) * 255 # masc capturing the dark 6 pieces
    k = max(5, int(round(size * 0.007))) # big enough kernel to cover the line noise
    if k % 2 == 0:
        k += 1 # odd to have a center
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    dark = cv.morphologyEx(dark, cv.MORPH_CLOSE, kernel) # run morph_close to remove dark line on purple and blue

    contours, _ = cv.findContours(dark, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    min_area = params.printed_area_min_ratio * (size * size)
    max_area = params.printed_area_max_ratio * (size * size)
    # approximately size of a hex
    margin = params.printed_roi_margin * size # cut off some of the dark border

    blobs = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if not (min_area < area < max_area):
            continue
        moments = cv.moments(cnt)
        if moments['m00'] == 0:
            continue
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        # m00 is area, m10 is sum of all x coords, m01 is sum of all y coords
        # cx, cy is center coords
        if margin < cx < (size - margin) and margin < cy < (size - margin):
            blobs.append((cx, cy, area))

    if len(blobs) != 6:
        raise RuntimeError(f'Expected 6 printed corner blobs on empty board, found {len(blobs)}.')

    blobs.sort(key=lambda b: b[1])
    top_pair = sorted(blobs[0:2], key=lambda b: b[0])
    mid_pair = sorted(blobs[2:4], key=lambda b: b[0])
    bot_pair = sorted(blobs[4:6], key=lambda b: b[0])

    return {
        'R': (top_pair[0][0], top_pair[0][1]),
        'G': (top_pair[1][0], top_pair[1][1]),
        'P': (mid_pair[0][0], mid_pair[0][1]),
        'B': (mid_pair[1][0], mid_pair[1][1]),
        'Y': (bot_pair[0][0], bot_pair[0][1]),
        'O': (bot_pair[1][0], bot_pair[1][1]),
    }


def _hex_polygon(cx, cy, circumradius):
    """Return 6 (x, y) int32 vertices of a pointy-top regular hexagon centered at (cx, cy)."""
    angles = np.deg2rad(np.arange(6) * 60.0 + 30.0)
    xs = cx + circumradius * np.cos(angles)
    ys = cy + circumradius * np.sin(angles)
    return np.round(np.stack([xs, ys], axis=1)).astype(np.int32)


def fit_hex_grid(empty_warped, params):
    """Calibrate all 91 hex cell centers, polygons, and the 2D inner label mask."""
    size = empty_warped.shape[0]
    layout = build_axial_layout(params.hex_board_radius)
    detected_corners = detect_printed_corners(empty_warped, params)

    a_rows = []
    b_rows = []
    corner_keys = ['R', 'G', 'P', 'B', 'Y', 'O']
    for key in corner_keys:
        q, r = PRINTED_CORNERS[key]
        cx, cy = detected_corners[key]
        a_rows.append([float(q), float(r), 1.0])
        b_rows.append([cx, cy])

    a_mat = np.array(a_rows, dtype=np.float64)
    b_mat = np.array(b_rows, dtype=np.float64)
    coeffs, _, _, _ = np.linalg.lstsq(a_mat, b_mat, rcond=None)

    # diagnostics
    predicted_anchors = np.matmul(a_mat, coeffs)
    residuals = np.linalg.norm(predicted_anchors - b_mat, axis=1)
    # end of diagnostics

    dx = float(np.linalg.norm(coeffs[0]))
    dy = float(abs(coeffs[1, 1])) # r coord is slanted -> take only y
    hex_radius = dx / np.sqrt(3.0)
    inner_radius = hex_radius * params.inner_mask_ratio

    centers = {}
    outer_polygons = {}
    inner_polygons = {}
    label_mask = np.zeros((size, size), dtype=np.int16)
    cell_pixels = {}

    for cell_id, (q, r) in layout['id_to_coord'].items():
        pos = np.matmul(np.array([float(q), float(r), 1.0], dtype=np.float64), coeffs)
        cx, cy = float(pos[0]), float(pos[1])
        centers[cell_id] = (cx, cy)

        outer_poly = _hex_polygon(cx, cy, hex_radius)
        inner_poly = _hex_polygon(cx, cy, inner_radius)
        outer_polygons[cell_id] = outer_poly
        inner_polygons[cell_id] = inner_poly

        mask_val = cell_id if isinstance(cell_id, int) else PRINTED_MASK_IDS[cell_id]
        cv.fillConvexPoly(label_mask, inner_poly, int(mask_val))
        ys, xs = np.where(label_mask == mask_val)
        cell_pixels[cell_id] = (ys, xs)

    grid = dict(layout)
    grid.update({
        'board_size': size,
        'affine_coeffs': coeffs,
        'detected_corners': detected_corners,
        'fit_residuals': {k: float(res) for k, res in zip(corner_keys, residuals)},
        'fit_mean_err_px': float(np.mean(residuals)),
        'fit_max_err_px': float(np.max(residuals)),
        'dx': dx,
        'dy': dy,
        'hex_radius': hex_radius,
        'inner_radius': inner_radius,
        'safety_buffer_px': (dx * 0.5) * (1.0 - params.inner_mask_ratio),
        'centers': centers,
        'outer_polygons': outer_polygons,
        'inner_polygons': inner_polygons,
        'label_mask': label_mask,
        'cell_pixels': cell_pixels,
    })
    return grid
