import cv2 as cv
import numpy as np


# Six straight directions in axial coordinates (q, r) for pointy-top hexagons (horizontal rows)
HEX_DIRECTIONS = [
    (1, 0),    # East
    (-1, 0),   # West
    (0, 1),    # South-East
    (0, -1),   # North-West
    (1, -1),   # North-East
    (-1, 1),   # South-West
]

# Axial coordinates of the 6 printed corner symbols on the Ingenious 2-player board (Tema1.pdf Fig. 3)
PRINTED_CORNERS = {
    'R': (0, -5),   # top-left (red)
    'G': (5, -5),   # top-right (green)
    'P': (-5, 0),   # mid-left (purple)
    'B': (5, 0),    # mid-right (blue)
    'Y': (-5, 5),   # bottom-left (yellow)
    'O': (0, 5),    # bottom-right (orange)
}

# Negative label IDs used inside the 2D label_mask for the 6 printed corners
PRINTED_MASK_IDS = {'R': -1, 'G': -2, 'O': -3, 'B': -4, 'Y': -5, 'P': -6}

# BGR display colors for debug overlays
COLOR_BGR = {
    'R': (40, 40, 235),
    'G': (60, 200, 60),
    'O': (30, 145, 245),
    'B': (235, 175, 50),
    'Y': (30, 225, 240),
    'P': (200, 70, 200),
}


def build_axial_layout(radius=5):
    """Build the canonical 91-cell axial layout matching Tema1.pdf Fig. 3 (1..85 + 6 corners)."""
    corner_by_coord = {coord: color for color, coord in PRINTED_CORNERS.items()}

    id_to_coord = {}
    coord_to_id = {}
    playable_ids = []
    next_id = 1

    # Row-major top-to-bottom (r = -5..+5), left-to-right (q ascending)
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

    # Precompute neighbors for every cell (playable and printed)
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

    dark = (gray < params.printed_gray_thresh).astype(np.uint8) * 255
    k = max(5, int(round(size * 0.007)) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    dark = cv.morphologyEx(dark, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(dark, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    min_area = params.printed_area_min_ratio * (size * size)
    max_area = params.printed_area_max_ratio * (size * size)
    margin = params.printed_roi_margin * size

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
        if margin < cx < (size - margin) and margin < cy < (size - margin):
            blobs.append((cx, cy, area))

    if len(blobs) != 6:
        raise RuntimeError(
            'Expected 6 printed corner blobs on empty board, found %d.' % len(blobs)
        )

    # Sort into top pair (R, G), middle pair (P, B), bottom pair (Y, O)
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

    # Least-squares affine fit: [q, r, 1] @ coeffs = [x, y]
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
    coeffs, _, _, _ = np.linalg.lstsq(a_mat, b_mat, rcond=None)  # shape (3, 2)

    # Measure fit residuals on the 6 anchor corners
    predicted_anchors = a_mat @ coeffs
    residuals = np.linalg.norm(predicted_anchors - b_mat, axis=1)

    # Basis vectors: step along +q is horizontal spacing dx; row step along (r=+1, q=-0.5) is dy
    dx = float(np.linalg.norm(coeffs[0]))
    dy = float(abs(coeffs[1, 1]))
    hex_radius = dx / np.sqrt(3.0)             # circumradius of pointy-top hex
    inner_radius = hex_radius * params.inner_mask_ratio

    centers = {}
    outer_polygons = {}
    inner_polygons = {}
    label_mask = np.zeros((size, size), dtype=np.int16)
    cell_pixels = {}

    for cell_id, (q, r) in layout['id_to_coord'].items():
        pos = np.array([float(q), float(r), 1.0], dtype=np.float64) @ coeffs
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


def draw_hex_grid_debug(warped_board, grid, show_inner_masks=True, show_ids=True, label_text=''):
    """Overlay the 91 hex boundaries, shrunk inner masks, and cell numbers (1..85 + corners)."""
    vis = warped_board.copy()

    # Draw outer hex boundaries (cyan) and shrunk inner masks (green)
    for cell_id, poly in grid['outer_polygons'].items():
        color = (220, 210, 60) if isinstance(cell_id, int) else COLOR_BGR[cell_id]
        thickness = 1 if isinstance(cell_id, int) else 3
        cv.polylines(vis, [poly], isClosed=True, color=color, thickness=thickness, lineType=cv.LINE_AA)

        if show_inner_masks:
            in_poly = grid['inner_polygons'][cell_id]
            in_col = (0, 230, 0) if isinstance(cell_id, int) else COLOR_BGR[cell_id]
            cv.polylines(vis, [in_poly], isClosed=True, color=in_col, thickness=1, lineType=cv.LINE_AA)

    # Mark measured printed corner centroids with small white crosshairs to visualize fit accuracy
    for key, (mx, my) in grid['detected_corners'].items():
        cv.drawMarker(
            vis, (int(round(mx)), int(round(my))), (255, 255, 255),
            markerType=cv.MARKER_CROSS, markerSize=14, thickness=2,
        )

    if show_ids:
        for cell_id, (cx, cy) in grid['centers'].items():
            text = str(cell_id)
            font_scale = 0.55 if isinstance(cell_id, int) else 0.70
            thickness = 2
            (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            tx = int(round(cx - tw * 0.5))
            ty = int(round(cy + th * 0.5))
            # Dark outline + crisp foreground so numbers stay readable on both white and dark cells
            cv.putText(
                vis, text, (tx, ty),
                cv.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2, cv.LINE_AA,
            )
            fg = (255, 255, 255) if isinstance(cell_id, int) else COLOR_BGR[cell_id]
            cv.putText(
                vis, text, (tx, ty),
                cv.FONT_HERSHEY_SIMPLEX, font_scale, fg, thickness, cv.LINE_AA,
            )

    if label_text:
        header = np.full((38, vis.shape[1], 3), 25, dtype=np.uint8)
        cv.putText(
            header, label_text, (14, 26),
            cv.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv.LINE_AA,
        )
        vis = np.vstack([header, vis])
    return vis


def render_label_mask_debug(grid):
    """Render the 2D shrunk label_mask as a readable color image showing cells and safety gaps."""
    mask = grid['label_mask']
    size = mask.shape[0]
    vis = np.full((size, size, 3), 20, dtype=np.uint8)

    # Color playable cells in a gentle alternating palette so gaps between cells stand out clearly
    for cell_id in grid['playable_ids']:
        q, r = grid['id_to_coord'][cell_id]
        palette_idx = (q - r) % 3
        palette = [(70, 130, 180), (90, 170, 120), (160, 120, 90)]
        vis[mask == cell_id] = palette[palette_idx]

    for key, mask_val in PRINTED_MASK_IDS.items():
        vis[mask == mask_val] = COLOR_BGR[key]

    # Draw outer hex borders thinly so the safety buffer around each inner hex is obvious
    for cell_id, poly in grid['outer_polygons'].items():
        cv.polylines(vis, [poly], isClosed=True, color=(190, 190, 190), thickness=1, lineType=cv.LINE_AA)
        cx, cy = grid['centers'][cell_id]
        text = str(cell_id)
        (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv.putText(
            vis, text, (int(cx - tw * 0.5), int(cy + th * 0.5)),
            cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA,
        )
    return vis
