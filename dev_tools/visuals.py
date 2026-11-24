"""Visualization, overlay drawing, and diagnostic plotting helpers for development."""

import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from hex_grid import PRINTED_MASK_IDS


# BGR display colors for debug overlays
COLOR_BGR = {
    'R': (40, 40, 235),
    'G': (60, 200, 60),
    'O': (30, 145, 245),
    'B': (235, 175, 50),
    'Y': (30, 225, 240),
    'P': (200, 70, 200),
}


def show_image(title, image, scale=0.3):
    """Display an image resized by scale and wait for a key press (Lab 6 helper)."""
    if scale != 1.0:
        image = cv.resize(image, (0, 0), fx=scale, fy=scale)
    cv.imshow(title, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def build_contact_sheet(tiles, cols=4, tile_size=400):
    """Arrange a list of (label, bgr_image) pairs into a single grid image."""
    if not tiles:
        return None
    header_h = 28
    cell_h = tile_size + header_h
    rows = int(np.ceil(len(tiles) / float(cols)))
    canvas = np.full((rows * cell_h, cols * tile_size, 3), 25, dtype=np.uint8)
    for idx, (label, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        resized = cv.resize(img, (tile_size, tile_size))
        y0, x0 = r * cell_h, c * tile_size
        cv.putText(
            canvas, label, (x0 + 8, y0 + 20),
            cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv.LINE_AA,
        )
        canvas[y0 + header_h:y0 + cell_h, x0:x0 + tile_size] = resized
    return canvas


# --- Step 1.1: Board extraction diagnostics ---

def compute_border_alignment_score(warped_board, ref_warped_board):
    """Measure correlation on the 4 printed corner-emblem patches (invariant to placed pieces)."""
    g1 = cv.cvtColor(warped_board, cv.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv.cvtColor(ref_warped_board, cv.COLOR_BGR2GRAY).astype(np.float32)
    s = warped_board.shape[0]
    a, b = int(0.03 * s), int(0.18 * s)
    c, d = int(0.82 * s), int(0.97 * s)

    patches1 = [g1[a:b, a:b], g1[a:b, c:d], g1[c:d, a:b], g1[c:d, c:d]]
    patches2 = [g2[a:b, a:b], g2[a:b, c:d], g2[c:d, a:b], g2[c:d, c:d]]
    corrs = [float(np.corrcoef(p1.ravel(), p2.ravel())[0, 1]) for p1, p2 in zip(patches1, patches2)]
    return float(np.mean(corrs)), float(np.min(corrs))


def draw_board_debug(image, corners, warped_board, label_text=''):
    """Build a side-by-side debug image: original with detected quad | warped board with guides."""
    h, w = image.shape[:2]
    vis_orig = image.copy()
    pts_int = np.round(corners).astype(np.int32)
    cv.polylines(vis_orig, [pts_int], isClosed=True, color=(0, 255, 0), thickness=6)

    for name, pt in zip(['TL', 'TR', 'BR', 'BL'], pts_int):
        cv.circle(vis_orig, tuple(pt), 18, (0, 0, 255), -1)
        cv.putText(
            vis_orig, name, (pt[0] + 15, pt[1] - 15),
            cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv.LINE_AA,
        )

    y_min = max(0, int(corners[:, 1].min()) - 180)
    y_max = min(h, int(corners[:, 1].max()) + 180)
    orig_crop = vis_orig[y_min:y_max, 0:w]

    target_h = 600
    scale_orig = target_h / float(orig_crop.shape[0])
    left = cv.resize(orig_crop, (int(orig_crop.shape[1] * scale_orig), target_h))

    vis_warp = warped_board.copy()
    s = vis_warp.shape[0]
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


# --- Step 1.2: Hex grid diagnostics ---

def draw_hex_grid_debug(warped_board, grid, show_inner_masks=True, show_ids=True, label_text=''):
    """Overlay the 91 hex boundaries, shrunk inner masks, and cell numbers (1..85 + corners)."""
    vis = warped_board.copy()

    for cell_id, poly in grid['outer_polygons'].items():
        color = (220, 210, 60) if isinstance(cell_id, int) else COLOR_BGR[cell_id]
        thickness = 1 if isinstance(cell_id, int) else 3
        cv.polylines(vis, [poly], isClosed=True, color=color, thickness=thickness, lineType=cv.LINE_AA)

        if show_inner_masks:
            in_poly = grid['inner_polygons'][cell_id]
            in_col = (0, 230, 0) if isinstance(cell_id, int) else COLOR_BGR[cell_id]
            cv.polylines(vis, [in_poly], isClosed=True, color=in_col, thickness=1, lineType=cv.LINE_AA)

    for _, (mx, my) in grid['detected_corners'].items():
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

    palette = [(70, 130, 180), (90, 170, 120), (160, 120, 90)]
    for cell_id in grid['playable_ids']:
        q, r = grid['id_to_coord'][cell_id]
        vis[mask == cell_id] = palette[(q - r) % 3]

    for key, mask_val in PRINTED_MASK_IDS.items():
        vis[mask == mask_val] = COLOR_BGR[key]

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


# --- Steps 1.3 & 1.4: Occupancy diagnostics ---

def draw_occupancy_debug(warped_board, grid, scores, occupied_prev, new_pair, gt_pair=None, label_text=''):
    """Draw previous occupied cells (cyan), newly detected pair (green/red), and cell scores."""
    vis = warped_board.copy()
    for cid in occupied_prev:
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=(255, 220, 40), thickness=2, lineType=cv.LINE_AA,
        )

    is_match = (gt_pair is None) or (tuple(sorted(new_pair)) == tuple(sorted(gt_pair)))
    new_color = (0, 255, 0) if is_match else (0, 0, 255)
    for cid in new_pair:
        cv.polylines(
            vis, [grid['outer_polygons'][cid]], isClosed=True,
            color=new_color, thickness=5, lineType=cv.LINE_AA,
        )
        cx, cy = grid['centers'][cid]
        txt = '%d (%.2f)' % (cid, scores[cid])
        (tw, _), _ = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = int(round(cx - tw * 0.5))
        ty = int(round(cy - grid['hex_radius'] - 6))
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(vis, txt, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, new_color, 2, cv.LINE_AA)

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


def save_occupancy_margin_plot(out_path, empty_scores, occupied_scores, move_margins, thresh):
    """Save a 2-panel plot of cell-level empty vs occupied scores and move-level margins."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(0.0, 1.0, 51)
    axes[0].hist(empty_scores, bins=bins, color='#4c78a8', alpha=0.8, label='Empty (n=%d)' % len(empty_scores))
    axes[0].hist(occupied_scores, bins=bins, color='#e45756', alpha=0.8, label='Occupied (n=%d)' % len(occupied_scores))
    axes[0].axvline(thresh, color='black', linestyle='--', linewidth=1.5, label='Threshold = %.2f' % thresh)
    axes[0].set_title('Cell occupancy score (non-white ratio in 70% inner hex)')
    axes[0].set_xlabel('Score')
    axes[0].set_ylabel('Cell count')
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    sorted_m = sorted(move_margins)
    axes[1].plot(range(1, len(sorted_m) + 1), sorted_m, color='#2ca02c', linewidth=2)
    axes[1].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[1].set_title('Move-level cell margin across all %d moves (sorted)' % len(sorted_m))
    axes[1].set_xlabel('Move rank (tightest -> widest)')
    axes[1].set_ylabel('min(new pair) - max(other empty)')
    axes[1].set_ylim(-0.05, 1.0)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


# --- Step 1.5: Color & symbol diagnostics ---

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


def save_templates_preview(out_path, templates, counts, color_order):
    """Save a 1x6 enlarged preview of the averaged grayscale symbol templates."""
    fig, axes = plt.subplots(1, len(color_order), figsize=(12, 2.5))
    for ax, col in zip(axes, color_order):
        ax.imshow(templates[col], cmap='gray', vmin=0, vmax=255)
        cnt = counts.get(col, 0) if counts else 0
        ax.set_title('%s (n=%d)' % (col, cnt) if cnt else col, fontsize=11, fontweight='bold')
        ax.axis('off')
    plt.suptitle('Averaged 45x45 Grayscale Symbol Templates (from train)', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def save_color_margin_plot(out_path, seg_records, color_order):
    """Save a 2-panel plot: HSV margin per color and sorted fused margin across all new segments."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    by_col = [[r['hsv_margin'] for r in seg_records if r['pred'] == c] for c in color_order]
    axes[0].boxplot(by_col, tick_labels=color_order, patch_artist=True)
    axes[0].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[0].set_title('Gate 1 (HSV inRange) margin per color (n=%d new segments)' % len(seg_records))
    axes[0].set_xlabel('Predicted color')
    axes[0].set_ylabel('top1_ratio - top2_ratio')
    axes[0].grid(alpha=0.25)

    sorted_fm = sorted(r['fused_margin'] for r in seg_records)
    axes[1].plot(range(1, len(sorted_fm) + 1), sorted_fm, color='#2ca02c', linewidth=2)
    axes[1].axhline(0.0, color='red', linestyle='--', linewidth=1.2)
    axes[1].set_title('Fused (A + T) z-score margin across all %d segments' % len(sorted_fm))
    axes[1].set_xlabel('Segment rank (tightest -> widest)')
    axes[1].set_ylabel('top1_fused - top2_fused')
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def render_segment_card(rec, size=240):
    """Render a zoomed 81x81 cell patch with Gate 1, Gate 2, and fused classification details."""
    patch_vis = cv.resize(rec['patch'], (size, size), interpolation=cv.INTER_NEAREST)
    scale = size / float(rec['patch'].shape[0])
    cv.circle(patch_vis, (size // 2, size // 2), int(round(28 * scale)), (0, 255, 0), 1, cv.LINE_AA)

    footer = np.full((74, size, 3), 25, dtype=np.uint8)
    status_col = (0, 230, 0) if rec['ok'] else (0, 0, 255)
    line1 = '%s/%s c%d: %s (GT:%s)' % (rec['split'][:2], rec['tag'], rec['cid'], rec['pred'], rec['gt'] or '?')
    line2 = 'A:%s(%.2f) > %s | m=%.2f' % (rec['pred_hsv'], rec['hsv_top1'], rec['hsv_top2'], rec['hsv_margin'])
    line3 = 'T:%s(%.2f) | fm=%.2f %s' % (
        rec['pred_shape'], rec['shape_top1'], rec['fused_margin'],
        'OK' if rec['group_agree'] else 'DIFF!',
    )
    cv.putText(footer, line1, (6, 20), cv.FONT_HERSHEY_SIMPLEX, 0.48, status_col, 1, cv.LINE_AA)
    cv.putText(footer, line2, (6, 43), cv.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv.LINE_AA)
    cv.putText(footer, line3, (6, 65), cv.FONT_HERSHEY_SIMPLEX, 0.45, (180, 235, 255), 1, cv.LINE_AA)
    return np.vstack([patch_vis, footer])


# --- Step 2.4: Score-board diagnostics ---

def draw_scoreboard_debug(sb_warped, sb_grid, score_vector, color_order, label_text=''):
    """Overlay the detected 6x19 grid and highlight the 6 detected cube cells."""
    vis = sb_warped.copy()
    _, w = vis.shape[:2]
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
