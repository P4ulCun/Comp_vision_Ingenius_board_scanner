"""Generate a side-by-side figure mapping the 91-cell hex mask (q, r) to the 11x11 axial matrix.

Uses the exact hex grid calibration from src/hex_grid.py and matrix indexing from src/scoring.py:
    matrix_row = r + radius   (0..10)
    matrix_col = q + radius   (0..10)

Usage:
    python dev_tools/plot_hex_matrix_mapping.py
    python dev_tools/plot_hex_matrix_mapping.py --show
    python dev_tools/plot_hex_matrix_mapping.py --out poze_progres/hex_matrix_mapping.png
"""

import argparse
import os
import sys
import cv2 as cv
import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TOOLS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from parameters import Parameters
from board_extraction import extract_board
from hex_grid import fit_hex_grid


# Matplotlib RGB hex colors for the 6 printed corner symbols
CORNER_HEX_COLORS = {
    'R': '#e03c31',
    'G': '#3cb043',
    'O': '#f5821f',
    'B': '#2ea3f2',
    'Y': '#f2d027',
    'P': '#a84cc4',
}

# Soft alternating row tints so corresponding rows stand out clearly between both panels
ROW_TINTS = [
    '#dbeafe', '#e0f2fe', '#dcfce7', '#ecfccb', '#fef9c3',
    '#ffedd5', '#fee2e2', '#fce7f3', '#f3e8ff', '#e0e7ff', '#e2e8f0',
]


def plot_hex_and_matrix(grid, radius=5, out_path=None, show=False):
    """Build a 2-panel figure: left = hex mask with (q, r), right = 11x11 matrix [r+5, q+5]."""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    side = 2 * radius + 1
    fig, (ax_hex, ax_mat) = plt.subplots(1, 2, figsize=(22, 11), gridspec_kw={'width_ratios': [1.05, 1.0]})
    fig.patch.set_facecolor('#ffffff')

    # ------------------------------------------------------------------
    # LEFT PANEL: 91-cell hexagonal mask (outer hex + 70% inner mask)
    # ------------------------------------------------------------------
    all_pts = np.vstack(list(grid['outer_polygons'].values()))
    pad = 45
    ax_hex.set_xlim(all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad)
    ax_hex.set_ylim(all_pts[:, 1].max() + pad, all_pts[:, 1].min() - pad)  # invert Y to match image
    ax_hex.set_aspect('equal')
    ax_hex.set_facecolor('#1b222c')
    ax_hex.set_title(
        'Hexagon Mask (91 cells: 1..85 playable + 6 printed corners)\n'
        'Label: Cell ID  |  Axial (q, r)  |  Matrix [r+5, q+5]',
        fontsize=12.5, fontweight='bold', pad=12,
    )
    ax_hex.set_xlabel('Warped board X (px, 1260x1260)', fontsize=10)
    ax_hex.set_ylabel('Warped board Y (px, 1260x1260)', fontsize=10)

    for cell_id, (q, r) in grid['id_to_coord'].items():
        row_idx = r + radius
        col_idx = q + radius
        outer_poly = grid['outer_polygons'][cell_id]
        inner_poly = grid['inner_polygons'][cell_id]
        cx, cy = grid['centers'][cell_id]

        is_corner = not isinstance(cell_id, int)
        fill_col = CORNER_HEX_COLORS[cell_id] if is_corner else ROW_TINTS[row_idx]
        dark_bg = is_corner and cell_id != 'Y'
        text_col = '#ffffff' if dark_bg else '#111827'
        mat_col = '#fef08a' if dark_bg else '#1d4ed8'

        # Outer cell boundary (100% hex)
        ax_hex.add_patch(Polygon(
            outer_poly, closed=True,
            facecolor='#2a3441', edgecolor='#94a3b8', linewidth=1.0,
        ))
        # Shrunk inner mask (70% radius, 10 px safety buffer)
        ax_hex.add_patch(Polygon(
            inner_poly, closed=True,
            facecolor=fill_col, edgecolor='#0f172a' if not is_corner else '#ffffff',
            linewidth=1.2 if is_corner else 0.7, alpha=0.95,
        ))

        ax_hex.text(
            cx, cy - 11, str(cell_id),
            ha='center', va='center', fontsize=8.5, fontweight='bold', color=text_col,
        )
        ax_hex.text(
            cx, cy + 1, f'({q},{r})',
            ha='center', va='center', fontsize=6.4, color=text_col,
        )
        ax_hex.text(
            cx, cy + 12, f'[{row_idx},{col_idx}]',
            ha='center', va='center', fontsize=6.2,
            color=mat_col, fontweight='bold',
        )

    # ------------------------------------------------------------------
    # RIGHT PANEL: Converted 11x11 axial matrix board[r + 5, q + 5]
    # ------------------------------------------------------------------
    ax_mat.set_xlim(-0.5, side - 0.5)
    ax_mat.set_ylim(side - 0.5, -0.5)
    ax_mat.set_aspect('equal')
    ax_mat.set_xticks(range(side))
    ax_mat.set_yticks(range(side))
    ax_mat.set_xticklabels([f'{c}\n(q={c - radius})' for c in range(side)], fontsize=8.5)
    ax_mat.set_yticklabels([f'{r_i} (r={r_i - radius})' for r_i in range(side)], fontsize=8.5)
    ax_mat.set_xlabel('Matrix col = q + 5', fontsize=10.5, fontweight='bold')
    ax_mat.set_ylabel('Matrix row = r + 5', fontsize=10.5, fontweight='bold')
    ax_mat.set_title(
        'Converted 11x11 Axial Matrix: board[r + 5, q + 5]\n'
        '91 valid cells + 30 unused corners (|q + r| > 5, empty "")',
        fontsize=12.5, fontweight='bold', pad=12,
    )

    for row_idx in range(side):
        for col_idx in range(side):
            q = col_idx - radius
            r = row_idx - radius
            cell_id = grid['coord_to_id'].get((q, r))

            if cell_id is None:
                # Out-of-hexagon sentinel slot (always '' in src/scoring.py)
                ax_mat.add_patch(Rectangle(
                    (col_idx - 0.5, row_idx - 0.5), 1.0, 1.0,
                    facecolor='#e5e7eb', edgecolor='#cbd5e1', linewidth=0.9, hatch='///',
                ))
                ax_mat.text(
                    col_idx, row_idx, 'out\n""',
                    ha='center', va='center', fontsize=6.5, color='#6b7280',
                )
            else:
                is_corner = not isinstance(cell_id, int)
                fill_col = CORNER_HEX_COLORS[cell_id] if is_corner else ROW_TINTS[row_idx]
                dark_bg = is_corner and cell_id != 'Y'
                text_col = '#ffffff' if dark_bg else '#111827'
                mat_col = '#fef08a' if dark_bg else '#1d4ed8'

                ax_mat.add_patch(Rectangle(
                    (col_idx - 0.5, row_idx - 0.5), 1.0, 1.0,
                    facecolor=fill_col, edgecolor='#334155', linewidth=1.1,
                ))
                ax_mat.text(
                    col_idx, row_idx - 0.27, str(cell_id),
                    ha='center', va='center', fontsize=8.5, fontweight='bold', color=text_col,
                )
                ax_mat.text(
                    col_idx, row_idx + 0.02, f'({q},{r})',
                    ha='center', va='center', fontsize=6.6, color=text_col,
                )
                ax_mat.text(
                    col_idx, row_idx + 0.29, f'[{row_idx},{col_idx}]',
                    ha='center', va='center', fontsize=6.4,
                    color=mat_col, fontweight='bold',
                )

    # Footer explaining axial-to-matrix mapping
    fig.text(
        0.5, 0.018,
        'Axial-to-matrix mapping: (q, r) -> board[r + 5, q + 5]. '
        'All 6 straight hex directions use constant (dq, dr) steps: (+1,0), (-1,0), (0,+1), (0,-1), (+1,-1), (-1,+1). '
        'Row colors match across both panels.',
        ha='center', va='center', fontsize=9.5, color='#1e293b',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#f1f5f9', edgecolor='#cbd5e1'),
    )

    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.96])
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        plt.savefig(out_path, dpi=200)
        print('Saved figure to:', out_path)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Plot the 91-cell hex mask with (q, r) and converted 11x11 matrix coordinates'
    )
    parser.add_argument(
        '--out',
        default=os.path.join(TOOLS_DIR, 'debug_output', 'hex_axial_matrix_mapping.png'),
        help='Output PNG path',
    )
    parser.add_argument('--show', action='store_true', help='Also open the figure interactively')
    parser.add_argument('--data-root', default=None, help='Optional dataset root path')
    args = parser.parse_args()

    params = Parameters(data_root=args.data_root)
    empty_img = cv.imread(params.empty_board_path)
    if empty_img is None:
        raise FileNotFoundError(f'Missing empty reference board: {params.empty_board_path}')

    ref_warped, _, _ = extract_board(empty_img, params)
    grid = fit_hex_grid(ref_warped, params)
    plot_hex_and_matrix(grid, radius=params.hex_board_radius, out_path=args.out, show=args.show)


if __name__ == '__main__':
    main()
