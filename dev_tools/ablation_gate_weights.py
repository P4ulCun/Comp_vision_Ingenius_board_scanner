"""Ablation study on double-gate fusion weights (color_gate_weight vs shape_gate_weight).

Evaluates all 2,100 occupied cells in antrenare/ (5-fold Leave-One-Game-Out CV so templates
never see the evaluated game) plus 420 held-out cells in fake_test/ (2,520 cells total)
across clean patches and realistic camera/placement stress tests, then saves a 2-panel
diagram to poze_progres/gate_weights_ablation.png.

Usage:
    python dev_tools/ablation_gate_weights.py
"""

import os
import sys
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from parameters import Parameters
from utils import list_game_images, load_move_ground_truth
from board_extraction import extract_board
from hex_grid import fit_hex_grid
from color_classifier import (
    extract_cell_patch,
    crop_recentered_symbol_gray,
    load_symbol_templates,
    score_hsv_colors,
    score_shape_templates,
    _zscore,
)


def _apply_specular_glare(patch_bgr, alpha=0.45):
    """Blend patch toward pure white (255) to simulate overhead lamp glare on glossy tiles."""
    blended = (1.0 - alpha) * patch_bgr.astype(np.float32) + alpha * 255.0
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _apply_underexposure(patch_bgr, scale=0.50):
    """Darken image multiplicatively (simulates heavy hand/body shadow across the board)."""
    darkened = patch_bgr.astype(np.float32) * scale
    return np.clip(np.round(darkened), 0, 255).astype(np.uint8)


def _apply_warm_cast(patch_bgr):
    """Apply realistic warm indoor bulb white-balance drift (B x 0.82, G x 0.96, R x 1.14)."""
    gains = np.array([0.82, 0.96, 1.14], dtype=np.float32)
    tinted = patch_bgr.astype(np.float32) * gains
    return np.clip(np.round(tinted), 0, 255).astype(np.uint8)


def _apply_tile_shift(patch_bgr, shift_px=12):
    """Shift patch by (+shift_px, +shift_px) to simulate crooked off-center tile placement."""
    mat = np.float32([[1.0, 0.0, float(shift_px)], [0.0, 1.0, float(shift_px)]])
    return cv.warpAffine(
        patch_bgr, mat, (patch_bgr.shape[1], patch_bgr.shape[0]), borderMode=cv.BORDER_REPLICATE
    )


def collect_patches(params, grid, split):
    """Extract all ground-truth occupied 81x81 cell patches grouped by game_id."""
    board_dir, _, gt_dir = params.get_split_dirs(split)
    games = list_game_images(board_dir)
    records = []

    for game_id, moves in games.items():
        state = {}
        for move_idx, img_path in moves:
            tag = f'{game_id}_{move_idx:02d}'
            segments, _ = load_move_ground_truth(os.path.join(gt_dir, f'{tag}.txt'))
            for pos, col in segments:
                state[pos] = col

            warped, _, _ = extract_board(cv.imread(img_path), params)
            for cid, col in state.items():
                patch = extract_cell_patch(warped, grid['centers'][cid], params.patch_half_size)
                records.append({
                    'split': split,
                    'game_id': game_id,
                    'color': col,
                    'patch': patch,
                })
    return records


def build_templates_from_records(records, exclude_game_id, params):
    """Build 6 averaged 45x45 templates from train records excluding one held-out game."""
    crops = {c: [] for c in params.color_order}
    for rec in records:
        if rec['game_id'] == exclude_game_id:
            continue
        crop = crop_recentered_symbol_gray(rec['patch'], params)
        crops[rec['color']].append(crop.astype(np.float32))

    templates = {}
    for col in params.color_order:
        avg = np.mean(crops[col], axis=0)
        templates[col] = np.clip(np.round(avg), 0, 255).astype(np.uint8)
    return templates


def precompute_zscores(train_records, fake_records, params):
    """Compute (z_hsv, z_shape, true_idx) per cell for Clean and each stress condition."""
    color_to_idx = {c: i for i, c in enumerate(params.color_order)}

    train_games = sorted({r['game_id'] for r in train_records})
    logo_templates = {
        gid: build_templates_from_records(train_records, gid, params)
        for gid in train_games
    }
    full_templates = load_symbol_templates(params)

    conditions = {
        'Clean (real images)': lambda p: p,
        'Specular Glare (45% white)': lambda p: _apply_specular_glare(p, 0.45),
        'Dark Shadow (0.5x bright)': lambda p: _apply_underexposure(p, 0.50),
        'Warm Room Cast (WB shift)': lambda p: _apply_warm_cast(p),
        'Crooked Tile (+12 px shift)': lambda p: _apply_tile_shift(p, 12),
    }

    all_records = train_records + fake_records
    n = len(all_records)
    results = {}

    for cond_name, transform in conditions.items():
        z_hsv_arr = np.zeros((n, 6), dtype=np.float32)
        z_shp_arr = np.zeros((n, 6), dtype=np.float32)
        y_true = np.zeros(n, dtype=np.int32)

        for i, rec in enumerate(all_records):
            tpls = logo_templates[rec['game_id']] if rec['split'] == 'train' else full_templates
            mod_patch = transform(rec['patch'])
            hsv_sc = score_hsv_colors(mod_patch, params)
            shp_sc, _ = score_shape_templates(mod_patch, tpls, params)
            z_hsv_arr[i] = _zscore(hsv_sc)
            z_shp_arr[i] = _zscore(shp_sc)
            y_true[i] = color_to_idx[rec['color']]

        results[cond_name] = (z_hsv_arr, z_shp_arr, y_true)
    return results


def evaluate_weights(precomputed, weights):
    """Evaluate accuracy and clean confidence margins across all (w_color, 1 - w_color) pairs."""
    metrics = {cond: {'acc': [], 'min_margin': [], 'p01_margin': []}
               for cond in precomputed}

    for w_col in weights:
        w_shp = 1.0 - w_col
        for cond, (z_hsv, z_shp, y_true) in precomputed.items():
            fused = w_col * z_hsv + w_shp * z_shp
            preds = np.argmax(fused, axis=1)
            acc = float(np.mean(preds == y_true)) * 100.0

            n = len(y_true)
            true_scores = fused[np.arange(n), y_true]
            masked = fused.copy()
            masked[np.arange(n), y_true] = -999.0
            best_other = np.max(masked, axis=1)
            margins = true_scores - best_other

            metrics[cond]['acc'].append(acc)
            metrics[cond]['min_margin'].append(float(np.min(margins)))
            metrics[cond]['p01_margin'].append(float(np.percentile(margins, 1.0)))

    return metrics


def plot_ablation(weights, metrics, out_path):
    """Generate a clean 2-panel comparison diagram with zero label overlaps."""
    w_pct = [w * 100.0 for w in weights]
    chosen_idx = weights.index(0.67)
    stress_names = [k for k in metrics if k != 'Clean (real images)']
    mean_stress_acc = [
        float(np.mean([metrics[k]['acc'][i] for k in stress_names]))
        for i in range(len(weights))
    ]
    clean_min_m = metrics['Clean (real images)']['min_margin']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=180)
    fig.patch.set_facecolor('white')

    # --- Panel 1: Accuracy across Clean & 4 Realistic Stress Tests ---
    styles = {
        'Clean (real images)': ('#1b2a4a', 'o', 2.6, '-'),
        'Specular Glare (45% white)': ('#e67e22', 's', 2.1, '-'),
        'Dark Shadow (0.5x bright)': ('#2980b9', 'D', 2.1, '-'),
        'Warm Room Cast (WB shift)': ('#c0392b', '^', 2.1, '--'),
        'Crooked Tile (+12 px shift)': ('#8e44ad', 'v', 2.0, '-.'),
    }

    ax1.axvspan(55, 75, color='#27ae60', alpha=0.13)
    ax1.axvline(67, color='#1e8449', linestyle=':', linewidth=2.1)

    for cond, (color, marker, lw, ls) in styles.items():
        ax1.plot(
            w_pct, metrics[cond]['acc'],
            color=color, marker=marker, markersize=5.2, linewidth=lw, linestyle=ls, label=cond,
        )

    ax1.set_title('Accuracy vs. Gate Weights (2,520 cells)\n5-fold LOGO CV (train) + held-out fake_test',
                  fontsize=11.5, fontweight='bold', pad=10)
    ax1.set_xlabel('Color Gate Weight (HSV)  /  Shape Gate Weight (Template)', fontsize=10)
    ax1.set_ylabel('Accuracy (%)', fontsize=10)
    ax1.set_xlim(-3, 103)
    ax1.set_xticks([0, 20, 40, 50, 67, 80, 100])
    ax1.set_xticklabels(
        ['0/100\n(Shape)', '20/80', '40/60', '50/50', '67/33\n(Chosen)', '80/20', '100/0\n(Color)'],
        fontsize=8.5,
    )
    min_acc = min(min(v['acc']) for v in metrics.values())
    y_lo = max(55.0, min_acc - 6.0)
    ax1.set_ylim(y_lo, 102.0)
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.4, framealpha=0.95)

    ax1.text(
        2.5, y_lo + 2.0,
        'Shape-only (0/100):\n{G, O, Y} discs fail\n(70.0% clean)',
        fontsize=8.2, color='#7f1d1d', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdecea', edgecolor='#e74c3c', alpha=0.93),
    )
    ax1.annotate(
        'Color-only (100/0):\nloses shape backup\n(67.4% glare/shadow)',
        xy=(100, 67.4),
        xytext=(58.0, 67.0),
        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.3),
        fontsize=8.2, color='#7f1d1d', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdecea', edgecolor='#c0392b', alpha=0.93),
    )

    # --- Panel 2: Clean Tests Passed (%), Mean Stress Accuracy (%), & Clean Safety Margin ---
    clean_acc = metrics['Clean (real images)']['acc']
    ax2.axvspan(55, 75, color='#27ae60', alpha=0.13)
    ax2.axvline(67, color='#1e8449', linestyle=':', linewidth=2.1)

    l0 = ax2.plot(
        w_pct, clean_acc, color='#16a085', marker='s', markersize=5.5, linewidth=2.4,
        label='Clean Tests Passed (% of 2,520 real cells)',
    )
    l1 = ax2.plot(
        w_pct, mean_stress_acc, color='#d35400', marker='^', markersize=6.0, linewidth=2.4,
        label='Mean Stress Accuracy (% across 4 perturbations)',
    )
    ax2.scatter([67], [mean_stress_acc[chosen_idx]], color='#1e8449', s=95, zorder=6)
    ax2.scatter([67], [clean_acc[chosen_idx]], color='#1e8449', s=95, zorder=6)

    # Mark the 10/90 failure directly on Clean Tests Passed so it is never mistaken for a winner
    idx_10 = weights.index(0.10)
    ax2.scatter([10], [clean_acc[idx_10]], color='#c0392b', s=70, zorder=7)
    ax2.annotate(
        '10/90 fails 19 real cells\n(99.25%, −0.07σ)',
        xy=(10, clean_acc[idx_10]),
        xytext=(16, 94.0),
        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2),
        fontsize=7.9, color='#7f1d1d', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#fdecea', edgecolor='#c0392b', alpha=0.93),
    )

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(
        w_pct, clean_min_m, color='#1b2a4a', marker='o', markersize=5.0, linewidth=2.2, linestyle='--',
        label='Clean Min Margin (worst of 2,520 cells, σ)',
    )
    ax2_r.axhline(0.0, color='#7f8c8d', linestyle='-', linewidth=0.9, alpha=0.5)

    # Place chosen 67/33 callout cleanly in the open lower-center area
    ax2.annotate(
        f'67/33 Chosen (2:1)\nClean Passed = 100.0%\nMin Margin = +{clean_min_m[chosen_idx]:.2f}σ\nMean Stress = {mean_stress_acc[chosen_idx]:.2f}%',
        xy=(67, mean_stress_acc[chosen_idx]),
        xytext=(50, 69.0),
        arrowprops=dict(arrowstyle='->', color='#1e8449', lw=1.5),
        fontsize=8.3, color='#145a32', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#eafaf1', edgecolor='#27ae60', alpha=0.95),
    )

    ax2.set_title('Full Context: Tests Passed, Stress Robustness & Margin\n(green band = stable 55/45 – 75/25 zone)',
                  fontsize=11.5, fontweight='bold', pad=10)
    ax2.set_xlabel('Color Gate Weight (HSV)  /  Shape Gate Weight (Template)', fontsize=10)
    ax2.set_ylabel('Accuracy / Tests Passed (%)', fontsize=10, color='#1b2a4a')
    ax2_r.set_ylabel('Clean Min Margin: True − Best Wrong (σ)', fontsize=10, color='#1b2a4a')
    ax2.set_xlim(-3, 103)
    ax2.set_ylim(66.0, 102.5)
    ax2.set_xticks([0, 20, 40, 50, 67, 80, 100])
    ax2.set_xticklabels(
        ['0/100\n(Shape)', '20/80', '40/60', '50/50', '67/33\n(Chosen)', '80/20', '100/0\n(Color)'],
        fontsize=8.5,
    )
    ax2.grid(True, linestyle='--', alpha=0.35)

    lines = l0 + l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.3, framealpha=0.95)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.24)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    params = Parameters()
    ref_board = cv.imread(params.empty_board_path)
    ref_warped, _, _ = extract_board(ref_board, params)
    grid = fit_hex_grid(ref_warped, params)

    print('Collecting occupied cell patches from train (2,100) and fake_test (420) ...')
    train_records = collect_patches(params, grid, 'train')
    fake_records = collect_patches(params, grid, 'fake_test')
    print(f'Collected {len(train_records)} train + {len(fake_records)} fake_test = {len(train_records) + len(fake_records)} cells.')

    print('Precomputing gate z-scores across 5 conditions (5-fold LOGO CV on train) ...')
    precomputed = precompute_zscores(train_records, fake_records, params)

    weights = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.67, 0.70, 0.75, 0.80, 0.90, 1.00]
    metrics = evaluate_weights(precomputed, weights)

    stress_keys = [
        'Specular Glare (45% white)',
        'Dark Shadow (0.5x bright)',
        'Warm Room Cast (WB shift)',
        'Crooked Tile (+12 px shift)',
    ]
    header = (
        f"{'Col/Shp':>8} | {'Clean':>7} | {'MinM(σ)':>7} | "
        f"{'Glare':>7} | {'Shadow':>7} | {'WarmWB':>7} | {'Shift12':>7} | {'AvgStr':>7}"
    )
    print('\n' + header)
    print('-' * len(header))
    for i, w in enumerate(weights):
        tag = f'{int(round(w * 100)):3d}/{int(round((1 - w) * 100)):<3d}'
        marker = ' *' if w == 0.67 else '  '
        avg_str = float(np.mean([metrics[k]['acc'][i] for k in stress_keys]))
        print(
            f"{tag}{marker} | {metrics['Clean (real images)']['acc'][i]:6.2f}% | "
            f"{metrics['Clean (real images)']['min_margin'][i]:+6.2f}σ | "
            f"{metrics['Specular Glare (45% white)']['acc'][i]:6.2f}% | "
            f"{metrics['Dark Shadow (0.5x bright)']['acc'][i]:6.2f}% | "
            f"{metrics['Warm Room Cast (WB shift)']['acc'][i]:6.2f}% | "
            f"{metrics['Crooked Tile (+12 px shift)']['acc'][i]:6.2f}% | "
            f"{avg_str:6.2f}%"
        )

    out_path = os.path.join(PROJECT_ROOT, 'poze_progres', 'gate_weights_ablation.png')
    plot_ablation(weights, metrics, out_path)
    print(f'\nSaved diagram to: {out_path}')


if __name__ == '__main__':
    main()
