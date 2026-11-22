# NOTES — Why every parameter & formula has its value

Short empirical justification for each constant in `src/parameters.py` (for the PDF doc and oral exam). Updated after every step.

## Step 1.1 — Board extraction (`src/board_extraction.py`)
- **`br_diff_threshold = 4`** (`B - R > 4`): Grayscale thresholding fails because ceiling glare lifts the top-right black board (`V ≈ 126`) above the dark wood at the bottom (`V ≈ 108`). Color temperature separates them cleanly everywhere: 99% of wood pixels have `B - R <= -4` (warm), while 95% of board-border pixels have `B - R >= +12` (cool), even under glare. `4` sits in the middle of the `[-4, +12]` valley.
- **`morph_kernel_size = 15`**: `15×15` close + open fills the ~10 px brown cardboard slots along the board edges and drops isolated speckles without rounding the board silhouette.
- **`edge_trim_ratio = 0.12`, `edge_perp_ratio = 0.03`**: Ignores 12% near each slightly rounded cardboard corner and keeps contour points within 3% of side length for `cv.fitLine(DIST_HUBER)`. Intersecting the 4 fitted lines (instead of raw Lab 6 extreme pixels) improved border-emblem correlation vs empty ref from `0.906` to `0.981` (worst `0.949` across all 120 images).
- **`board_size = 1260`**: Physical board in the `1844×3720` photos is ~`1551×1549 px` (1:1 square; measured aspect `[0.9986, 1.0002]`). Warping to `1260×1260` gives `dx = 67.00 px` center-to-center cell spacing (~`3,570 px²`/cell) while still downsampling slightly from native camera resolution (`~82.4 px`/cell — no upscaling blur).
- **`min_board_area_ratio = 0.15`, `min_border_corr = 0.90`**: Health checks. Actual board covers ~35% of the frame; actual border correlation across all 120 images is `[0.949, 0.995]`.

## Step 1.2 — Hex grid (`src/hex_grid.py`)
- **`hex_board_radius = 5`**: 2-player board = regular hexagon of side 6 → `91` cells (`85` playable `1..85` + `6` printed corner symbols `R, G, P, B, Y, O`).
- **`printed_gray_thresh = 90`, `printed_area_min/max_ratio = (0.0014, 0.0038)`, `printed_roi_margin = 0.15`**: On the warped empty board (`tabla_joc_1.jpg`), each of the 6 printed dark corner hexes has gray `< 90`, lies inside `[15%, 85%]` of the board, and covers `~0.225%` of `board_size²`. Least-squares affine fit on these 6 anchors gives `dx = 67.00 px`, `dy = 57.95 px` (`dy/dx = 0.8649` vs ideal $\sqrt{3}/2 = 0.8660$), max error `0.37 px`.
- **`inner_mask_ratio = 0.70`**: Shrinks each hex (circumradius `38.68 px`, inradius `33.5 px`) to `70%` (`inner_R = 27.08 px`, `1,980 px`/cell). Leaves a **`10.0 px` safety buffer** on every edge (same idea as Lab 6's `±20 px` crop inside `90×90` Sudoku cells) to absorb `1–2 px` warp jitter and slightly crooked physical piece placement.

## Steps 1.3 & 1.4 — Occupancy & new adjacent pair (`src/occupancy.py`)
- **Non-white pixel fraction `(V < 140) | (S > 75)`**: Fraction of the `1,980` inner-mask pixels that are either dark (`V < 140`, catches the black hex body even under top-right glare where black lifts to `~110–130`) or saturated (`S > 75`, catches bright yellow/green symbols). Empty white cells are bright (`V ≈ 190–250`) and unsaturated (`S ≈ 10–45`).
  - Measured across all `10,200` cells (`120` images): empty = `[0.000, 0.049]`, occupied = `[0.555, 0.890]` → **gap = `0.507`** (vs `0.362` for grayscale-only `occ_gray_thresh = 135`).
- **`occ_score_thresh = 0.25`**: Sits in the middle of the `[0.049, 0.555]` empty canyon (`+0.20` above max empty, `-0.30` below min occupied). Used only for the binary `exact_occ_set` sanity check (`120/120` exact).
- **Pair objective $\min(s_a, s_b) + 0.5\,(s_a + s_b)$**: Evaluated over all free adjacent playable pairs `(a, b)`. `min` acts as an AND gate (stops one very dark cell + one shadowed empty neighbor from outscoring two moderately-lit true cells); `0.5*(s_a + s_b)` breaks ties smoothly by average strength.
  - Measured across `120` moves: `100/100` train, `20/20` fake_test; min `cell_margin = 0.550`, min `pair_margin = 0.865`.
