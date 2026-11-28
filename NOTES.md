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

## Step 1.5 — Double-gate color & symbol classification (`src/color_classifier.py`)
- **Why `A + T` (Lab 7 HSV `inRange` + Lab 6 `cv.matchTemplate`):**
  - 5-fold Leave-One-Game-Out A/B test on all `2,100` `train` cells showed `A + T` reaches `100.0%` on clean, `dark -35`, and `shift +10 px`, `99.9%` on `bright +30` glare (vs `93.3%` for `A` alone), and stays simpler and closer to Labs 6 & 7 than adding a Lab centroid classifier (`B`).
  - Shape confusion matrix explains why the two gates complement each other: grayscale template matching (`T`) is **100.0% perfect on `R` (367/367), `B` (279/279), and `P` (337/337)** regardless of lighting/color cast, and only confuses inside the three solid round/hex shapes `{G, O, Y}` — which HSV separates cleanly by hue (`O ≈ 15`, `Y ≈ 31`, `G ≈ 53`).
- **Gate 1 — HSV ranges (`hsv_color_ranges`, `color_mask_radius = 28`):**
  - Measured saturated pixel quantiles (`S > 70, V > 100`, p10..p90) on `train`: `R: [-7..-3]` (`173..177`, wraps around `0/179`), `O: [8..22]`, `Y: [26..33]`, `G: [47..57]`, `B: [100..104]`, `P: [147..155]`.
  - **Blue refinement from live trackbar (`src/color_trackbar.py`):** raising `B` from `(85, 55, 100)` to **`(85, 67, 130)`** removes both pale-blue hex background bleed (`LS=67`) and cool-tinted black-tile glare (`LV=130`), cutting max false-blue pixel fraction on non-Blue tiles by nearly **10×** (`0.0681` → `0.0073`, p95 `0.0004`) while true Blue stays `0.155–0.20+`.
- **Gate 2 — Template building (`patch_half_size = 40`, `template_half_size = 22`, `symbol_bright_pct = 78`, `symbol_min_v = 110`):**
  - Built strictly from `antrenare/` (`2,100` occupied cells: `279–430` per class; `fake_test` never touched).
  - For each cell, extract an `81×81` patch (absorbs ±12 px off-center human placement), locate the symbol centroid from the top 22% brightest `V` pixels (`V >= 110`) inside radius `28`, crop a re-centered `45×45` grayscale square, and pixel-wise average all crops per class → 6 noise-free templates saved in `src/templates/{R,G,O,B,Y,P}.png`.
  - At inference, `cv.matchTemplate(..., cv.TM_CCOEFF_NORMED)` slides each `45×45` template over the `81×81` patch, automatically re-centering on off-center pieces.
- **Z-score fusion (`color_gate_weight = 0.67`, `shape_gate_weight = 0.33`):**
  - Raw HSV ratios (`0..1`) and template correlations (`-1..1`) are on different scales; z-scoring each 6-element vector per cell puts both on the same scale ("std devs above the other 5 classes"). Weighting `0.67` Color + `0.33` Shape (~2:1 ratio) gives Color primary say inside `{G, O, Y}` while keeping Shape strong enough to protect `R, B, P` against glare/shadow. Group-level agreement (`{R}`, `{B}`, `{P}`, `{G,O,Y}`) acts as an error alarm.
  - **Measured Part 1 end-to-end results:** `train` = **100/100** moves (`200/200` new segments, `2100/2100` all occupied cells, `hsv_margin_min=0.162`, `fused_margin_min=1.49`, `200/200` gate group agreement); held-out `fake_test` = **20/20** moves (`40/40` new segments, `420/420` all occupied cells, `hsv_margin_min=0.180`, `fused_margin_min=1.59`, `40/40` gate group agreement).

## Steps 2.1–2.3 — Axial board matrix & move scoring (`src/scoring.py`)
- **`11×11` axial matrix (`board[r + 5, q + 5]`):** Axial coords `(q, r) ∈ [-5..+5]` shift by `+5` into an `11×11` array seeded with the 6 printed corners (`R, G, P, B, Y, O`). Unused out-of-hex corners stay `''`, so all 6 straight directions use the same constant `(dq, dr)` steps at every cell with zero row-parity branches.
- **No self-scoring rule:** Score both new segments against `board` *before* writing either segment into `board`, guaranteeing the two halves of a tile never score off each other.
- **Zero-point move format (`'-'`):** Caught on `fake_test/1_06.txt` — a 0-point move writes `-` on line 3 (non-zero moves emit `kC` tokens in `R G O B Y P` order).
- **Cumulative scores (`max_score_track = 18`):** Odd moves → Player 1, even moves → Player 2, capped at `18` (physical scoreboard max; max observed in `train`/`fake_test` is `15`/`12`). Validated: **100/100** `train`, **20/20** `fake_test` (both pure GT logic and full end-to-end CV + scoring).

## Step 2.4 — Score-board reader & matcher (`src/scoreboard_reader.py`)
- **No hardcoded map:** At runtime, `index_scoreboard_pool()` scans `<split>/table-scor/` **once per run** (fresh for `train`, `fake_test`, or `test`) and builds `{score_vector: [filenames]}` dynamically, so shuffled/new test scoreboards work identically.
- **Warping (`sb_width = 400`, `sb_height = 1000`):** Reuses Step 1.1's `segment_board_mask` (`B - R > 4`) + 4-edge `fitLine` directly. Across all `202` scoreboards (`200` pool + `2` aux), aspect ratio is `[0.3986, 0.4002]` (`0` outliers) even though board positions vary by ~`80–130 px`.
- **Auto-detected `6 × 19` grid (`sb_line_gray_thresh = 165`, `sb_line_min_ratio = 0.67`, `sb_cell_margin = 0.20`):** 1D white-pixel projections on warped `tabla_scor_1.jpg` find the exact `7` vertical and `20` horizontal grid lines (`15 < y < 950`). Shrinking each cell `20%` inward clears grid lines and 3D cube overhang.
- **Pure CIELAB chroma residual (`sb_l_weight = 0.0`):** Including luminance `L*` (`0.5`) initially dropped accuracy to `92/100` because vertical ceiling glare at row `18` (`L ≈ 123`) and dark cast shadows directly below the dark purple cube (`row k-1`, `L ≈ 65`) had larger `|ΔL|` than the purple cube itself. Subtracting the empty-scoreboard reference Lab mean per cell (`tabla_scor_1.jpg`, which cancels printed red lines at rows `0` & `18`), centering each column by its median residual (`18/19` empty cells → cancels per-image white-balance shifts), and taking pure chroma distance $\sqrt{\Delta a^2 + \Delta b^2}$ ignores shadows & glare completely.
- **Measured results:** All `200` pool images map to **`200` unique vectors (`0` collisions)**; tightest column margin across `1,200` cube readings is `5.0` (`1.53×`, `0154.jpg`).
  - `train`: **100 / 100** scoreboards → **`8.00 / 8.00`** total!
  - `fake_test`: **20 / 20** scoreboards → **`1.60 / 1.60`** total (after fixing the `1_01` sample GT typo `0116.jpg` → `0079.jpg`). Overall: **120 / 120 (100.0%)**.
