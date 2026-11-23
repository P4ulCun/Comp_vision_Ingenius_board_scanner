# PLAN — Ingenious score calculator

Status: `[ ]` todo · `[~]` in progress · `[x]` done (accuracy on train 100 / fake 20)

```mermaid
flowchart LR
  A[image] --> B[find + warp board] --> C[91 hex cell centers] --> D[occupied / empty] --> E[new adjacent pair] --> F[color of 2 cells]
  F --> G[board state] --> H[move score] --> I[cumulative per player] --> J[match score-board image]
```

## Part 1 — Detection (priority: must reach 100%)
- [x] **1.0 Setup**: venv, `src/` skeleton (`parameters.py`, `utils.py`, `evaluate.py`, `run_project.py`, `debug.ipynb`).
- [x] **1.1 Board extraction** (inspired by Lab 6 `extrage_careu`):
  - Glare on top-right of black board makes grayscale thresholding fail against darker wood at bottom; instead use cool-vs-warm contrast (`B - R > 4`), where wood is warm (`B - R <= -4`) and board is cool everywhere (`B - R >= +12`).
  - Morph close + open (`15×15`) to fill edge slots and drop noise → largest external contour.
  - Rough corners via Lab 6 extrema (`x+y`, `y-x`) → select middle 76% of each straight side → `cv.fitLine` (`DIST_HUBER`) on all 4 sides → intersect lines for sub-pixel `[TL, TR, BR, BL]` corners.
  - `cv.warpPerspective` to `1000×1000` (board is 1:1 square). Measure border-emblem correlation vs warped empty reference to flag any bad warp.
  - Verified by eye (`train` mean corr 0.9805 / min 0.9491, `fake_test` mean 0.9822 / min 0.9645, 0 warnings).
- [x] **1.2 Hex grid** (`src/hex_grid.py`):
  - Bumped warped board size to `1260×1260` (~67 px center-to-center hex spacing).
  - Detect the 6 printed corner hexes (`R, G, P, B, Y, O`) automatically on the warped empty board and fit a least-squares affine transform from axial `(q, r)` to `(x, y)`.
  - Build all 91 hex centers, outer boundaries, shrunk inner hex masks (70% radius → ~10 px safety buffer), `1260×1260` `label_mask`, and neighbor adjacency.
  - Verified by eye (`dx=67.00 px`, 6-corner fit max err `0.37 px`, `100/100` + `20/20` GT adjacency valid).
- [x] **1.3 Occupancy** (`src/occupancy.py`): per cell, non-white pixel ratio `(V < 140) | (S > 75)` inside the 70% inner hex mask (threshold `0.25`). Gap `0.507` across 10,200 cells (`emp_max=0.049`, `occ_min=0.555`).
- [x] **1.4 New piece** (`src/occupancy.py`): among free adjacent pairs, maximize `min(s_a, s_b) + 0.5*(s_a + s_b)`. Result: `100/100` train (`min margin 0.550`), `20/20` fake_test (`min margin 0.610`), `120/120` exact occupancy sets.
- [x] **1.5 Color** (`src/color_classifier.py`): double-gate **`A + T`** — Gate 1 = Lab 7 HSV `cv.inRange` pixel ratio (with live-tuned `B: LS=67, LV=130`, Red Hue wrap), Gate 2 = Lab 6 `cv.matchTemplate` using 6 averaged re-centered `45×45` grayscale templates saved in `src/templates/`. Z-score fusion (`0.65 A + 0.35 T`) + group-agreement alarm.
- [x] **1.6 Validate**: `train` **100/100** moves (`2100/2100` occ cells, `min fused_margin 1.49`, `200/200` gate agree), held-out `fake_test` **20/20** moves (`420/420` occ cells, `min fused_margin 1.59`, `40/40` gate agree). Verified by eye.

## Part 2 — Scoring
- [x] **2.1 Board state** (`src/scoring.py`): `11×11` axial-coordinate matrix `board[r+5, q+5]` seeded with the 6 printed corners.
- [x] **2.2 Move score** (`src/scoring.py`): 6-direction ray walk on pre-move matrix before committing both segments; output `kC` tokens in `R G O B Y P` order (or `-` for 0-point moves). Validated: `100/100` train, `20/20` fake_test.
- [x] **2.3 Cumulative score** (`src/scoring.py`): per player (odd moves P1, even P2), capped at `18` (matches `Tema1.pdf` pp. 6–8).
- [x] **2.4 Score-board reader** (`src/scoreboard_reader.py`): warp each `table-scor/` image to `400×1000` (reusing Step 1.1 `B - R` + 4-edge `fitLine`), auto-detect the `6×19` white grid on `tabla_scor_1.jpg`, detect each column's cube row via pure CIELAB chroma residual `(a*, b*)` vs empty ref (`sb_l_weight = 0.0`, immune to glare & cast shadows), scan the pool once per run (no hardcoded map). `200/200` unique vectors, `0` collisions.
- [x] **2.5 Output + official eval**: `train` **8.00 / 8.00 (100%)** (`100/100` pos, col, score, scoreboard); `fake_test` **1.60 / 1.60 (100%)** (`20/20` pos, col, score, scoreboard). Official `evalueaza_solutie.py` runs cleanly with 0 errors.

## Part 3 — Delivery
- [x] **3.1 Packaging & dry run**: `README.md` (libs + run commands), `--data-root` CLI support, fresh-venv dry run on isolated submission files → `1.60 / 1.60` with official `evalueaza_solutie.py`.
- [x] **3.2 PDF documentation**: 4-page Romanian technical report (`Documentatie_Tema1.pdf`, editable via `docs/documentatie.html` + `docs/build_pdf.py`) with all `poze_progres/` figures, code snippets, HSV table, results, `[GRUPA_NUME_PRENUME]` placeholder, and mandatory AI-tool disclosure. Ready to swap placeholder and zip for 1 Dec submission.

## Open questions / risks
- Pose variation: is the board really fixed enough, or do we need per-image warping? (check in 1.1)
- Pale blue star vs white cell / lighting changes → watch B in 1.3 and 1.5.
- Score-board pool: confirm one image per distinct score vector (check in 2.4).
- `Tema1.pdf` says colors 0.02 / score 0.01, the eval script says 0.01 / 0.02 — same total, doesn't change the plan.
