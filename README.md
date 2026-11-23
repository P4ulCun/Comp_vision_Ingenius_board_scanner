# Ingenious Automatic Score Calculator (CAVA — Tema 1)

Classical computer vision system that extracts board moves (`1..85`, colors `R G O B Y P`), computes per-move and cumulative Ingenious scores, and matches each move to its score-board image in `table-scor/`.

## Libraries & Setup

Tested with **Python 3.10.5** using only classical CV libraries (pinned in `requirements.txt`):
- `opencv-python==5.1.0.95` *(compatible with OpenCV 4.8+ / 5.x)*
- `numpy==2.2.6`
- `matplotlib==3.10.9` *(debug plots only)*
- `jupyter==1.1.1`, `ipykernel==7.3.0` *(optional, for `src/debug.ipynb`)*

Create a clean virtual environment and install dependencies:
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## How to Run

Place the `src/` folder next to the official dataset folders (`antrenare/`, `evaluare/`, `testare/`, `imagini_auxiliare/`), **or** pass `--data-root <path-to-dataset>`.

### 1. Run full end-to-end pipeline (all tasks: positions, colors, move scores, score-board mapping)

**On the official test set (`testare/`):**
```bash
python src/run_project.py --stage all --splits test --out-dir results/ --no-debug
```
*(Or if the dataset is stored elsewhere:)*
```bash
python src/run_project.py --stage all --splits test --data-root /path/to/CAVA-2026-TEMA1 --out-dir results/ --no-debug
```

**On `fake_test` and `train` (runs evaluation automatically against ground truth):**
```bash
python src/run_project.py --stage all --splits train fake_test
```

Predictions are written in the exact format expected by `evaluare/cod_evaluare/evalueaza_solutie.py`:
- `<game>_<move>.txt`: 2 lines `<pos> <color>` (ascending positions) + line 3 `<kC> ...` in `R G O B Y P` order (or `-` for 0-point moves).
- `<game>_mapare_table_scor.txt`: tab-separated `<game>_<move>.jpg<TAB><scoreboard>.jpg` for moves `01..20`.

### 2. Run individual stages (for debugging / inspection)
```bash
python src/run_project.py --stage board      # Step 1.1: board extraction & warp alignment
python src/run_project.py --stage grid       # Step 1.2: 91-cell hex grid & inner masks
python src/run_project.py --stage positions  # Steps 1.3-1.4: occupancy & new adjacent pair
python src/run_project.py --stage colors     # Step 1.5: double-gate (HSV + template) colors
python src/run_project.py --stage score      # Steps 2.1-2.3: axial matrix & move scoring
```
Add `--rebuild-templates` to regenerate `src/templates/{R,G,O,B,Y,P}.png` from `antrenare/` (the prebuilt 45×45 grayscale templates are already included in `src/templates/`).

### 3. Interactive tools (optional)
- **Live HSV trackbar** (Lab 7 style): `python src/color_trackbar.py --image imagini_auxiliare/piese_1.jpg`
- **Visual notebook:** open `src/debug.ipynb` with the `.venv` kernel.

## Code Structure
- `src/parameters.py` — all paths, thresholds, and constants (`Parameters` class).
- `src/board_extraction.py` — cool-vs-warm (`B - R > 4`) segmentation, 4-edge Huber `fitLine`, `warpPerspective` (`1260×1260`).
- `src/hex_grid.py` — 6-printed-corner affine fit, 91-cell axial layout, 70% shrunk inner hex `label_mask`.
- `src/occupancy.py` — non-white pixel fraction `(V < 140) | (S > 75)` and adjacent-pair selection.
- `src/color_classifier.py` — double-gate `A + T` classifier (Lab 7 HSV `inRange` + Lab 6 `cv.matchTemplate` z-score fusion).
- `src/scoring.py` — `11×11` axial board matrix, 6-direction ray scoring, per-player cumulative scores.
- `src/scoreboard_reader.py` — `400×1000` scoreboard warp, auto-detected `6×19` grid, pure CIELAB chroma cube detection, dynamic pool indexing.
- `src/evaluate.py`, `src/utils.py`, `src/run_project.py` — I/O, local evaluator, CLI entry point.
- `src/templates/` — 6 averaged `45×45` grayscale symbol templates built strictly from `antrenare/`.

## Validation Results
- **`train` (5 games, 100 moves):** `100/100` positions, `100/100` colors, `100/100` move scores, `100/100` scoreboards → **`8.00 / 8.00` (100.0%)**.
- **`fake_test` (1 game, 20 moves, verified via `evalueaza_solutie.py`):** `20/20` positions, `20/20` colors, `20/20` move scores, `20/20` scoreboards → **`1.60 / 1.60` (100.0%)**.
