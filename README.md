# Ingenious Automatic Score Calculator (CAVA — Tema 1)

Classical computer vision system that extracts board moves (`1..85`, colors `R G O B Y P`), computes per-move and cumulative Ingenious scores, and matches each move to its score-board image in `table-scor/`.

Code is separated cleanly into two folders:
- **`src/`** — pure solution code (only `opencv-python` and `numpy` required to run).
- **`dev_tools/`** — optional development helpers (step-by-step overlays, margin plots, live HSV trackbar, Jupyter debug notebook).

## Libraries & Setup

Tested with **Python 3.10.5** (`requirements.txt`):
- Core solution (`src/`): `opencv-python==5.1.0.95` *(compatible with OpenCV 4.8+ / 5.x)*, `numpy==2.2.6`
- Optional dev tools (`dev_tools/`): `matplotlib==3.10.9`, `jupyter==1.1.1`, `ipykernel==7.3.0`

Create a clean virtual environment (standard CPython 3.10+, not MSYS2 Python) and install dependencies:
```bash
# Windows (PowerShell):
py -3.10 -m venv .venv
.\.venv\Scripts\activate

# macOS / Linux:
# python3 -m venv .venv
# source .venv/bin/activate

pip install -r requirements.txt
```

## How to Run the Solution (`src/`)

Place `src/` next to the official dataset folders (`antrenare/`, `evaluare/`, `testare/`, `imagini_auxiliare/`), **or** pass `--data-root <path-to-dataset>`.

**On the official test set (`testare/`):**
```bash
python src/run_project.py --splits test --out-dir results/
```
*(Or with an external dataset directory:)*
```bash
python src/run_project.py --splits test --data-root /path/to/CAVA-2026-TEMA1 --out-dir results/
```

**On `train` and `fake_test` (automatically evaluates against ground truth):**
```bash
python src/run_project.py --splits train fake_test
```

Add `--rebuild-templates` to regenerate `src/templates/{R,G,O,B,Y,P}.png` from `antrenare/` (the prebuilt 45×45 grayscale templates are already included).

Outputs match `evaluare/cod_evaluare/evalueaza_solutie.py` exactly:
- `<game>_<move>.txt`: 2 lines `<pos> <color>` (ascending positions) + line 3 `<kC> ...` in `R G O B Y P` order (or `-` for 0-point moves).
- `<game>_mapare_table_scor.txt`: tab-separated `<game>_<move>.jpg<TAB><scoreboard>.jpg` for moves `01..20`.

## Optional Development & Visual Check Tools (`dev_tools/`)
```bash
python dev_tools/run_diagnostics.py --stage board       # Step 1.1 overlays & alignment stats
python dev_tools/run_diagnostics.py --stage grid        # Step 1.2 hex grid & inner mask check
python dev_tools/run_diagnostics.py --stage positions   # Steps 1.3-1.4 occupancy margin plots
python dev_tools/run_diagnostics.py --stage colors      # Step 1.5 template preview & color margins
python dev_tools/run_diagnostics.py --stage score       # Steps 2.1-2.3 GT-only scoring logic test
python dev_tools/run_diagnostics.py --stage scoreboard  # Step 2.4 worst-8 scoreboard overlays
python dev_tools/color_trackbar.py                      # Lab 7 interactive HSV trackbar
```
Interactive notebook: open `dev_tools/debug.ipynb` with the `.venv` kernel.

## Code Structure
- **`src/` (core solution):**
  - `parameters.py` — all paths, thresholds, and constants (`Parameters` class).
  - `board_extraction.py` — `B - R > 4` segmentation, 4-edge Huber `fitLine`, `warpPerspective` (`1260×1260`).
  - `hex_grid.py` — 6-printed-corner affine fit, 91-cell axial layout, 70% shrunk inner hex `label_mask`.
  - `occupancy.py` — non-white pixel fraction `(V < 140) | (S > 75)` and adjacent-pair selection.
  - `color_classifier.py` — double-gate `A + T` classifier (Lab 7 HSV `inRange` + Lab 6 `cv.matchTemplate` z-score fusion).
  - `scoring.py` — `11×11` axial board matrix, 6-direction ray scoring, per-player cumulative scores.
  - `scoreboard_reader.py` — `400×1000` scoreboard warp, auto-detected `6×19` grid, pure CIELAB chroma cube detection, dynamic pool indexing.
  - `evaluate.py`, `utils.py`, `run_project.py` — I/O, local evaluator, CLI entry point.
  - `templates/` — 6 averaged `45×45` grayscale symbol templates built strictly from `antrenare/`.
- **`dev_tools/` (visual debugging & exploration):**
  - `visuals.py` — all debug overlay renderers, contact sheets, and matplotlib margin plots.
  - `run_diagnostics.py` — per-stage visual check runner (saves to `dev_tools/debug_output/`).
  - `color_trackbar.py` — live HSV slider tool.
  - `debug.ipynb` — interactive Jupyter inspection notebook.

## Validation Results
- **`train` (5 games, 100 moves):** `100/100` positions, `100/100` colors, `100/100` move scores, `100/100` scoreboards → **`8.00 / 8.00` (100.0%)**.
- **`fake_test` (1 game, 20 moves, verified via `evalueaza_solutie.py`):** `20/20` positions, `20/20` colors, `20/20` move scores, `20/20` scoreboards → **`1.60 / 1.60` (100.0%)**.
