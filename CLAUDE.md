# CLAUDE.md — Ingenious score calculator (CAVA Tema 1)

Read `PLAN.md` for the current roadmap and step status.

## Task
For every move image `g_ii.jpg` (5 games × 20 moves) output `g_ii.txt`:
```
<pos1> <color1>      # the 2 new cells, positions ascending (1..85)
<pos2> <color2>
<kC> [<kC>]          # points this move, colors in order R G O B Y P, e.g. "1G 2Y"
```
plus `g_mapare_table_scor.txt` (`g_ii.jpg<TAB>NNNN.jpg`): the score-board image (out of 200 in `table-scor/`) showing the **cumulative** score of the player who moved (odd move → P1, even → P2).

Grading is all-or-nothing per item per image (see `evaluare/cod_evaluare/evalueaza_solutie.py`): positions 0.03, colors 0.01, move score 0.02, score-board match 0.02.
**Detection must be ~100% correct**: one wrong cell/color corrupts the board state and every later score in that game.

Deadlines: code + PDF doc **1 Dec 2026 23:59**; test results **2 Dec 2026**. No tuning after the code deadline.
The solution must be explainable at the oral exam → keep it simple, classical CV.

## Domain facts
- Images: 1844×3720 (W×H), same phone in a fixed position above the table; small light/pose changes.
- Board = hexagon of side 6 (91 cells, rows of 6,7,8,9,10,11,10,9,8,7,6). The 6 corner cells are printed symbols; the other 85 are playable, numbered row by row, left→right, top→bottom (`Tema1.pdf` Fig. 3). Outer blue ring is not playable.
- Printed corners: top-left R, top-right G, mid-left P, mid-right B, bottom-left Y, bottom-right O.
- Colors / symbols: R red burst, G green ball, O orange hexagon, B pale-blue 6-point star, Y yellow sun, P purple ring. Placed segment = black hex with colored symbol; empty cell = white.
- A move adds exactly 2 adjacent cells. Board before move 1 = empty (`imagini_auxiliare/tabla_joc_1.jpg`).
- Scoring per segment: for each of the 6 directions count consecutive same-color cells (printed symbols count), using only cells occupied **before** this move; the two segments don't score off each other.
- Score boards: 6 columns (R G O B Y P), rows 0..18, one cube per column. The 200-image pool is shared by train / fake_test (likely test too) and seems to hold one image per distinct score vector (e.g. 5_01 and 5_02 both map to 0014.jpg).

## Repo layout
- `antrenare/` train (images + GT), `evaluare/fake_test/` held-out game with GT in `evaluare/fisiere_solutie/fake-test-ground-truth/`, `testare/` empty until 2 Dec. **Never modify data folders.**
- `laboratoare/` course labs: style reference. Lab 6 (Sudoku) = main inspiration: warp board → fixed grid → per-cell classification.
- `src/` pure solution code (only `opencv-python` + `numpy`, no debug drawing/plots): `parameters.py`, `run_project.py`, core modules, `templates/`.
- `dev_tools/` visual debugging helpers: `visuals.py`, `run_diagnostics.py`, `color_trackbar.py`, `debug.ipynb` (saves overlays to `dev_tools/debug_output/`). All files, folders, and function names in English.

## Environment
- `.venv` (Python 3.10): `.\.venv\Scripts\python.exe`. Libs: opencv-python, numpy, matplotlib, jupyter (see `requirements.txt`). Ask before adding any library.
- Do not use the system `python` on PATH (msys, headless OpenCV).

## Coding style (follow `laboratoare/` solutions)
- `import cv2 as cv`, `import numpy as np`, `os`/`glob`. Plain functions, no class hierarchies. English snake_case names, short English comments.
- All paths / thresholds / constants live in a `Parameters` class in `parameters.py`; `run_project.py` is the entry point (like `Laborator 2+3/Tema 1 Solutie`).
- Lab-style helpers: `show_image(title, image)` (resize + `cv.imshow`), debug calls left commented out.
- Relative paths only. No deep learning unless agreed with the user.

## Workflow rules
- Work in small steps; the user validates visually. After each change:
  1. run on all 100 train images (+ the 20 fake_test images as a hold-out),
  2. report accuracy per sub-task and the exact failing images,
  3. save overlay images to `src/debug_output/` (gitignored) for the user to inspect.
- Log decision margins (e.g. occupancy / color distances) so we see how close we are to failing, not just pass/fail.
- Keep `PLAN.md` step status updated and log parameter justifications + measured margins in `NOTES.md`. Keep docs short.
