<div align="center">

# Ingenious Board Scanner & Automatic Score Calculator

**Classical computer vision pipeline for tracking moves, computing scores, and matching scoreboards in the board game *Ingenious*.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific-013243?logo=numpy&logoColor=white)
![ML Free](https://img.shields.io/badge/Approach-Pure%20Classical%20CV-2ea44f)

<br><br>

<img src="assets/ingenious_hero.jpg" alt="Ingenious board game in play" width="680"/>

<sub><i>The Ingenious board game — hexagonal tiles across six distinct colors and symbols. Photo: <a href="https://commons.wikimedia.org/wiki/File:Mensa_Connections.JPG">Wikimedia Commons</a> (Public Domain).</i></sub>

</div>

---

## Overview & Goal

**Ingenious Board Scanner** automatically interprets top-down smartphone photos of a two-player *Ingenious* game as moves are played. Starting from raw images of the game board and an unordered pool of scoreboard photos, the system:

1. Locates the **newly placed two-segment tile** after each turn.
2. Classifies the **color and symbol** of both tile segments.
3. Computes the **turn score** and maintains each player's **cumulative score** according to the official rules.
4. Identifies the **matching scoreboard photograph** from the candidate pool for every move.

Built purely with **classical computer vision** (no neural networks or deep learning), the scanner is designed to remain robust against uneven ceiling glare, cast shadows, slight perspective/rotation changes, and off-center hand placement.

---

## How It Works (High-Level Pipeline)

### 1. Board Detection & Hexagonal Grid Calibration

![Board detection and hex grid alignment on a test game state](assets/board_detection.png)

- **Color-temperature segmentation:** Instead of relying on raw brightness (which breaks under glare), the scanner separates the cool-toned dark board from the warm wooden table background and cleans the resulting silhouette morphologically.
- **Robust corner estimation & rectification:** Straight lines are robustly fitted to the interior portion of each outer board edge, ignoring rounded corners. Intersecting adjacent edge lines yields clean corners used to warp the board into a canonical top-down square view.
- **Automatic hex-grid alignment:** Using an empty reference board, the scanner locates the printed corner symbols and fits a single affine mapping from hexagonal axial coordinates to image pixels, defining safe inner sampling regions for every playable cell.

---

### 2. New Piece Detection, Classification & Turn Scoring

![New piece detection, color classification, and directional scoring](assets/piece_detection_and_scoring.png)

- **Occupancy & pair selection:** For each move, the scanner measures how much non-white tile material appears inside every still-unoccupied cell, then selects the adjacent free pair where *both* cells strongly indicate a newly placed tile (filtering out shadows or single-cell artifacts).
- **Dual-gate color & shape classification:** Each new segment is classified by combining two complementary visual cues normalized onto a shared scale:
  - **Color gate** — measures how well pixels inside the symbol match each game color in HSV space.
  - **Shape gate** — compares the grayscale symbol against averaged reference templates, automatically re-centering on slightly crooked placements and backing up color under harsh lighting.
- **Rule-based scoring:** Using an axial grid representation of the board state, rays walk outward in all straight hexagonal directions from each new segment to count contiguous matching colors against the pre-move board, then update the active player's cumulative track.

---

### 3. Scoreboard Reading & Matching

![Scoreboard rectification and chroma-based cube detection](assets/scoreboard_detection.png)

- **Rectification & grid discovery:** Each candidate scoreboard photo is segmented and warped using the same edge-fitting pipeline. The grid of columns and score rows is automatically located once from an empty reference scoreboard.
- **Chroma-only cube detection:** Each cell is compared against the empty reference in perceptual Lab color space, normalized per column to cancel global lighting shifts, and scored strictly by **chroma distance** (ignoring luminance). This makes cube detection immune to vertical glare gradients and dark cast shadows beneath the physical cubes.
- **Dynamic pool matching:** All candidate scoreboards are indexed once into a lookup table of score vectors so every move's computed cumulative score maps directly to its corresponding scoreboard image.

---

## Dependencies & Setup

- **Core solution (`src/`):** Python 3.10+, `opencv-python`, `numpy`
- **Optional development tools (`dev_tools/`):** `matplotlib`, `jupyter`, `ipykernel`

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Project

Place `src/` alongside the dataset directories (`antrenare/`, `evaluare/`, `testare/`, `imagini_auxiliare/`), or point to an external dataset folder via `--data-root`.

**Run on the test set:**
```bash
python src/run_project.py --splits test --out-dir results/
```

**Run on an external dataset root:**
```bash
python src/run_project.py --splits test --data-root /path/to/dataset --out-dir results/
```

**Run and evaluate on training & validation splits:**
```bash
python src/run_project.py --splits train fake_test
```

Add `--rebuild-templates` to regenerate the grayscale symbol templates in `src/templates/` from the training split.

---

## Optional Development Tools (`dev_tools/`)

Visual inspection, calibration, and ablation utilities used during development:

```bash
# Per-stage visual diagnostics & overlays (saved to dev_tools/debug_output/)
python dev_tools/run_diagnostics.py --stage board
python dev_tools/run_diagnostics.py --stage grid
python dev_tools/run_diagnostics.py --stage positions
python dev_tools/run_diagnostics.py --stage colors
python dev_tools/run_diagnostics.py --stage score
python dev_tools/run_diagnostics.py --stage scoreboard

# Interactive HSV color-range calibration trackbar
python dev_tools/color_trackbar.py

# Gate-weight ablation study & hex-to-matrix mapping figure
python dev_tools/ablation_gate_weights.py
python dev_tools/plot_hex_matrix_mapping.py
```

An interactive exploration notebook is also available at `dev_tools/debug.ipynb`.
