import os


class Parameters:
    """Stores all paths, thresholds, and settings for the Ingenious board scanner."""

    def __init__(self, split='train', data_root=None):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_root = os.path.abspath(data_root) if data_root is not None else self.project_root
        self.split = split

        # Dataset directories (relative to data_root, which defaults to project_root)
        self.train_board_dir = os.path.join(self.data_root, 'antrenare', 'table-joc')
        self.train_score_dir = os.path.join(self.data_root, 'antrenare', 'table-scor')
        self.train_gt_dir = self.train_board_dir

        self.fake_test_board_dir = os.path.join(self.data_root, 'evaluare', 'fake_test', 'table-joc')
        self.fake_test_score_dir = os.path.join(self.data_root, 'evaluare', 'fake_test', 'table-scor')
        self.fake_test_gt_dir = os.path.join(
            self.data_root, 'evaluare', 'fisiere_solutie', 'fake-test-ground-truth'
        )

        self.test_board_dir = os.path.join(self.data_root, 'testare', 'table-joc')
        self.test_score_dir = os.path.join(self.data_root, 'testare', 'table-scor')

        self.aux_dir = os.path.join(self.data_root, 'imagini_auxiliare')
        self.empty_board_path = os.path.join(self.aux_dir, 'tabla_joc_1.jpg')
        self.empty_scoreboard_path = os.path.join(self.aux_dir, 'tabla_scor_1.jpg')

        # Output and debug directories
        self.templates_dir = os.path.join(self.project_root, 'src', 'templates')
        self.debug_dir = os.path.join(self.project_root, 'src', 'debug_output')
        self.predictions_dir = os.path.join(self.project_root, 'src', 'predictions')
        self.save_debug = True
        self.show_images = False

        # Step 1.1: Board extraction parameters
        self.board_size = 1260           # warped output size (~67 px center-to-center hex spacing)
        self.br_diff_threshold = 4       # B - R threshold separating cool board from warm wood
        self.morph_kernel_size = 15      # close/open kernel to fill edge slots and remove noise
        self.edge_trim_ratio = 0.12      # ignore 12% near each corner when fitting straight sides
        self.edge_perp_ratio = 0.03      # max perpendicular distance (fraction of side) for edge inliers
        self.min_board_area_ratio = 0.15 # sanity check: board must cover at least 15% of image
        self.min_border_corr = 0.90      # warning threshold for border-emblem alignment vs empty ref

        # Step 1.2: Hex grid parameters (calibrated automatically from 6 printed corners)
        self.hex_board_radius = 5        # hexagon of side 6 -> axial radius 5 (91 total cells)
        self.printed_gray_thresh = 90    # dark threshold to isolate printed corner hexes on empty board
        self.printed_area_min_ratio = 0.0014  # min printed-hex blob area as fraction of board_size^2
        self.printed_area_max_ratio = 0.0038  # max printed-hex blob area as fraction of board_size^2
        self.printed_roi_margin = 0.15        # ignore outer 15% border when finding the 6 printed hexes
        self.inner_mask_ratio = 0.70          # shrink cell mask to 70% radius (~10 px safety buffer)

        # Step 1.3 & 1.4: Occupancy and new-piece detection parameters
        self.occ_v_thresh = 140               # HSV Value below this counts as dark (black tile)
        self.occ_s_thresh = 75                # HSV Saturation above this counts as colored symbol
        self.occ_gray_thresh = 135            # grayscale dark threshold (auxiliary diagnostic)
        self.occ_score_thresh = 0.25          # cell occupied if non-white ratio > 0.25

        # Step 1.5: Double-gate color (Lab 7 HSV inRange) + shape (Lab 6 matchTemplate) parameters
        self.patch_half_size = 40             # 81x81 patch around cell center (absorbs +/-12 px drift)
        self.color_mask_radius = 28           # circular mask radius inside patch for HSV voting
        self.template_half_size = 22          # 45x45 re-centered grayscale symbol templates
        self.symbol_bright_pct = 78.0         # top 22% brightest V pixels locate symbol centroid
        self.symbol_min_v = 110.0             # min V for bright symbol pixels during re-centering
        self.color_gate_weight = 0.65         # weight for z-scored HSV inRange gate (A)
        self.shape_gate_weight = 0.35         # weight for z-scored grayscale template gate (T)
        # OpenCV HSV bounds (H in 0..179, S/V in 0..255); Red wraps around 0/179 (LH > UH)
        self.hsv_color_ranges = {
            'R': ((164, 60, 90),  (5,   255, 255)),
            'G': ((41,  55, 110), (75,  255, 255)),
            'O': ((6,   65, 110), (23,  255, 255)),
            'B': ((85,  67, 130), (120, 255, 255)),  # LS=67, LV=130 removes blue bg + tile glare
            'Y': ((24,  65, 130), (40,  255, 255)),
            'P': ((135, 50, 90),  (163, 255, 255)),
        }

        # Game constants
        self.color_order = ['R', 'G', 'O', 'B', 'Y', 'P']
        self.max_score_track = 18             # physical Ingenious scoreboard runs 0..18

        # Step 2.4: Score-board reader parameters
        self.sb_width = 400                   # warped scoreboard width (physical aspect W/H = 0.400)
        self.sb_height = 1000                 # warped scoreboard height
        self.sb_line_gray_thresh = 165        # white grid-line threshold on empty scoreboard
        self.sb_line_min_ratio = 0.70         # min white-pixel fraction along a grid line
        self.sb_cell_margin = 0.22            # shrink each grid cell 22% inward to avoid cube overhang
        self.sb_l_weight = 0.0                # use pure Lab (a*, b*) chroma so glare & cast shadows vanish

    def get_split_dirs(self, split=None):
        """Return (board_dir, score_dir, gt_dir) for the requested split."""
        name = split if split is not None else self.split
        if name == 'train':
            return self.train_board_dir, self.train_score_dir, self.train_gt_dir
        if name == 'fake_test':
            return self.fake_test_board_dir, self.fake_test_score_dir, self.fake_test_gt_dir
        if name == 'test':
            return self.test_board_dir, self.test_score_dir, None
        raise ValueError('Unknown split: %s' % name)
