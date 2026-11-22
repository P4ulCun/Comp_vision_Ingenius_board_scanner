import os


class Parameters:
    """Stores all paths, thresholds, and settings for the Ingenious board scanner."""

    def __init__(self, split='train'):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.split = split

        # Dataset directories (relative to repo root)
        self.train_board_dir = os.path.join(self.project_root, 'antrenare', 'table-joc')
        self.train_score_dir = os.path.join(self.project_root, 'antrenare', 'table-scor')
        self.train_gt_dir = self.train_board_dir

        self.fake_test_board_dir = os.path.join(self.project_root, 'evaluare', 'fake_test', 'table-joc')
        self.fake_test_score_dir = os.path.join(self.project_root, 'evaluare', 'fake_test', 'table-scor')
        self.fake_test_gt_dir = os.path.join(
            self.project_root, 'evaluare', 'fisiere_solutie', 'fake-test-ground-truth'
        )

        self.test_board_dir = os.path.join(self.project_root, 'testare', 'table-joc')
        self.test_score_dir = os.path.join(self.project_root, 'testare', 'table-scor')

        self.aux_dir = os.path.join(self.project_root, 'imagini_auxiliare')
        self.empty_board_path = os.path.join(self.aux_dir, 'tabla_joc_1.jpg')

        # Output and debug directories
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

        # Game constants
        self.color_order = ['R', 'G', 'O', 'B', 'Y', 'P']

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
