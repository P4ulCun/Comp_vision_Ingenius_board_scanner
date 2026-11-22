import numpy as np
from hex_grid import HEX_DIRECTIONS, PRINTED_CORNERS


def create_initial_board_matrix(radius=5):
    """Create the (2*radius+1)x(2*radius+1) axial board matrix seeded with the 6 printed corners.

    Axial coordinate (q, r) maps directly to matrix entry [r + radius, q + radius].
    Empty cells and the 30 out-of-hexagon corners remain '' so ray marching stops cleanly.
    """
    side = 2 * radius + 1
    board = np.full((side, side), '', dtype='<U1')
    for color, (q, r) in PRINTED_CORNERS.items():
        board[r + radius, q + radius] = color
    return board


def score_segment(board, cell_id, color, grid, radius=5):
    """Count consecutive same-color cells along all 6 straight hex directions from cell_id."""
    side = board.shape[0]
    q0, r0 = grid['id_to_coord'][cell_id]
    points = 0
    for dq, dr in HEX_DIRECTIONS:
        q = q0 + dq
        r = r0 + dr
        while 0 <= (r + radius) < side and 0 <= (q + radius) < side:
            if board[r + radius, q + radius] != color:
                break
            points += 1
            q += dq
            r += dr
    return points


def format_score_tokens(points_by_color, color_order):
    """Format non-zero move points as ['kC', ...] in R G O B Y P order, or ['-'] for 0 points."""
    tokens = ['%d%s' % (points_by_color[c], c) for c in color_order if points_by_color.get(c, 0) > 0]
    return tokens if tokens else ['-']


def apply_move_and_score(board, segments, grid, color_order, radius=5):
    """Score both segments against the pre-move board, then place both segments onto the board.

    Scoring both segments before mutating the board guarantees the two halves of the newly placed
    tile never contribute points to each other (Ingenious rule).
    """
    points_by_color = {c: 0 for c in color_order}

    # 1. Score both segments against the board state BEFORE this move
    for cell_id, color in segments:
        points_by_color[color] += score_segment(board, cell_id, color, grid, radius=radius)

    # 2. Commit both segments to the board matrix
    for cell_id, color in segments:
        q, r = grid['id_to_coord'][cell_id]
        board[r + radius, q + radius] = color

    score_tokens = format_score_tokens(points_by_color, color_order)
    return points_by_color, score_tokens


def create_player_scores(color_order):
    """Initialize cumulative score dictionaries for Player 1 (odd moves) and Player 2 (even moves)."""
    return {
        1: {c: 0 for c in color_order},
        2: {c: 0 for c in color_order},
    }


def update_cumulative_score(player_scores, move_idx, points_by_color, color_order, max_track=18):
    """Update active player's cumulative scores (capped at max_track=18) and return score vector."""
    player_id = 1 if (move_idx % 2 == 1) else 2
    active = player_scores[player_id]
    for c in color_order:
        active[c] = min(max_track, active[c] + points_by_color.get(c, 0))
    score_vector = tuple(active[c] for c in color_order)
    return player_id, score_vector
