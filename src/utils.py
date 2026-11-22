import os
import re
import cv2 as cv


def show_image(title, image, scale=0.3):
    """Display an image resized by scale and wait for a key press (Lab 6 helper)."""
    if scale != 1.0:
        image = cv.resize(image, (0, 0), fx=scale, fy=scale)
    cv.imshow(title, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def list_game_images(board_dir):
    """Return {game_id: [(move_idx, image_path), ...]} sorted by game and move."""
    pattern = re.compile(r'^(\d+)_(\d+)\.jpg$')
    games = {}
    for fname in sorted(os.listdir(board_dir)):
        match = pattern.match(fname)
        if not match:
            continue
        game_id = int(match.group(1))
        move_idx = int(match.group(2))
        games.setdefault(game_id, []).append((move_idx, os.path.join(board_dir, fname)))

    for game_id in games:
        games[game_id].sort(key=lambda item: item[0])
    return dict(sorted(games.items()))


def load_move_ground_truth(txt_path):
    """Parse a move annotation file -> ([(pos1, col1), (pos2, col2)], score_tokens)."""
    with open(txt_path, 'rt', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    segments = []
    for i in range(2):
        pos_str, color = lines[i].split()
        segments.append((int(pos_str), color))

    score_tokens = lines[2].split() if len(lines) > 2 else []
    return segments, score_tokens


def load_scoreboard_mapping(txt_path):
    """Parse g_mapare_table_scor.txt -> {move_jpg: scoreboard_jpg}."""
    mapping = {}
    with open(txt_path, 'rt', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def write_move_prediction(txt_path, segments, score_tokens):
    """Write a move prediction file in the exact format required by evalueaza_solutie.py."""
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    # Positions are always ordered ascending
    ordered = sorted(segments, key=lambda item: item[0])
    score_line = ' '.join(score_tokens)
    content = '%d %s\n%d %s\n%s' % (
        ordered[0][0], ordered[0][1],
        ordered[1][0], ordered[1][1],
        score_line,
    )
    with open(txt_path, 'wt', encoding='utf-8') as f:
        f.write(content)


def write_scoreboard_mapping(txt_path, pairs):
    """Write g_mapare_table_scor.txt with tab-separated <move_jpg> <score_jpg> lines."""
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, 'wt', encoding='utf-8') as f:
        for move_jpg, score_jpg in pairs:
            f.write('%s\t%s\n' % (move_jpg, score_jpg))
