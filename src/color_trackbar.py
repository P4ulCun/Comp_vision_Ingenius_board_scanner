"""Interactive HSV trackbar tool (Lab 7 style) for exploring symbol colors on a warped board.

Usage:
    .\.venv\Scripts\python.exe src\color_trackbar.py
    .\.venv\Scripts\python.exe src\color_trackbar.py --image antrenare/table-joc/3_20.jpg

Controls:
    1-6 : load starter HSV presets (1=R, 2=G, 3=O, 4=B, 5=Y, 6=P)
    r   : reset sliders to full range
    p   : print current HSV bounds to terminal
    q / ESC : quit
"""

import argparse
import os
import sys
import cv2 as cv
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from parameters import Parameters
from board_extraction import extract_board


# Starter HSV ranges (OpenCV H in 0..179, S/V in 0..255); note Red wraps around 0/179 (LH > UH)
STARTER_PRESETS = {
    ord('1'): ('R (red)',    (164, 60, 90),  (5,   255, 255)),
    ord('2'): ('G (green)',  (41,  55, 110), (75,  255, 255)),
    ord('3'): ('O (orange)', (6,   65, 110), (23,  255, 255)),
    ord('4'): ('B (blue)',   (85,  67, 130), (120, 255, 255)),
    ord('5'): ('Y (yellow)', (24,  65, 130), (40,  255, 255)),
    ord('6'): ('P (purple)', (135, 50, 90),  (163, 255, 255)),
}


def hsv_mask_with_wrap(frame_hsv, low, high):
    """Apply cv.inRange, automatically supporting Hue wrap-around when low[0] > high[0] (e.g. Red)."""
    lh, ls, lv = low
    uh, us, uv = high
    if lh <= uh:
        return cv.inRange(frame_hsv, np.array([lh, ls, lv]), np.array([uh, us, uv]))
    mask_hi = cv.inRange(frame_hsv, np.array([lh, ls, lv]), np.array([179, us, uv]))
    mask_lo = cv.inRange(frame_hsv, np.array([0, ls, lv]), np.array([uh, us, uv]))
    return cv.bitwise_or(mask_hi, mask_lo)


def run_color_trackbar(warped_board, display_size=540, title_tag=''):
    """Open an interactive OpenCV window with 6 HSV trackbars (Lab 7 style)."""
    frame = cv.resize(warped_board, (display_size, display_size))
    frame_hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    ctrl_win = 'HSV Trackbar (1-6 presets, p=print, r=reset, q=quit)'
    view_win = 'Original | Mask | Filtered %s' % title_tag
    cv.namedWindow(ctrl_win, cv.WINDOW_NORMAL)
    cv.resizeWindow(ctrl_win, 460, 280)

    def nothing(_):
        pass

    cv.createTrackbar('LH', ctrl_win, 0, 179, nothing)
    cv.createTrackbar('LS', ctrl_win, 0, 255, nothing)
    cv.createTrackbar('LV', ctrl_win, 0, 255, nothing)
    cv.createTrackbar('UH', ctrl_win, 179, 179, nothing)
    cv.createTrackbar('US', ctrl_win, 255, 255, nothing)
    cv.createTrackbar('UV', ctrl_win, 255, 255, nothing)

    def set_sliders(low, high):
        cv.setTrackbarPos('LH', ctrl_win, low[0])
        cv.setTrackbarPos('LS', ctrl_win, low[1])
        cv.setTrackbarPos('LV', ctrl_win, low[2])
        cv.setTrackbarPos('UH', ctrl_win, high[0])
        cv.setTrackbarPos('US', ctrl_win, high[1])
        cv.setTrackbarPos('UV', ctrl_win, high[2])

    print('Controls: 1=R, 2=G, 3=O, 4=B, 5=Y, 6=P | r=reset | p=print values | q/ESC=quit')
    print('Tip: Set LH > UH (e.g. LH=162, UH=10) to wrap around Hue 0/179 for Red.')

    while True:
        lh = cv.getTrackbarPos('LH', ctrl_win)
        ls = cv.getTrackbarPos('LS', ctrl_win)
        lv = cv.getTrackbarPos('LV', ctrl_win)
        uh = cv.getTrackbarPos('UH', ctrl_win)
        us = cv.getTrackbarPos('US', ctrl_win)
        uv = cv.getTrackbarPos('UV', ctrl_win)

        mask = hsv_mask_with_wrap(frame_hsv, (lh, ls, lv), (uh, us, uv))
        res = cv.bitwise_and(frame, frame, mask=mask)
        mask_bgr = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)

        combined = np.hstack([frame, mask_bgr, res])
        bar = np.full((34, combined.shape[1], 3), 25, dtype=np.uint8)
        wrap_txt = ' [WRAP]' if lh > uh else ''
        info = 'LOW=(%d, %d, %d)  HIGH=(%d, %d, %d)%s  |  matched=%.1f%%' % (
            lh, ls, lv, uh, us, uv, wrap_txt, 100.0 * float(np.mean(mask > 0))
        )
        cv.putText(bar, info, (12, 24), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv.LINE_AA)
        cv.imshow(view_win, np.vstack([bar, combined]))

        key = cv.waitKey(25) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('r'):
            set_sliders((0, 0, 0), (179, 255, 255))
            print('Reset sliders to full range.')
        elif key == ord('p'):
            print('low = (%d, %d, %d), high = (%d, %d, %d)%s' % (lh, ls, lv, uh, us, uv, wrap_txt))
        elif key in STARTER_PRESETS:
            name, lo, hi = STARTER_PRESETS[key]
            set_sliders(lo, hi)
            print('Loaded preset %s: low=%s high=%s' % (name, lo, hi))

        # Exit cleanly if the user clicked the window X button
        if cv.getWindowProperty(view_win, cv.WND_PROP_VISIBLE) < 1:
            break

    cv.destroyAllWindows()


def main():
    params = Parameters()
    default_img = os.path.join(params.aux_dir, 'piese_1.jpg')

    parser = argparse.ArgumentParser(description='Interactive HSV color trackbar on warped Ingenious board')
    parser.add_argument(
        '--image', default=default_img,
        help='Path to board image (default: imagini_auxiliare/piese_1.jpg)',
    )
    parser.add_argument('--size', type=int, default=520, help='Display size per panel in pixels')
    args = parser.parse_args()

    img_path = args.image
    if not os.path.exists(img_path):
        img_path = os.path.join(params.project_root, args.image)
    img = cv.imread(img_path)
    if img is None:
        raise FileNotFoundError('Could not load image: %s' % args.image)

    warped, _, _ = extract_board(img, params)
    run_color_trackbar(warped, display_size=args.size, title_tag='[%s]' % os.path.basename(img_path))


if __name__ == '__main__':
    main()
