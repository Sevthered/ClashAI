"""tv_frames: TV board pixels land on our board; the whole-second timer becomes an even per-frame clock."""
import numpy as np

from pipeline.live.tv_frames import OUR_BOARD, TV_BOARD, clock, convert


def test_board_corners_map_onto_ours():
    tv = np.zeros((960, 540, 3), np.uint8)
    x0, y0, x1, y1 = (int(round(v)) for v in TV_BOARD)
    tv[y0 - 2:y0 + 3, x0 - 2:x0 + 3] = 255
    tv[y1 - 2:y1 + 3, x1 - 2:x1 + 3] = 255
    out = convert(tv)
    assert out.shape == (1280, 720, 3)
    for x, y in ((OUR_BOARD[0], OUR_BOARD[1]), (OUR_BOARD[2], OUR_BOARD[3])):
        assert out[int(round(y)), int(round(x))].max() > 100


def test_clock_spreads_frames_over_their_second():
    assert clock([None, 10, 10, None, 10, 10, 11, 11, None]) == [None, 10.0, 10.25, None, 10.5, 10.75, 11.0, 11.5, None]
