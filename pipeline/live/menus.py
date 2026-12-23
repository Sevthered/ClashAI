"""Auto-queue between matches (official client, 720x1280 stream): the result screen's OK, then the main menu's Battle.

Screens are told apart by two colour patches measured on 2026-12-21 frames (fractions of matching pixels):
  * Battle button, box (270, 975)-(450, 1035): solid yellow (255, 187, 0) -> 0.56 on the main menu, ~0 in a battle
    and on the result screen.
  * OK button, box (320, 1150)-(400, 1185): blue (78, 175, 255) -> 0.56 on the result screen, 0 elsewhere.
The reward chests after a win (2026-12-22) are told by their pale-yellow stars, mirrored about the centre column, on a
backdrop whose left and right edges match: 96% of the frames while one was up, 0 of 15,938 other frames (auto23-26).
Anything else (matchmaking, loading, another popup, another app) is 'other': no tap. The Battle button starts
whatever mode the operator selected on the menu.
"""
from __future__ import annotations

import numpy as np

BATTLE_BOX, BATTLE_TAP = (270, 975, 450, 1035), (360 / 720, 1004 / 1280)
OK_BOX, OK_TAP = (320, 1150, 400, 1185), (360 / 720, 1168 / 1280)
MIN_FRAC = 0.3
# The Trophy Road result screen puts "Play Again" left of OK, so OK sits at x ~466, not 360: find the blue button in
# the bottom band instead (columns of the band with >= OK_COL_FRAC blue rows; the widest run is the button).
OK_BAND, OK_COL_FRAC, OK_MIN_W = (200, 1135, 700, 1200), 0.5, 80
# Gift Tokens event (2026-12-21): the result screen has a gift box (bottom right) to pick before leaving; OK first
# brings "Leave the round? You haven't locked in!" with a green Stay (left) and a red Leave (right).
GIFT_TAP = (645 / 720, 1165 / 1280)
STAY_BOX, LEAVE_BOX, STAY_TAP = (120, 835, 310, 875), (410, 835, 600, 875), (215 / 720, 855 / 1280)
# The gift box opens "Naughty or Nice? Will you share or take?" (6 s countdown): red Naughty (take) left, green Nice
# (share) right. Operator's choice (2026-12-21): Naughty. Afterwards (or when time ran out: "Round canceled") the
# panel has a blue Close button.
NAUGHTY_BOX, NICE_BOX = (110, 1000, 330, 1080), (390, 1000, 610, 1080)
NAUGHTY_TAP, NICE_TAP = (220 / 720, 1043 / 1280), (500 / 720, 1043 / 1280)
CLOSE_BOX, CLOSE_TAP = (260, 1050, 460, 1110), (360 / 720, 1078 / 1280)
# After a pick that earned tokens the same spot holds a yellow "Add to tree" (255, 191, 88) instead of Close.

# Reward chest: 4 taps to roll the stars, one to open, one per reward shown. The tap point is empty on the chest and
# reward screens and also on the main menu and the result screen, in case the screen changes under the tap.
STAR_BOX, STAR_AREA, STAR_MIRROR, EDGE_MAX = (230, 170, 491, 430), (600, 9000), 0.7, 12.0
CHEST_TAP = (360 / 720, 1130 / 1280)
CHEST_MAX_TAPS = 40                                     # two chests take ~14: past this something else is wrong
# Second landmarks (2026-12-23, a24-27 frames), so that a popup with a button of the right colour in the right place is
# not taken for one of our screens: the selected tab of the bottom bar on the main menu (median (77, 111, 145); a popup
# dims or covers it) and the green "Naughty or Nice?" header of every gift panel (median (62, 122, 35)).
NAV_BOX, NAV_RGB = (262, 1172, 300, 1198), (77, 111, 145)
GIFT_HEAD_BOX, GIFT_HEAD_RGB = (60, 352, 660, 366), (62, 122, 35)
MARK_TOL = 20


def _frac(img: np.ndarray, box, test) -> float:
    x0, y0, x1, y1 = box
    p = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    return float(test(p).mean()) if p.size else 0.0


def _mark(img: np.ndarray, box, rgb) -> bool:
    """Is the median colour of ``box`` within MARK_TOL of ``rgb``?"""
    x0, y0, x1, y1 = box
    return bool(np.all(np.abs(np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0) - np.array(rgb)) <= MARK_TOL))


def _yellow(p):
    return (p[:, 0] > 220) & (p[:, 1] > 150) & (p[:, 1] < 215) & (p[:, 2] < 70)


def _blue(p):
    return (p[:, 2] > 200) & (p[:, 0] < 120) & (p[:, 1] > 120) & (p[:, 1] < 200)


def ok_button(img: np.ndarray):
    """Frame-normalised centre of the blue OK button in the bottom band, or None."""
    x0, y0, x1, y1 = OK_BAND
    band = img[y0:y1, x0:x1].astype(np.int32)
    blue = _blue(band.reshape(-1, 3)).reshape(band.shape[:2])
    cols = blue.mean(axis=0) >= OK_COL_FRAC
    best, run, start, best_start = 0, 0, 0, 0
    for i, c in enumerate(cols):
        if c:
            if run == 0:
                start = i
            run += 1
            if run > best:
                best, best_start = run, start
        else:
            run = 0
    if best < OK_MIN_W:
        return None
    return ((x0 + best_start + best / 2) / 720, (y0 + y1) / 2 / 1280)


def _gold(p):
    return (p[:, 0] > 220) & (p[:, 1] > 150) & (p[:, 1] < 225) & (p[:, 2] < 130)


def _green(p):
    return (p[:, 1] > 180) & (p[:, 0] < 140) & (p[:, 2] < 150)


def _red(p):
    return (p[:, 0] > 210) & (p[:, 1] < 120) & (p[:, 2] < 130)


def chest_screen(img: np.ndarray) -> bool:
    """A reward chest, or the reward it gave, is waiting for a tap."""
    x0, y0, x1, y1 = STAR_BOX
    p = img[y0:y1, x0:x1].astype(np.int32)
    star = ((p[..., 0] > 240) & (p[..., 1] > 215) & (p[..., 2] > 90) & (p[..., 2] < 225)
            & (p[..., 0] - p[..., 2] > 25))
    if not STAR_AREA[0] <= star.sum() <= STAR_AREA[1]:
        return False
    flip = star[:, ::-1]
    if (star & flip).sum() / (star | flip).sum() < STAR_MIRROR:
        return False
    left = img[60:1270:10, 4:16].astype(np.float32).mean(axis=1)
    right = img[60:1270:10, 704:716].astype(np.float32).mean(axis=1)
    return float(np.abs(left - right).mean()) <= EDGE_MAX


def frozen_result(img: np.ndarray, elixir) -> bool:
    """The result screen, although the timer reads: a match that ends in the last seconds of overtime leaves its red
    clock lit behind it (auto27 match 4: 40 reads "in battle", a card tap reopened the gift panel, OK never came). OK
    button and no elixir: those 40 of the 9,954 in-battle reads of auto24-27, no others."""
    return elixir is None and ok_button(img) is not None


def screen(img: np.ndarray) -> str:
    """'leave_popup' | 'gift_pick' | 'chest' | 'result' | 'gift_close' | 'gift_add' | 'menu' | 'other' (720x1280 RGB)."""
    if img.shape[0] != 1280 or img.shape[1] != 720:
        return "other"
    if _frac(img, STAY_BOX, _green) >= MIN_FRAC and _frac(img, LEAVE_BOX, _red) >= MIN_FRAC:
        return "leave_popup"
    gift = _mark(img, GIFT_HEAD_BOX, GIFT_HEAD_RGB)
    if gift and _frac(img, NAUGHTY_BOX, _red) >= MIN_FRAC and _frac(img, NICE_BOX, _green) >= MIN_FRAC:
        return "gift_pick"
    if chest_screen(img):
        return "chest"
    if ok_button(img) is not None:
        return "result"
    if gift and _frac(img, CLOSE_BOX, _blue) >= 0.6:
        return "gift_close"
    if gift and _frac(img, CLOSE_BOX, _gold) >= 0.6:
        return "gift_add"
    if _frac(img, BATTLE_BOX, _yellow) >= MIN_FRAC and _mark(img, NAV_BOX, NAV_RGB):
        return "menu"
    return "other"


# Screens that say a match is over (a lost timer alone does not: a reconnect or a notification can hide it).
END_SCREENS = frozenset({"result", "gift_pick", "gift_close", "gift_add", "leave_popup", "chest", "menu"})


class NavGate:
    """Which auto-queue taps are allowed now. The result and gift screens count only between a match's end and the next
    main menu (and at the start of a run, which may find one up), and every tap has a cap per match: auto23-27 never
    needed more than 1 of each (OK once 2), while one stuck screen of auto27 took 41 Close taps. Past a cap all
    menu taps stop until the next match starts (the operator starts it, or restarts the agent)."""

    CAPS = {"Stay": 3, "Naughty": 2, "Nice": 2, "Close": 3, "Add to tree": 3, "gift box": 1, "OK": 3, "Battle": 4,
            "open": CHEST_MAX_TAPS}
    AFTER_MATCH = frozenset({"result", "gift_pick", "gift_close", "gift_add"})

    def __init__(self):
        self.after_match, self.counts, self.stopped = True, {}, None

    def match_started(self) -> None:
        self.after_match, self.counts, self.stopped = False, {}, None

    def match_over(self) -> None:
        self.after_match, self.counts = True, {}

    def done(self, act: str) -> bool:
        """Has ``act`` reached its cap?"""
        return self.counts.get(act, 0) >= self.CAPS[act]

    def allow(self, scr: str, act: str) -> bool:
        """May the agent tap ``act`` on screen ``scr`` now? Counts it if so; sets ``stopped`` when a cap is hit."""
        if self.stopped or (scr in self.AFTER_MATCH and not self.after_match):
            return False
        if self.done(act):
            self.stopped = f"{act} tapped {self.CAPS[act]} times on {scr!r}"
            return False
        if scr == "menu":
            self.after_match = False
        self.counts[act] = self.counts.get(act, 0) + 1
        return True
