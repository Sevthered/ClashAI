"""Defence check: before the model's answer to a LONE attack is tapped, a simulator plays its own best alternatives and may swap the card or the tile.

The model proposes (its best affordable cards, a few of its best cells for each); ``defence_sim`` plays each one out; the model is overruled only when another of ITS choices
loses at least ``GAIN`` less tower damage. No answer in time, a dead simulator, a second enemy on the board, a second card in the same attack: the model's play stands.

Why and how well (research/2026-12-24-review/README.md): offline it cut the damage of a lone attack by about half. The simulator's verdict matches live damage for the four
``TESTED`` attackers (rank correlation 0.6); for others it is right on average but weak case by case (0.2), so there the lone look only logs.

Two looks at a play. ``lone``: the first answer to a lone attack, played out from the moment the enemy card went down. ``board`` (scope ``board``): any other play while an enemy
is on our side: every body the reader sees is put down and the next ``H_S`` seconds are played (research/2026-12-25-full-board/README.md: 1,533 real plays; when the
simulator calls our play a poor choice we really lose more, 0.25 live HP a simulated one [0.08, 0.45] with two or more enemy cards on the board). It overstates damage about
fourfold, so there everything is priced in ITS HP: 300 is worth about 75. An X-Bow of the model is never overruled there: ten seconds cannot value a siege.

Modes: ``off``; ``shadow`` = compute and log, never act; ``on``; ``alternate`` = on in odd matches, shadow in even ones (same opponents' pool, so damage can be compared); ``coin`` = every swap is played or only logged on the toss of a coin: the damage after played and
unplayed swaps then differs by the swap alone."""
from __future__ import annotations

import json
import os
import queue
import random
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
SIM_PYTHON = Path(os.environ.get("CLASHAI_SIM_PYTHON", "~/.cache/clashai-sim/venv/bin/python")).expanduser()
SIM_CARD = {"knight": "Knight", "archers": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeletons": "Skeletons", "electro_spirit": "ElectroSpirit", "the_log": "Log", "fireball": "Fireball"}
SIM_BODY = {"knight": "Knight", "archer": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeleton": "Skeletons", "electro_spirit": "ElectroSpirit"}
API_CARD = {"Knight": "Knight", "Archers": "Archer", "Tesla": "Tesla", "X-Bow": "Xbow", "Skeletons": "Skeletons", "Electro Spirit": "ElectroSpirit", "The Log": "Log", "Fireball": "Fireball"}
COST = {"knight": 3, "archers": 3, "tesla": 4, "x_bow": 6, "skeletons": 1, "electro_spirit": 1, "the_log": 2, "fireball": 4}
LEVELS = {"Knight": 12, "Archer": 11, "Tesla": 10, "Xbow": 11, "Skeletons": 9, "ElectroSpirit": 8, "Log": 11, "Fireball": 12}       # 2026-12-24; read_levels() is newer
KING_HP, PRINCESS_HP = 4824, {8: 2304, 9: 2534, 10: 2786, 11: 3052, 12: 3346}
# reader name -> (simulator name, the usual level among 82 opponents, 2026-12-21..24)
TESTED = {"hog_rider": ("HogRider", 11), "princess": ("Princess", 10), "battle_ram": ("BattleRam", 10), "royal_hog": ("RoyalHogs", 10)}
LOGGED = {"mega_knight": ("MegaKnight", 10), "prince": ("Prince", 10), "minipekka": ("MiniPekka", 10), "knight": ("Knight", 10), "barbarian": ("Barbarians", 11), "bandit": ("Assassin", 10), "witch": ("Witch", 10),
          "valkyrie": ("Valkyrie", 10), "dark_prince": ("DarkPrince", 10), "goblin_giant": ("GoblinGiant", 10), "pekka": ("Pekka", 10), "ram_rider": ("RamRider", 10), "royal_giant": ("RoyalGiant", 10),
          "elite_barbarian": ("AngryBarbarians", 10), "bowler": ("Bowler", 10), "wizard": ("Wizard", 10), "musketeer": ("Musketeer", 10), "giant": ("Giant", 10), "golem": ("Golem", 10), "balloon": ("Balloon", 10)}
COMPANY_S = 1.2                                      # an enemy seen this recently (or carried through a lost read) is still there: the attack is not alone
FALL = 1500                                          # what losing a princess is worth beyond her HP (a judgement: a crown, and her lane opens); the king five times that
HUNG_S = 5.0                                         # a question unanswered this long: the simulator is stuck, and is ended
# every body name the reader can say -> the engine's
FOE_BODY = dict(archer="Archer", balloon="Balloon", bandit="Assassin", barbarian="Barbarian", barbarian_hut="BarbarianHut", bat="Bat", battle_healer="BattleHealer", battle_ram="BattleRam", bomb_tower="BombTower", bomber="Bomber",
            bowler="Bowler", brawler="GoblinBrawler", cannon="Cannon", cannon_cart="MovingCannon", dark_prince="DarkPrince", dart_goblin="BlowdartGoblin", electro_dragon="ElectroDragon", electro_giant="ElectroGiant", electro_spirit="ElectroSpirit",
            electro_wizard="ElectroWizard", elite_barbarian="AngryBarbarian", elixir_golem_large="ElixirGolem1", elixir_golem_medium="ElixirGolem2", elixir_golem_small="ElixirGolem4", executioner="AxeMan", fire_spirit="FireSpirits",
            firecracker="Firecracker", fisherman="Fisherman", flying_machine="DartBarrell", furnace="Furnace_rework", giant="Giant", giant_skeleton="GiantSkeleton", goblin="Goblin_Stab", goblin_cage="GoblinCage", goblin_hut="GoblinHut_Rework", golden_knight="GoldenKnight",
            golem="Golem", golemite="Golemite", guard="SkeletonWarrior", heal_spirit="HealSpirit", hog="VoodooHog", hog_rider="HogRider", baby_dragon="BabyDragon", hunter="Hunter", ice_golem="IceGolemite", ice_spirit="IceSpirits", ice_wizard="IceWizard",
            inferno_dragon="InfernoDragon", inferno_tower="InfernoTower", knight="Knight", lava_hound="LavaHound", lava_pup="LavaPups", little_prince="LittlePrince", lumberjack="RageBarbarian", magic_archer="EliteArcher", mega_knight="MegaKnight", mega_minion="MegaMinion",
            mighty_miner="MightyMiner", miner="Miner", minion="Minions", minipekka="MiniPekka", monk="Monk", mortar="Mortar", mother_witch="WitchMother", musketeer="Musketeer", night_witch="DarkWitch", pekka="Pekka", phoenix_egg="PhoenixEgg", phoenix_large="Phoenix",
            phoenix_small="PhoenixNoRespawn", prince="Prince", princess="Princess", ram_rider="Ram", rascal_boy="RascalBoy", rascal_girl="RascalGirl", royal_ghost="Ghost", royal_giant="RoyalGiant", royal_guardian="ChampionGuard", royal_hog="RoyalHog", royal_recruit="Recruit",
            skeleton="Skeleton", skeleton_dragon="SkeletonDragon", skeleton_king="SkeletonKing", sparky="ZapMachine", spear_goblin="SpearGoblin", tesla="Tesla", tombstone="Tombstone", valkyrie="Valkyrie", wall_breaker="Wallbreaker", witch="Witch", wizard="Wizard", x_bow="Xbow",
            zappy="MiniZapMachine", archer_queen="ArcherQueen", boss_bandit="BossBandit", goblinstein="goblinstein", goblinstein_doctor="goblinstein_doctor", suspicious_bush="SuspiciousBush", goblin_drill="GoblinDrill", berserker="Berserker", goblin_demolisher="GoblinDemolisher", goblin_giant="GoblinGiant", goblin_machine="GoblinMachine", rune_giant="GiantBuffer", skeleton_barrel="SkeletonBalloon", spirit_empress="MergeMaiden_Normal", spirit_empress_mounted="MergeMaiden_Mounted")
GAP_S, ROWS, FIRST_S = 6.0, (16.4, 18.7), 2.1        # a fresh sight at the river's edge (rows from our back line); the first answer within this long of it
LAG_S = 1.8                                          # decision -> landing, counted from the enemy's first sight (lag_check.py, sim_v_live.py)
GAIN, JITTER = 300.0, 5                              # damage that must be saved to overrule; ticks early / late
ELIXIR = 100.0                                       # ... and this much more for every elixir the other card costs extra (a judgement, not a measurement: the X-Bow is
#                                                      also our attack, and most towers fall after we were short of elixir)
TOP_CARDS, TOP_CELLS, APART, FINAL = 4, 4, 1.5, 4
# full boards (scope "board")
H_S, FOE_HP, FOE_LEVEL = 10.0, 0.7, 10               # seconds played; the HP share every enemy body gets (HP is not read: 0.35 to 1 rank alike); their usual level
DELAY_S = 1.6                                        # decision -> landing from the frame decided on; the enemies are already drawn ``lead_s`` ahead
BOARD_GAIN, BOARD_ELIXIR, BOARD_FALL, DEALT = 300.0, 300.0, 500, 0.5        # simulated HP: to overrule, for an extra elixir, for a fallen princess; worth of damage WE deal
NO_BODY = frozenset({"bomb", "giant_snowball", "elixir_collector"})          # read as units, but nothing that attacks: left out without a word
MIN_SCORE, OUR_SIDE = 0.4, 18.7                      # a detection counts from here; an attack is on when a body is on our side of this row
BUDGET_S = 0.45                                      # the model's own play waits this long for an answer, never longer


def read_levels(battlelog: Path = REPO / "data/live_logs/battlelog.jsonl") -> tuple[dict, int]:
    """Our card levels and our princesses' level from the newest stored battle; the constants when there is none."""
    levels, tower = dict(LEVELS), 9
    try:
        rows = [json.loads(line) for line in open(battlelog, encoding="utf-8")]
        me = max((r for r in rows if r.get("type") == "PvP"), key=lambda r: r["battleTime"])["team"][0]
        unified = lambda c: int(c["level"]) + 16 - int(c["maxLevel"])
        levels.update({API_CARD[c["name"]]: unified(c) for c in me["cards"] if c["name"] in API_CARD})
        tower = next((unified(c) for c in me.get("supportCards", ()) if c["name"] == "Tower Princess"), tower)
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return levels, tower


class SimPool:
    """The simulator process. ``ask`` never blocks longer than its timeout and never raises: None = no answer."""

    def __init__(self, workers: int = 4, python: Path = SIM_PYTHON, log: Optional[Path] = None, argv: Optional[Sequence[str]] = None):
        self.argv = list(argv) if argv else [str(python), "-m", "pipeline.live.defence_sim", str(workers)]
        self.log, self.proc, self.answers, self.n, self.error = log, None, queue.Queue(), 0, None
        self.open_since: Optional[float] = None                         # when the question still unanswered was asked

    def start(self, timeout: float = 30.0) -> bool:
        try:
            err = open(self.log, "ab") if self.log else subprocess.DEVNULL
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, cwd=REPO,
                                         env={**os.environ, "ROYALE_RUNTIME": "unpinned-linux", "PYTHONPATH": str(REPO)})
        except OSError as e:
            self.error = f"cannot start: {e}"; return False
        threading.Thread(target=self._read, daemon=True).start()
        try:
            if "ready" in (self.answers.get(timeout=timeout) or {}): return True
        except queue.Empty:
            pass
        self.error = self.error or "no sign of life"; self.close(); return False

    def _read(self) -> None:
        for line in self.proc.stdout:
            try: self.answers.put(json.loads(line))
            except ValueError: pass
        self.error = self.error or "the simulator process ended"; self.answers.put(None)

    def ask(self, fights: list, timeout: float) -> Optional[list]:
        if self.error or self.proc is None: return None
        end = time.monotonic() + timeout
        try:
            # never two questions in the pipe: a stuck simulator would let it fill up, and the write below would then block for ever
            while self.open_since is not None:
                try: a = self.answers.get_nowait()
                except queue.Empty:
                    if time.monotonic() - self.open_since > HUNG_S: self.error = "stuck: no answer"; self.proc.kill()
                    return None
                if a is None: return None
                if a.get("id") == self.n: self.open_since = None
            self.n += 1; self.open_since = time.monotonic()
            self.proc.stdin.write(json.dumps({"id": self.n, "fights": fights}) + "\n"); self.proc.stdin.flush()
            while True:
                a = self.answers.get(timeout=max(0.001, end - time.monotonic()))
                if a is None: return None
                if a.get("id") == self.n: self.open_since = None; return a["damage"]
        except queue.Empty:
            return None
        except (OSError, ValueError) as e:
            self.error = f"pipe: {e}"; return None

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(3)
            except subprocess.TimeoutExpired: self.proc.kill()


@dataclass
class Attack:
    name: str
    card: str
    level: int
    t0: float
    at: tuple[float, float]
    own: list
    tower_hp: list
    foe_towers: list
    alone: bool = True
    done: bool = False


@dataclass
class DefenceCheck:
    ask: Callable[[list, float], Optional[list]]
    mode: str = "shadow"
    levels: dict = field(default_factory=lambda: dict(LEVELS))
    tower_level: int = 9
    clock: Callable[[], float] = time.monotonic
    attack: Optional[Attack] = None
    match: int = 0
    scope: str = "lone"
    lead_s: float = 1.3
    toss: Callable[[], float] = random.random
    _last: dict = field(default_factory=dict)
    _read: Optional[tuple] = None                     # this read's units, tower shares, tower flags

    def new_match(self) -> None:
        self.match += 1; self.attack, self._last, self._read = None, {}, None

    @property
    def acting(self) -> bool:
        return self.mode in ("on", "coin") or (self.mode == "alternate" and self.match % 2 == 1)

    # ------------------------------------------------------------------ what is attacking
    def watch(self, t: float, units: Sequence, frac: Sequence, alive: Sequence) -> None:
        """Once per read, before the decision, on the same units the decision sees (host seconds)."""
        self._read = (units, frac, alive)
        foes = [u for u in units if u.side == 1 and not getattr(u, "held", False)]; names = {u.bab for u in foes}
        fresh = {n for n in names if t - self._last.get(n, -99.0) > GAP_S}
        around = {u.bab for u in units if u.side == 1} | {n for n, s in self._last.items() if t - s <= COMPANY_S}
        self._last.update({n: t for n in names})
        a = self.attack
        if a is not None:
            if around - {a.name}: a.alone = False
            if t - a.t0 > FIRST_S: self.attack = None
        if len(names | around) != 1 or not fresh: return
        n = next(iter(names)); known = TESTED.get(n) or LOGGED.get(n)
        if known is None: return
        x, row = sum(u.x for u in foes) / len(foes) * 18, 32 - sum(u.y for u in foes) / len(foes) * 32
        if not ROWS[0] <= row <= ROWS[1]: return
        self.attack = Attack(n, known[0], known[1], t, (min(max(int(x), 1), 16) + .5, 17.5), self._own(units), self._towers(frac, alive), [int(bool(v)) for v in alive[3:6]])

    def _towers(self, frac: Sequence, alive: Sequence) -> list:
        hp = [KING_HP, PRINCESS_HP.get(self.tower_level, 2534), PRINCESS_HP.get(self.tower_level, 2534)]
        return [0 if not alive[i] else max(1, round(h * (1.0 if frac[i] is None else frac[i]))) for i, h in enumerate(hp)]

    @staticmethod
    def _own(units: Sequence) -> list:
        own = []
        for u in units:
            if u.side == 0 and u.bab in SIM_BODY:
                r = 32 - u.y * 32; r = (14.4 if r < 16 else 17.6) if 14.9 < r < 17.1 else r          # nobody stands in the river
                own.append([SIM_BODY[u.bab], round(min(max(u.x * 18, .6), 17.4), 2), round(min(max(r, .6), 31.0), 2)])
        return own

    @staticmethod
    def _foes(units: Sequence) -> list:
        """Every enemy body, those carried through a lost read too, as the simulator takes them; [] unless one is on our side."""
        foes = []
        for u in units:
            if u.side == 1 and u.bab in FOE_BODY and getattr(u, "score", 1.0) >= MIN_SCORE:
                x, r = u.x * 18, 32 - u.y * 32
                if 14.9 < r < 17.1 and not (2 < x < 5 or 13 < x < 16): r = 14.4 if r < 16 else 17.6      # on the river only at the bridges
                foes.append([FOE_BODY[u.bab], round(min(max(x, .6), 17.4), 2), round(min(max(r, .6), 31.4), 2), FOE_HP])
        return foes if any(f[2] <= OUR_SIDE for f in foes) else []

    def played(self) -> None:
        """A card of ours was accepted: the attack has its first answer."""
        if self.attack is not None: self.attack.done = True

    @property
    def may_act(self) -> bool:
        """Could a review now change the play? If not, the caller taps first and reviews after: logging must not slow the model down."""
        lone = self.attack is not None and self.attack.name in TESTED
        return self.acting and (lone or self.scope == "board" and self._read is not None and bool(self._foes(self._read[0])))

    # ------------------------------------------------------------------ the check
    def _fight(self, plays: list) -> dict:
        a = self.attack
        return dict(enemy=a.card, at=list(a.at), enemy_level=a.level, levels=self.levels, tower_level=self.tower_level, tower_hp=a.tower_hp, foe_towers=a.foe_towers, own=a.own, plays=plays, fall=FALL, strict=True)

    def review(self, t: float, d: dict, options: Callable[[], list]) -> tuple[Optional[dict], Optional[dict]]:
        """``d``: the model's play; ``options()``: [{card, x, y, cost}, ..] in its own order, x / row in tiles from the left / our back line, ``d``'s own play not needed.
        -> (the option to play instead, or None; what to log, or None when there is nothing to check)."""
        a = self.attack
        if not d.get("play") or d.get("rule") in ("barrel", "threat"): return None, None
        lone = a is not None and not a.done and a.alone and t - a.t0 <= FIRST_S
        if self.scope == "board" and not (lone and a.name in TESTED): return self._review_board(d, options)
        if not lone: return None, None
        start = self.clock(); tick = round((t - a.t0 + LAG_S) * 20)
        opts = self._with_mine(d, options())
        rec = dict(attack=a.name, dt=round(t - a.t0, 2), at=a.at, tower_hp=a.tower_hp, tested=a.name in TESTED, n=len(opts))
        fight = lambda o, k: self._fight([[SIM_CARD[o["card"]], round(o["x"], 3), round(o["y"], 3), max(0, tick + k)]])
        return self._choose(rec, start, opts, fight, float, GAIN, ELIXIR, a.name in TESTED)

    def _review_board(self, d: dict, options: Callable[[], list]) -> tuple[Optional[dict], Optional[dict]]:
        """The same question on the board as it is now."""
        if self._read is None or d["card"] == "x_bow": return None, None
        units, frac, alive = self._read; foes = self._foes(units)
        if not foes: return None, None
        # an enemy the simulator has no body for: its verdict would ignore that enemy, so it is only logged
        strange = sorted({u.bab for u in units if u.side == 1 and u.bab not in FOE_BODY and u.bab not in NO_BODY and getattr(u, "score", 1.0) >= MIN_SCORE})
        start = self.clock(); tick = round((DELAY_S - self.lead_s) * 20); opts = self._with_mine(d, options())
        board = dict(enemy=None, at=None, enemy_level=FOE_LEVEL, levels=self.levels, tower_level=self.tower_level, tower_hp=self._towers(frac, alive), foe_towers=[int(bool(v)) for v in alive[3:6]],
                     own=self._own(units), foes=foes, until=round(H_S * 20), both=True, fall=BOARD_FALL, strict=True)
        rec = dict(attack="board", foes=[f[:3] for f in foes], own=board["own"], tower_hp=board["tower_hp"], tested=not strange, n=len(opts), **({"unknown": strange} if strange else {}))
        fight = lambda o, k: dict(board, plays=[[SIM_CARD[o["card"]], round(o["x"], 3), round(o["y"], 3), max(0, tick + k)]])
        return self._choose(rec, start, opts, fight, lambda v: v[0] - DEALT * v[1], BOARD_GAIN, BOARD_ELIXIR, not strange)

    @staticmethod
    def _with_mine(d: dict, options: list) -> list:
        """The model's play first, then the options that are not that very play."""
        key = lambda o: (o["card"], round(o["x"], 1), round(o["y"], 1))
        mine = dict(card=d["card"], x=d["x"] * 18, y=32 - d["y"] * 32, cost=COST[d["card"]])
        return [mine] + [o for o in options if key(o) != key(mine)]

    def _choose(self, rec: dict, start: float, opts: list, fight: Callable, value: Callable, gain: float, elixir: float, may: bool) -> tuple[Optional[dict], Optional[dict]]:
        """Two rounds: everything once, then the model's play and the FINAL best again a little early and late. ``value``: a fight's answer -> what it costs us."""
        mine = opts[0]
        left = lambda: BUDGET_S - (self.clock() - start)
        cost = lambda a: None if a is None else [None if v is None else value(v) for v in a]
        first = cost(self.ask([fight(o, 0) for o in opts], left()))
        if first is None or first[0] is None: return None, dict(rec, failed="no answer in time" if first is None else "the model's own play cannot be simulated", ms=round((self.clock() - start) * 1000))
        price = lambda i: elixir * max(0, opts[i]["cost"] - mine["cost"])
        order = sorted((i for i in range(1, len(opts)) if first[i] is not None), key=lambda i: first[i] + price(i))[:FINAL]
        if not order or first[0] - first[order[0]] - price(order[0]) <= gain / 2:                          # not close to an overrule: spare the second round
            return None, dict(rec, model=[mine["card"], first[0]], best=first[order[0]] if order else None, ms=round((self.clock() - start) * 1000))
        finals = [0] + order; more = cost(self.ask([fight(opts[i], k) for i in finals for k in (-JITTER, JITTER)], left()))
        if more is None or any(v is None for v in more): return None, dict(rec, failed="no second answer in time", ms=round((self.clock() - start) * 1000))
        score = {i: (first[i] + more[2 * k] + more[2 * k + 1]) / 3 for k, i in enumerate(finals)}
        pick = min(order, key=lambda i: (score[i] + price(i), i))
        swap = score[0] - score[pick] - price(pick) > gain
        coin = self.toss() < 0.5 if self.mode == "coin" and swap and may and self.acting else None
        rec.update(model=[mine["card"], round(mine["x"], 1), round(mine["y"], 1), round(score[0])], pick=[opts[pick]["card"], round(opts[pick]["x"], 1), round(opts[pick]["y"], 1), round(score[pick])],
                   would_swap=swap, acted=bool(swap and self.acting and may and coin is not False), **({} if coin is None else {"coin": coin}), ms=round((self.clock() - start) * 1000))
        return (opts[pick] if rec["acted"] else None), rec
