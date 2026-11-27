"""
Environment + SARSA agent for Void Shooter (no graphics here).

Reinforcement learning (Chapter 5):
  Agent       -> the AI spaceship
  Environment -> the block picture, falling bombs, falling power-ups
  State  s    -> what the ship can see (see World.state)
  Action a    -> LEFT, RIGHT, SHOOT, WAIT
  Reward r    -> see the R_* constants below
  Policy pi   -> epsilon-greedy over Q(s, a)

SARSA:  Q(S,A) <- Q(S,A) + alpha * [R + gamma * Q(S',A') - Q(S,A)]
"""

import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ART_FILE = os.path.join(HERE, "art.txt")
BRAIN_FILE = os.path.join(HERE, "brain.json")
BRAIN_VERSION = 3

BLOCK_DOTS = 3                      # one block = 3x3 braille dots
STEPS_PER_SECOND = 12               # game time: 1 AI step = 1/12 s

LEFT, RIGHT, SHOOT, WAIT = 0, 1, 2, 3
ACTIONS = [LEFT, RIGHT, SHOOT, WAIT]
ACTION_NAMES = ["LEFT", "RIGHT", "SHOOT", "WAIT"]

# rewards
R_HIT = 1.0         # per block destroyed
R_MISS = -0.3       # shot into an empty column
R_STEP = -0.05      # every step: hurry up!
R_BOMB = -8.0       # hit by a bomb
R_POWER = 5.0       # power-up caught
R_CLEAR = 20.0      # picture cleared
R_CLOSER = 0.5      # per column closer to a power-up it must catch (minus when moving away)

BOMB_SPEED, POWER_SPEED = 0.8, 0.5  # rows per step
DANGER_ROWS = 6                     # a bomb this close to the ground is "danger"
IMMINENT_ROWS = 2.5                 # ...and this close means "move now!"
STUN_STEPS = 12
POWER_STEPS = 80
POWER_SLACK = 4                     # power-up shows in the state when it's time to go
CHASE = 9                           # first state number of "chase a power-up" states
PURPLE_RADIUS = 7
WIDE_RADIUS = 2                     # WIDE beam hits 5 columns
RAPID_PER_SHOT = 3
MAX_STEPS = 3000

POWER_KINDS = ["WIDE", "RAPID", "SHIELD", "PURPLE"]


def load_art():
    """Decode braille ASCII art into a 2D grid of blocks."""
    rows = open(ART_FILE, encoding="utf-8").read().splitlines()
    bits = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3)]
    width = max(len(r) for r in rows) * 2
    dots = [[0] * width for _ in range(len(rows) * 4)]
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            v = ord(ch) - 0x2800
            if 0 <= v < 256:
                for b, (dx, dy) in enumerate(bits):
                    if v >> b & 1:
                        dots[r * 4 + dy][c * 2 + dx] = 1
    k = BLOCK_DOTS
    grid = [[any(dots[y][x] for y in range(Y, min(len(dots), Y + k))
                 for x in range(X, min(width, X + k)))
             for X in range(0, width, k)]
            for Y in range(0, len(dots), k)]
    grid = [row for row in grid if any(row)]
    keep = [c for c in range(len(grid[0])) if any(row[c] for row in grid)]
    return [row[keep[0]:keep[-1] + 1] for row in grid]


class World:
    """The environment: blocks, bombs, power-ups and the ship's column."""

    def __init__(self):
        self.template = load_art()
        self.rows, self.cols = len(self.template), len(self.template[0])
        self.ground = self.rows + 3.0            # row where the ship flies
        self.reset()

    def reset(self):
        self.grid = [row[:] for row in self.template]
        self.count = [sum(self.grid[r][c] for r in range(self.rows)) for c in range(self.cols)]
        self.total = self.remaining = sum(self.count)
        self.col = self.cols // 2
        self.bombs = []                           # [col, row]
        self.powerups = []                        # [col, row, kind]
        self.active = {}                          # kind -> steps left
        self.steps = self.stun = 0
        self.bomb_timer, self.power_timer = 30, 40
        self.bombs_hit = self.powers_caught = self.dodged = 0
        self.events = []                          # read by the renderer

    # ------------------------------------------------------------ helpers
    def lowest(self, col):
        for r in range(self.rows - 1, -1, -1):
            if self.grid[r][col]:
                return r
        return None

    def destroy(self, col):
        r = self.lowest(col)
        if r is not None:
            self.grid[r][col] = False
            self.count[col] -= 1
            self.remaining -= 1
        return r

    def has(self, col):
        return 0 <= col < self.cols and self.count[col] > 0

    def target_powerup(self):
        """A power-up the ship must move for NOW: reachable, with little time to spare."""
        best = None
        for p in self.powerups:
            slack = (self.ground - p[1]) / POWER_SPEED - abs(p[0] - self.col)
            if 0 <= slack <= POWER_SLACK and (best is None or p[1] > best[1]):
                best = p
        return best

    # -------------------------------------------------------------- state
    def state(self):
        """normal:  s = (above, left_has, right_has, nearest_dir, nearest_dist, bomb_here, bomb_side)
        chase:   s = (CHASE, power_dir, bomb_here, bomb_side)   when a power-up must be caught now

        bomb_here: 0 none, 1 falling on me soon, 2 about to hit me
        bomb_side: 0 none, -1 left column dangerous, 1 right, 2 both
        power_dir: -1 left, 0 above me, 1 right, 2 none (to catch now)"""
        c = self.col
        above = int(self.has(c))
        left_has, right_has = int(self.has(c - 1)), int(self.has(c + 1))
        ndir = ndist = 0
        if not (above or left_has or right_has):
            for d in range(2, self.cols):
                l, r = self.has(c - d), self.has(c + d)
                if l or r:
                    if l and r:     # both sides: go where there are more blocks
                        l = sum(self.count[:c]) >= sum(self.count[c + 1:])
                    ndir = -1 if l else 1
                    ndist = 0 if d <= 4 else 1 if d <= 10 else 2
                    break
        here, side_l, side_r = 0, False, False
        for bc, br in self.bombs:
            if br < self.ground - DANGER_ROWS:
                continue
            if bc == c:
                here = max(here, 2 if br >= self.ground - IMMINENT_ROWS else 1)
            elif bc == c - 1:
                side_l = True
            elif bc == c + 1:
                side_r = True
        side = 2 if side_l and side_r else -1 if side_l else 1 if side_r else 0
        p = self.target_powerup()
        if p is not None:
            # chase mode: only what matters for catching it (shared across all pictures)
            return (CHASE, (p[0] > c) - (p[0] < c), here, side)
        return (above, left_has, right_has, ndir, ndist, here, side)

    # --------------------------------------------------------------- step
    def step(self, action):
        """Apply the action, then let the world move. Returns (reward, done)."""
        self.steps += 1
        r = R_STEP
        target = self.target_powerup()
        dist_before = abs(target[0] - self.col) if target else 0
        if self.stun:
            self.stun -= 1
        elif action == LEFT:
            self.col = max(0, self.col - 1)
        elif action == RIGHT:
            self.col = min(self.cols - 1, self.col + 1)
        elif action == SHOOT:
            r += self.shoot()
        if target:                                # reward shaping: getting closer is good
            r += R_CLOSER * (dist_before - abs(target[0] - self.col))
        r += self.move_objects()
        self.spawn()
        for k in list(self.active):
            if k != "SHIELD":
                self.active[k] -= 1
                if self.active[k] <= 0:
                    del self.active[k]
        if self.remaining == 0:
            return r + R_CLEAR, True
        return r, self.steps >= MAX_STEPS

    def shoot(self):
        cols = [self.col]
        if "WIDE" in self.active:
            cols = [c for c in range(self.col - WIDE_RADIUS, self.col + WIDE_RADIUS + 1) if 0 <= c < self.cols]
        per_col = RAPID_PER_SHOT if "RAPID" in self.active else 1
        hits = 0
        for c in cols:
            top = None
            for _ in range(per_col):
                row = self.destroy(c)
                if row is not None:
                    hits += 1
                    top = row
            self.events.append(("beam", c, top))
        return hits * R_HIT if hits else R_MISS

    def move_objects(self):
        r = 0.0
        for b in self.bombs:
            b[1] += BOMB_SPEED
        for b in [b for b in self.bombs if b[1] >= self.ground]:
            self.bombs.remove(b)
            if b[0] == self.col:
                if "SHIELD" in self.active:
                    del self.active["SHIELD"]
                    self.events.append(("shield", b[0]))
                else:
                    r += R_BOMB
                    self.bombs_hit += 1
                    self.stun = STUN_STEPS
                    self.events.append(("boom", b[0]))
            else:
                self.dodged += 1
                self.events.append(("fizzle", b[0]))
        for p in self.powerups:
            p[1] += POWER_SPEED
        for p in [p for p in self.powerups if p[1] >= self.ground]:
            self.powerups.remove(p)
            if p[0] == self.col:
                r += R_POWER
                self.powers_caught += 1
                self.activate(p[2])
            else:
                self.events.append(("lost", p[0]))
        return r

    def activate(self, kind):
        self.events.append(("power", self.col, kind))
        if kind == "PURPLE":
            cr = self.lowest(self.col)
            cr = self.rows // 2 if cr is None else cr
            rad = PURPLE_RADIUS
            for rr in range(max(0, cr - rad), min(self.rows, cr + rad + 1)):
                for cc in range(max(0, self.col - rad), min(self.cols, self.col + rad + 1)):
                    if self.grid[rr][cc] and (rr - cr) ** 2 + (cc - self.col) ** 2 <= rad * rad:
                        self.grid[rr][cc] = False
                        self.count[cc] -= 1
                        self.remaining -= 1
            self.events.append(("purple", self.col, cr))
        elif kind == "SHIELD":
            self.active["SHIELD"] = 1
        else:
            self.active[kind] = POWER_STEPS

    def spawn(self):
        self.bomb_timer -= 1
        if self.bomb_timer <= 0:                  # bombs drop out of the picture toward the ship
            c = max(0, min(self.cols - 1, self.col + random.randint(-1, 1)))
            low = self.lowest(c)
            self.bombs.append([c, float(low + 1 if low is not None else self.rows // 2)])
            self.bomb_timer = random.randint(22, 38)
        self.power_timer -= 1
        if self.power_timer <= 0:
            c = max(0, min(self.cols - 1, self.col + random.randint(-8, 8)))
            self.powerups.append([c, float(self.rows * 0.35), random.choice(POWER_KINDS)])
            self.power_timer = random.randint(35, 60)


Q_INIT = 12.0      # optimistic start: untried actions look good, so every action gets tried


def optimistic():
    return Q_INIT


class SarsaAgent:
    def __init__(self, alpha=0.1, gamma=0.9):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(optimistic)
        self.epsilon, self.steps, self.episodes = 1.0, 0, 0
        self.times, self.best = [], None

    def policy(self, s, greedy=False):
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)                                 # explore
        best = max(self.Q[(s, a)] for a in ACTIONS)
        return random.choice([a for a in ACTIONS if self.Q[(s, a)] == best])  # exploit

    def update(self, s, a, r, s2, a2, done):
        target = r if done else r + self.gamma * self.Q[(s2, a2)]
        self.Q[(s, a)] += self.alpha * (target - self.Q[(s, a)])

    def decay(self):
        self.steps += 1
        self.epsilon = max(0.03, self.epsilon * 0.9985)

    def save(self):
        data = {"version": BRAIN_VERSION, "epsilon": self.epsilon, "steps": self.steps,
                "episodes": self.episodes, "times": self.times[-300:], "best": self.best,
                "Q": {",".join(map(str, s)) + f"|{a}": v for (s, a), v in self.Q.items()}}
        with open(BRAIN_FILE, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls):
        agent = cls()
        try:
            with open(BRAIN_FILE) as f:
                data = json.load(f)
            if data.get("version") != BRAIN_VERSION:
                return agent
            for key, v in data["Q"].items():
                s, a = key.split("|")
                agent.Q[(tuple(int(x) for x in s.split(",")), int(a))] = v
            agent.epsilon, agent.steps = data["epsilon"], data["steps"]
            agent.episodes, agent.times, agent.best = data["episodes"], data["times"], data["best"]
        except (OSError, ValueError, KeyError):
            pass
        return agent


class Runner:
    """Runs SARSA episodes step by step (used by the game and by tests)."""

    def __init__(self, agent=None, world=None):
        self.agent = agent or SarsaAgent()
        self.world = world or World()
        self.new_episode()

    def new_episode(self):
        self.world.reset()
        self.prev = None                    # (S, A, R) waiting for S', A'
        self.last = None
        self.ep_return = 0.0

    def step(self, greedy=False):
        """One SARSA step. Returns 'cleared' / 'timeout' when an episode ends, else None."""
        w, ag = self.world, self.agent
        s2 = w.state()
        a2 = ag.policy(s2, greedy)                          # choose A' from S'
        if self.prev and not greedy:
            ag.update(*self.prev, s2, a2, False)            # SARSA update
        r, done = w.step(a2)                                # take A', observe R
        self.ep_return += r
        self.last = (s2, a2, r)
        if not greedy:
            ag.decay()
        if not done:
            self.prev = (s2, a2, r)
            return None
        cleared = w.remaining == 0
        if not greedy:
            ag.update(s2, a2, r, None, None, True)          # terminal update
            ag.episodes += 1
            secs = w.steps / STEPS_PER_SECOND
            ag.times.append(round(secs, 2) if cleared else None)
            ag.times = ag.times[-300:]
            if cleared and (ag.best is None or secs < ag.best):
                ag.best = secs
        return "cleared" if cleared else "timeout"
