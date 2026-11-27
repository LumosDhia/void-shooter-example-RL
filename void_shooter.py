"""
Void Shooter -- pixel-art window for the SARSA spaceship (logic lives in void_env.py).

Keys:  UP/DOWN speed   G learning <-> best play   E explanation   ESC menu/quit   F full screen
"""

import math
import random

import pygame

import void_env as env
from void_env import ACTION_NAMES, ACTIONS, LEFT, RIGHT, SHOOT, WAIT, CHASE

# ------------------------------------------------------------------ canvas
W, H = 640, 360                     # low-res canvas, scaled up with hard pixels
CELL = 7
FY = 36                             # top of the block field
FPS = 60

SPEEDS = [0.2, 0.5, 1, 4, 20, 100, 400]
SPEED_NAMES = ["X1", "X2", "X5", "X20", "X100", "X500", "X2000"]

# ------------------------------------------------------------------ colours
VOID, VOID_2 = (6, 6, 18), (18, 12, 40)
INK = (10, 8, 26)
BLUE, BLUE_L = (64, 168, 255), (160, 216, 255)
RED, RED_L = (255, 64, 96), (255, 160, 176)
PURPLE, PURPLE_L, PURPLE_D = (156, 96, 255), (206, 172, 255), (64, 42, 120)
WHITE, GREY, DARK = (236, 240, 255), (128, 132, 172), (40, 34, 72)
GOLD, GREEN, ORANGE = (255, 206, 90), (110, 250, 150), (255, 140, 60)
BLOCK_TOP, BLOCK_BOT = (248, 246, 255), (176, 156, 255)

POWER_STYLE = {"WIDE": (BLUE, "WIDE BEAM"), "RAPID": (GOLD, "RAPID FIRE"),
               "SHIELD": (GREEN, "SHIELD"), "PURPLE": (PURPLE, "HOLLOW PURPLE")}

# ------------------------------------------------------------- pixel font
GLYPHS = {
    "A": ".###.#...##...#######...##...##...#", "B": "####.#...##...#####.#...##...#####.",
    "C": ".###.#...##....#....#....#...#.###.", "D": "####.#...##...##...##...##...#####.",
    "E": "######....#....####.#....#....#####", "F": "######....#....####.#....#....#....",
    "G": ".###.#...##....#.####...##...#.####", "H": "#...##...##...#######...##...##...#",
    "I": ".###...#....#....#....#....#...###.", "J": "..###...#....#....#....##..#..##...",
    "K": "#...##..#.#.#..##...#.#..#..#.#...#", "L": "#....#....#....#....#....#....#####",
    "M": "#...###.###.#.##.#.##...##...##...#", "N": "#...##...###..##.#.##..###...##...#",
    "O": ".###.#...##...##...##...##...#.###.", "P": "####.#...##...#####.#....#....#....",
    "Q": ".###.#...##...##...##.#.##..#..##.#", "R": "####.#...##...#####.#.#..#..#.#...#",
    "S": ".#####....#.....###.....#....#####.", "T": "#####..#....#....#....#....#....#..",
    "U": "#...##...##...##...##...##...#.###.", "V": "#...##...##...##...##...#.#.#...#..",
    "W": "#...##...##...##.#.##.#.##.#.#.#.#.", "X": "#...##...#.#.#...#...#.#.#...##...#",
    "Y": "#...##...#.#.#...#....#....#....#..", "Z": "#####....#...#...#...#...#....#####",
    "0": ".###.#...##..###.#.###..##...#.###.", "1": "..#...##....#....#....#....#...###.",
    "2": ".###.#...#....#...#...#...#...#####", "3": "####.....#....#.###.....#....#####.",
    "4": "...#...##..#.#.#..#.#####...#....#.", "5": "######....####.....#....##...#.###.",
    "6": "..##..#...#....####.#...##...#.###.", "7": "#####....#...#...#...#....#....#...",
    "8": ".###.#...##...#.###.#...##...#.###.", "9": ".###.#...##...#.####....#...#..##..",
    " ": "." * 35, ".": "..............................##...",
    ",": "....................##....#...#....."[:35], ":": ".....##...##........##...##........",
    "!": "..#....#....#....#....#.........#..", "?": ".###.#...#....#...#...#.........#..",
    "-": "................###................", "+": ".......#....#..#####..#....#.......",
    "/": "....#....#...#...#...#...#....#....", "(": "...#...#...#....#....#.....#.....#.",
    ")": ".#.....#.....#....#....#...#...#...", "%": "##..###..#...#...#...#...#..###..##",
    "'": "..#....#...........................", "<": "...#...#...#...#.....#.....#.....#.",
    ">": ".#.....#.....#.....#...#...#...#...", "=": "..........#####.....#####..........",
    "_": "..............................#####", "*": ".....#.#.#.###.#####.###.#.#.#.....",
    "[": ".###..#....#....#....#....#....###.", "]": ".###....#....#....#....#....#..###.",
    "|": "..#....#....#....#....#....#....#..",
    "^": "..#...###.#.#.#..#....#....#....#..", "#": ".#.#..#.#.#####.#.#.#####.#.#..#.#.",
}
for k, v in list(GLYPHS.items()):
    GLYPHS[k] = (v + "." * 35)[:35]


class PixelFont:
    def __init__(self):
        self.cache = {}

    def surf(self, text, color, scale=1):
        key = (text, color, scale)
        img = self.cache.get(key)
        if img is None:
            text = text.upper()
            w = max(1, len(text) * 6 - 1)
            img = pygame.Surface((w, 7), pygame.SRCALPHA)
            for i, ch in enumerate(text):
                g = GLYPHS.get(ch, GLYPHS["?"])
                for p, c in enumerate(g):
                    if c == "#":
                        img.set_at((i * 6 + p % 5, p // 5), color)
            if scale > 1:
                img = pygame.transform.scale(img, (w * scale, 7 * scale))
            if len(self.cache) > 3000:
                self.cache.clear()
            self.cache[key] = img
        return img

    def draw(self, surf, text, pos, color=WHITE, scale=1, anchor="topleft", shadow=True):
        img = self.surf(text, color, scale)
        rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
        if shadow:
            surf.blit(self.surf(text, INK, scale), rect.move(scale, scale))
        surf.blit(img, rect)
        return rect

    @staticmethod
    def wrap(text, max_chars):
        lines, line = [], ""
        for word in text.split():
            if word == "|":
                lines.append(line)
                line = ""
                continue
            test = f"{line} {word}".strip()
            if len(test) > max_chars and line:
                lines.append(line)
                line = word
            else:
                line = test
        return lines + [line]


# ----------------------------------------------------------------- sprites
def sprite(rows, palette):
    s = pygame.Surface((len(rows[0]), len(rows)), pygame.SRCALPHA)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in palette:
                s.set_at((x, y), palette[ch])
    return s


SHIP = ["......w......",
        ".....www.....",
        ".....wcw.....",
        "....wwcww....",
        "....wwwww....",
        "..p.wwwww.p..",
        ".pp.wpppw.pp.",
        "ppwwwwwwwwwpp",
        "pwwwwwwwwwwwp",
        "pp.ww...ww.pp"]
SHIP_PAL = {"w": WHITE, "c": BLUE, "p": PURPLE}

BOMB = ["......f..",
        ".....s...",
        "...ooso..",
        "..o###o..",
        ".o#h###o.",
        ".o##w##o.",
        ".o##w##o.",
        ".o#####o.",
        "..o###o..",
        "...ooo..."]

ICONS = {
    "WIDE": ["#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####"],
    "RAPID": ["..##", ".##.", "####", ".##.", "##.."],
    "SHIELD": ["#####", "#####", "#####", ".###.", "..#.."],
    "PURPLE": [".###.", "#.#.#", "##.##", "#.#.#", ".###."],
}


def lerp(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# ------------------------------------------------------------------ widgets
class Button:
    def __init__(self, rect, label, action, color=PURPLE):
        self.rect, self.label, self.action, self.color = pygame.Rect(rect), label, action, color

    def draw(self, g, active=False):
        c, r = g.canvas, self.rect
        hover = r.collidepoint(g.mouse)
        fill = self.color if active else lerp(INK, self.color, 0.35 if hover else 0.12)
        c.fill(INK, r.move(1, 1))
        c.fill(fill, r)
        pygame.draw.rect(c, self.color if not active else WHITE, r, 1)
        g.font.draw(c, self.label, r.center, INK if active else WHITE, anchor="center", shadow=not active)


def pixel_box(c, rect, color, title=None, font=None):
    c.fill(INK, rect)
    pygame.draw.rect(c, color, rect, 1)
    pygame.draw.rect(c, lerp(INK, color, 0.35), rect.inflate(-4, -4), 1)
    for x, y in (rect.topleft, (rect.right - 1, rect.top), (rect.left, rect.bottom - 1),
                 (rect.right - 1, rect.bottom - 1)):
        c.set_at((x, y), VOID)
    if title:
        t = font.draw(c, title, (rect.x + 8, rect.y - 3), color)
        c.fill(INK, t.inflate(4, 0))
        font.draw(c, title, (rect.x + 8, rect.y - 3), color)


# --------------------------------------------------------------- the scene
class Scene:
    """Draws one World (field, ship, bombs, power-ups, effects) and runs its steps."""

    def __init__(self, game, runner):
        self.g, self.runner = game, runner
        self.beams, self.parts, self.rings, self.popups = [], [], [], []
        self.acc = 0.0

    @property
    def world(self):
        return self.runner.world

    def px(self, col, row):
        return self.g.fx + col * CELL + CELL // 2, int(FY + row * CELL + CELL // 2)

    def run(self, speed, greedy, on_end):
        self.acc += speed
        visual = speed <= 4
        while self.acc >= 1:
            self.acc -= 1
            res = self.runner.step(greedy)
            if visual:
                self.consume()
            self.world.events.clear()
            if res:
                on_end(res)

    def consume(self):
        w = self.world
        beams = [ev for ev in w.events if ev[0] == "beam"]
        if beams and all(ev[2] is None for ev in beams):        # the whole shot missed
            gx, gy = self.px(w.col, w.ground)
            self.popup(gx, gy - 14, "-0.3", RED_L)
        for ev in w.events:
            kind, col = ev[0], ev[1]
            gx, gy = self.px(col, w.ground)
            if kind == "beam":
                row = ev[2]
                x, y = self.px(col, row) if row is not None else (self.px(col, 0)[0], FY - 3)
                color = BLUE if "WIDE" in w.active else GOLD if "RAPID" in w.active else RED
                self.beams.append([x, y, color, 8])
                if row is not None:
                    self.burst(x, y, 6, [color, WHITE, PURPLE_L], 1.6)
                    self.popup(x, y - 4, "+1", GREEN)
            elif kind == "boom":
                self.burst(gx, gy, 30, [RED, ORANGE, GOLD, WHITE], 3)
                self.rings.append([gx, gy, 4, RED, 18])
                self.popup(gx, gy - 16, "-8 BOMB!", RED)
            elif kind == "shield":
                self.rings.append([gx, gy, 6, GREEN, 18])
                self.popup(gx, gy - 16, "BLOCKED", GREEN)
            elif kind == "fizzle":
                self.burst(gx, gy + 4, 5, [GREY, RED], 1.2)
            elif kind == "power":
                color = POWER_STYLE[ev[2]][0]
                self.rings.append([gx, gy, 4, color, 20])
                self.popup(gx, gy - 16, "+5 " + ev[2], color)
            elif kind == "purple":
                x, y = self.px(col, ev[2])
                self.rings += [[x, y, 4, PURPLE, 30], [x, y, 12, PURPLE_L, 30]]
                self.burst(x, y, 60, [PURPLE, PURPLE_L, WHITE], 3.5)

    def burst(self, x, y, n, colors, speed):
        for _ in range(n):
            a, s = random.uniform(0, math.tau), random.uniform(0.3, speed)
            self.parts.append([x, y, math.cos(a) * s, math.sin(a) * s, random.randint(12, 30), random.choice(colors)])

    def popup(self, x, y, text, color):
        self.popups.append([x, y, text, color, 40])

    def tick(self):
        for b in self.beams:
            b[3] -= 1
        self.beams = [b for b in self.beams if b[3] > 0]
        for p in self.parts:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += 0.05
            p[4] -= 1
        self.parts = [p for p in self.parts if p[4] > 0]
        for r in self.rings:
            r[2] += 1.5
            r[4] -= 1
        self.rings = [r for r in self.rings if r[4] > 0]
        for p in self.popups:
            p[1] -= 0.4
            p[4] -= 1
        self.popups = [p for p in self.popups if p[4] > 0]
        if len(self.popups) > 12:
            self.popups = self.popups[-12:]

    # ---------------------------------------------------------- drawing
    def draw(self, show_ship=True):
        g, c, w = self.g, self.g.canvas, self.world
        t = g.t
        fx, fw = g.fx, w.cols * CELL
        gy = self.px(0, w.ground)[1]
        field = pygame.Rect(fx - 4, FY - 4, fw + 8, gy + 14 - FY)
        c.fill(INK, field)
        for col in range(w.cols):                         # columns
            if col % 2:
                c.fill((14, 12, 34), (fx + col * CELL, FY - 3, CELL, gy + 10 - FY))
        c.fill((20, 40, 70), (fx + w.col * CELL, FY - 3, CELL, gy + 10 - FY))   # ship's column
        pygame.draw.rect(c, PURPLE_D, field, 1)

        for r in range(w.rows):                           # blocks with a pixel bevel
            base = lerp(BLOCK_TOP, BLOCK_BOT, r / w.rows)
            hi, lo = lerp(base, WHITE, 0.6), lerp(base, PURPLE_D, 0.45)
            y = FY + r * CELL
            row = w.grid[r]
            for col in range(w.cols):
                if row[col]:
                    x = fx + col * CELL
                    c.fill(base, (x, y, CELL - 1, CELL - 1))
                    c.fill(hi, (x, y, CELL - 1, 1))
                    c.fill(lo, (x, y + CELL - 2, CELL - 1, 1))

        for pc, pr, kind in w.powerups:                   # landing guide for power-ups
            color = POWER_STYLE[kind][0]
            x, y = self.px(pc, pr)
            for yy in range(y + 8, gy - 6, 4):
                c.set_at((x, yy), lerp(INK, color, 0.6))

        for bc, br in w.bombs:                            # danger lane under bombs
            if br >= w.ground - env.DANGER_ROWS:
                x, y = self.px(bc, br)
                lane = pygame.Surface((CELL, gy + 6 - y), pygame.SRCALPHA)
                lane.fill((255, 50, 80, 70 if (t // 6) % 2 else 40))
                c.blit(lane, (fx + bc * CELL, y))

        for x, top, color, life in self.beams:
            a = life / 8
            pygame.draw.line(c, lerp(INK, color, a), (x, gy - 6), (x, top), 3)
            pygame.draw.line(c, lerp(INK, WHITE, a), (x, gy - 6), (x, top), 1)

        for bc, br in w.bombs:                            # bombs
            x, y = self.px(bc, br)
            danger = br >= w.ground - env.DANGER_ROWS
            flash = danger and (t // 5) % 2
            body = WHITE if flash else RED
            pal = {"#": body, "h": RED_L if not flash else RED, "s": (150, 110, 70), "o": (70, 8, 24),
                   "w": INK if flash else WHITE, "f": GOLD if (t // 3) % 2 else ORANGE}
            c.blit(sprite(BOMB, pal), (x - 4, y - 6))
            if danger:
                g.font.draw(c, "!", (x + 7, y - 8), RED if (t // 5) % 2 else WHITE)

        for pc, pr, kind in w.powerups:                   # power-up capsules
            x, y = self.px(pc, pr)
            color = POWER_STYLE[kind][0]
            bob = int(math.sin(t * 0.15 + pc) * 1.5)
            box = pygame.Rect(x - 5, y - 5 + bob, 11, 11)
            glow = (t // 8) % 2
            c.fill(lerp(INK, color, 0.25 + 0.15 * glow), box.inflate(4, 4))
            c.fill(INK, box)
            pygame.draw.rect(c, color, box, 1)
            icon = ICONS[kind]
            c.blit(sprite(icon, {"#": color}), (x - len(icon[0]) // 2, y - 2 + bob))

        for x, y, rad, color, life in self.rings:
            pygame.draw.circle(c, lerp(INK, color, life / 18), (int(x), int(y)), int(rad), 1)
        for x, y, _, _, life, color in self.parts:
            c.set_at((int(x), int(y)), lerp(INK, color, life / 14)) if 0 <= x < W and 0 <= y < H else None

        if show_ship:
            self.draw_ship(*self.px(w.col, w.ground))

        # column ruler
        ry = gy + 8
        for col in range(w.cols):
            x = fx + col * CELL + CELL // 2
            color = DARK
            if any(b[0] == col and b[1] >= w.ground - env.DANGER_ROWS for b in w.bombs):
                color = RED
            elif any(p[0] == col for p in w.powerups):
                color = POWER_STYLE[[p for p in w.powerups if p[0] == col][0][2]][0]
            if col == w.col:
                color = BLUE_L
            c.fill(color, (x - 1, ry, 3, 3 if col % 5 else 4))

        for x, y, text, color, life in self.popups:
            if life > 8 or (life // 2) % 2:
                g.font.draw(c, text, (x, y), color, anchor="center")

    def draw_ship(self, x, y, scale=1):
        g, c, w, t = self.g, self.g.canvas, self.world, self.g.t
        img = sprite(SHIP, SHIP_PAL)
        if w.stun and (t // 4) % 2:
            img = sprite(SHIP, {"w": GREY, "c": RED, "p": RED})
        flame = [GOLD, ORANGE, BLUE_L][(t // 3) % 3]
        if scale > 1:
            img = pygame.transform.scale(img, (img.get_width() * scale, img.get_height() * scale))
        c.blit(img, (x - img.get_width() // 2, y - img.get_height() // 2))
        for fxp in (-3, 3):
            c.fill(flame, (x + fxp * scale - scale // 2, y + 5 * scale, scale, (2 + (t // 3) % 2) * scale))
        if "SHIELD" in w.active:
            pygame.draw.circle(c, GREEN if (t // 6) % 2 else lerp(INK, GREEN, 0.6), (x, y), 10 * scale, 1)


# ----------------------------------------------------------- explanation
PAGES = [
    ("AGENT", "THE SPACESHIP",
     "THE AGENT IS THE SPACESHIP: THE LEARNER AND THE DECISION MAKER. EVERY STEP IT LOOKS AT "
     "THE SITUATION AND PICKS ONE ACTION. AT THE START IT KNOWS NOTHING. IT ONLY GETS BETTER "
     "FROM THE REWARDS IT RECEIVES."),
    ("ENVIRONMENT", "THE WORLD AROUND IT",
     "EVERYTHING THE SHIP INTERACTS WITH BUT CANNOT CONTROL: THE PICTURE MADE OF 538 BLOCKS IN "
     "38 COLUMNS, THE BOMBS THAT DROP TOWARD IT AND THE POWER-UPS. THE SHIP ACTS, AND THE "
     "WORLD ANSWERS WITH A NEW SITUATION AND A REWARD."),
    ("STATE", "WHAT THE SHIP SEES",
     "A SHORT SUMMARY OF THE SITUATION: | - BLOCKS ABOVE ME? NEXT TO ME? | - WHERE ARE THE "
     "NEAREST BLOCKS? | - IS A BOMB COMING DOWN ON ME OR ON MY NEIGHBOURS? | - IS THERE A "
     "POWER-UP I MUST CATCH NOW? | SIMILAR SITUATIONS SHARE WHAT WAS LEARNED."),
    ("ACTIONS", "WHAT THE SHIP CAN DO",
     "EVERY STEP: MOVE LEFT, MOVE RIGHT, SHOOT OR WAIT. THE POLICY IS EPSILON-GREEDY: MOST OF "
     "THE TIME IT PICKS THE ACTION WITH THE BEST Q-VALUE, SOMETIMES A RANDOM ONE TO EXPLORE. "
     "EPSILON STARTS AT 1 (ALL RANDOM) AND SHRINKS TO 0.03."),
    ("REWARDS", "THE FEEDBACK",
     "+1 PER BLOCK DESTROYED | -0.3 SHOT INTO AN EMPTY COLUMN | -0.05 EVERY STEP (HURRY!) | "
     "-8 HIT BY A BOMB (AND STUNNED) | +5 POWER-UP CAUGHT | +20 PICTURE CLEARED | +-0.5 "
     "MOVING TOWARD / AWAY FROM A POWER-UP | GOAL: THE MOST REWARD = CLEAR FAST, NO BOMBS."),
    ("LEARNING", "SARSA",
     "AFTER EVERY STEP THE SHIP UPDATES THE SCORE OF THE MOVE IT JUST MADE: | Q(S,A) <- Q(S,A) "
     "+ ALPHA [R + GAMMA Q(S',A') - Q(S,A)] | ALPHA = 0.1   GAMMA = 0.9 | ALL Q START AT 12 "
     "(OPTIMISTIC) SO EVERY MOVE GETS TRIED. OVER MANY ROUNDS THE BEST MOVES GET THE "
     "HIGHEST SCORES."),
]


# fixed states shown in the Q-table:  (above, left, right, dir, dist, bomb_here, bomb_side)
KEY_STATES = [
    ("ABOVE", (1, 1, 1, 0, 0, 0, 0)),
    ("BLK <", (0, 1, 0, 0, 0, 0, 0)),
    ("BLK >", (0, 0, 1, 0, 0, 0, 0)),
    ("BOMB!", (1, 1, 1, 0, 0, 2, 0)),
    ("PWR <", (CHASE, -1, 0, 0)),
    ("PWR >", (CHASE, 1, 0, 0)),
]


# -------------------------------------------------------------------- game
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Void Shooter - SARSA")
        self.canvas = pygame.Surface((W, H))
        self.fullscreen = True
        self.set_display()
        self.clock = pygame.time.Clock()
        self.font = PixelFont()
        self.t = 0
        self.mouse = (-1, -1)

        self.runner = env.Runner(env.SarsaAgent.load())
        w = self.runner.world
        self.fx = (W - w.cols * CELL) // 2
        self.main = Scene(self, self.runner)
        self.demo = Scene(self, env.Runner(self.runner.agent, env.World()))
        self.speed, self.greedy = 0, False
        self.banner = None
        self.view, self.page = "menu", 0
        self.stars = [(random.randrange(W), random.randrange(H), random.random()) for _ in range(140)]
        self.build_buttons()

    # ---------------------------------------------------------- display
    def set_display(self):
        self.scale, self.offset = 1, (0, 0)
        if self.fullscreen:
            self.display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.display = pygame.display.set_mode((W * 2, H * 2))

    def present(self):
        dw, dh = self.display.get_size()
        s = min(dw / W, dh / H)
        s = int(s) if s >= 1 else s                      # whole-pixel scaling when possible
        self.scale = s
        size = (int(W * s), int(H * s))
        self.offset = ((dw - size[0]) // 2, (dh - size[1]) // 2)
        self.display.fill(VOID)
        self.display.blit(pygame.transform.scale(self.canvas, size), self.offset)
        pygame.display.flip()

    def to_canvas(self, pos):
        return ((pos[0] - self.offset[0]) / self.scale, (pos[1] - self.offset[1]) / self.scale)

    # ---------------------------------------------------------- buttons
    def build_buttons(self):
        y = H - 22
        self.game_buttons = [
            Button((self.fx - 2, y, 16, 15), "-", "slower", GOLD),
            Button((self.fx + 16, y, 40, 15), "", "none", GOLD),
            Button((self.fx + 58, y, 16, 15), "+", "faster", GOLD),
            Button((self.fx + 80, y, 70, 15), "", "mode", GREEN),
            Button((self.fx + 154, y, 48, 15), "EXPLAIN", "explain", PURPLE),
            Button((self.fx + 206, y, 38, 15), "RESET", "reset_ask", RED),
            Button((self.fx + 246, y, 28, 15), "MENU", "menu", GREY),
        ]
        self.reset_armed = 0
        cx, bw = W // 2, 150
        self.menu_buttons = [
            Button((cx - bw // 2, 170, bw, 18), "START", "start", BLUE),
            Button((cx - bw // 2, 194, bw, 18), "WATCH BEST PLAY", "best", GREEN),
            Button((cx - bw // 2, 218, bw, 18), "EXPLANATION", "explain", PURPLE),
            Button((cx - bw // 2, 242, bw, 18), "RESET AI BRAIN", "reset", RED),
            Button((cx - bw // 2, 266, bw, 18), "QUIT", "quit", GREY),
        ]
        self.tab_buttons = [Button((12, 60 + i * 22, self.fx - 24, 16), name, f"page{i}", PURPLE)
                            for i, (name, _, _) in enumerate(PAGES)]
        self.explain_buttons = [
            Button((self.fx - 2, y, 60, 15), "< BACK", "prev", PURPLE),
            Button((self.fx + 64, y, 60, 15), "NEXT >", "next", PURPLE),
            Button((self.fx + 150, y, 120, 15), "PLAY THE GAME", "start", BLUE),
        ]

    def buttons(self):
        if self.view == "menu":
            return self.menu_buttons
        if self.view == "explain":
            return self.tab_buttons + self.explain_buttons
        return self.game_buttons

    def do(self, action):
        if action == "start":
            self.view, self.greedy = "game", False
            self.runner.new_episode()
        elif action == "best":
            self.view, self.greedy = "game", True
            self.runner.new_episode()
        elif action == "explain":
            self.view = "explain"
            self.demo.runner.new_episode()
        elif action == "menu":
            self.runner.agent.save()
            self.view = "menu"
        elif action == "reset":
            agent = env.SarsaAgent()
            agent.save()
            self.runner.agent = self.demo.runner.agent = agent
            self.runner.new_episode()
        elif action == "reset_ask":                     # click twice to confirm
            if self.reset_armed:
                self.reset_armed = 0
                self.do("reset")
                self.banner = (["BRAIN RESET", "THE AI KNOWS NOTHING AGAIN"], 150)
            else:
                self.reset_armed = 150
        elif action == "quit":
            self.runner.agent.save()
            return False
        elif action == "slower":
            self.speed = max(0, self.speed - 1)
        elif action == "faster":
            self.speed = min(len(SPEEDS) - 1, self.speed + 1)
        elif action == "mode":
            self.greedy = not self.greedy
        elif action == "prev":
            self.page = (self.page - 1) % len(PAGES)
            self.demo.runner.new_episode()
        elif action == "next":
            self.page = (self.page + 1) % len(PAGES)
            self.demo.runner.new_episode()
        elif action.startswith("page"):
            self.page = int(action[4:])
            self.demo.runner.new_episode()
        return True

    # ----------------------------------------------------------- update
    def end_main(self, res):
        w, ag = self.runner.world, self.runner.agent
        secs = w.steps / env.STEPS_PER_SECOND
        self.banner = ([f"CLEARED IN {secs:.1f}S" if res == "cleared" else "TIME OUT",
                        f"BOMBS HIT {w.bombs_hit}   POWER-UPS {w.powers_caught}"], 150)
        if ag.episodes % 5 == 0:
            ag.save()
        self.runner.new_episode()

    def update(self):
        if self.view == "game":
            self.main.run(SPEEDS[self.speed], self.greedy, self.end_main)
            self.main.tick()
        elif self.view == "explain" and self.page in (1, 2, 4, 5):
            self.demo.run(0.25, True, lambda res: self.demo.runner.new_episode())
            self.demo.tick()
        if self.banner:
            self.banner = (self.banner[0], self.banner[1] - 1) if self.banner[1] > 1 else None
        self.reset_armed = max(0, self.reset_armed - 1)

    # ------------------------------------------------------------- draw
    def draw_bg(self):
        c = self.canvas
        for y in range(0, H, 4):
            c.fill(lerp(VOID_2, VOID, abs(y - H / 2) / (H / 2)), (0, y, W, 4))
        for x, y, k in self.stars:
            if (self.t // 20 + int(k * 9)) % 7:
                c.set_at((x, y), lerp(VOID_2, WHITE, 0.3 + 0.6 * k))
        cx, cy = W // 2, FY + 120
        for i in range(4):
            rad = int((self.t * 0.25 + i * 60) % 240) + 20
            pygame.draw.circle(c, lerp(VOID, PURPLE_D, 1 - rad / 260), (cx, cy), rad, 1)

    def draw_header(self, sub):
        f = self.font
        f.draw(self.canvas, "VOID SHOOTER", (W // 2, 6), WHITE, 2, "midtop")
        f.draw(self.canvas, sub, (W // 2, 23), GREY, 1, "midtop")

    def draw_run_panel(self):
        c, f, w, ag = self.canvas, self.font, self.runner.world, self.runner.agent
        rect = pygame.Rect(6, FY, self.fx - 16, H - FY - 28)
        pixel_box(c, rect, BLUE, "RUN", f)
        x, y = rect.x + 8, rect.y + 8
        f.draw(c, f"EPISODE {ag.episodes + 1}", (x, y), BLUE_L)
        y += 11
        f.draw(c, f"{w.steps / env.STEPS_PER_SECOND:.1f}S", (x, y), WHITE, 3)
        y += 26
        f.draw(c, f"BEST  {ag.best:.1f}S" if ag.best else "BEST  -", (x, y), GOLD)
        y += 12
        f.draw(c, f"BLOCKS {w.remaining}/{w.total}", (x, y))
        y += 9
        bw = rect.w - 16
        c.fill(DARK, (x, y, bw, 4))
        c.fill(BLUE, (x, y, int(bw * (1 - w.remaining / w.total)), 4))
        y += 9
        f.draw(c, f"BOMBS HIT {w.bombs_hit}", (x, y), RED_L)
        f.draw(c, f"DODGED {w.dodged}", (x + 84, y), GREY)
        y += 10
        f.draw(c, f"POWER-UPS {w.powers_caught}", (x, y), GREEN)
        y += 14
        f.draw(c, "CLEAR TIME PER EPISODE", (x, y), GREY)
        y += 9
        chart = pygame.Rect(x, y, bw, 46)
        c.fill((8, 6, 20), chart)
        pygame.draw.rect(c, DARK, chart, 1)
        pts = [t for t in ag.times[-150:] if t]
        if len(pts) > 1:
            hi, lo = max(pts), min(pts)
            span = max(1e-6, hi - lo)
            step = (chart.w - 4) / (len(pts) - 1)
            poly = [(chart.x + 2 + i * step, chart.y + 2 + (1 - (t - lo) / span) * (chart.h - 4))
                    for i, t in enumerate(pts)]
            pygame.draw.lines(c, BLUE, False, poly, 1)
            f.draw(c, f"{hi:.0f}S", (chart.x + 2, chart.y + 2), GREY, shadow=False)
            f.draw(c, f"{lo:.0f}S", (chart.x + 2, chart.bottom - 9), GREY, shadow=False)
            f.draw(c, "V FASTER", (chart.right - 2, chart.y + 2), GREY, anchor="topright", shadow=False)
        y += 54
        f.draw(c, "REWARDS", (x, y), BLUE_L)
        y += 10
        for text, col in [("+1   BLOCK", GREEN), ("-0.3 EMPTY SHOT", RED_L), ("-0.05 EACH STEP", RED_L),
                          ("-8   BOMB HIT", RED), ("+5   POWER-UP", GREEN), ("+20  CLEARED", GREEN)]:
            f.draw(c, text, (x, y), col)
            y += 9
        y += 6
        mode = "BEST PLAY (NO EXPLORING)" if self.greedy else "LEARNING (EXPLORING)"
        f.draw(c, mode, (x, y), GREEN if self.greedy else GOLD)

    def draw_ai_panel(self, runner, compact=False):
        c, f, w, ag = self.canvas, self.font, runner.world, runner.agent
        x0 = self.fx + w.cols * CELL + 10
        rect = pygame.Rect(x0, FY, W - x0 - 6, H - FY - 28)
        pixel_box(c, rect, RED, "AI BRAIN - SARSA", f)
        x, y = rect.x + 8, rect.y + 8
        f.draw(c, f"STEPS LEARNED {ag.steps}", (x, y), GREY)
        y += 14
        s = w.state()
        f.draw(c, "STATE (WHAT IT SEES)", (x, y), RED_L)
        y += 10
        for label, val, col in self.describe(s):
            f.draw(c, label, (x, y), GREY)
            f.draw(c, val, (x + 54, y), col)
            y += 9
        y += 6
        f.draw(c, "Q(S,A) = HOW GOOD EACH MOVE IS", (x, y), RED_L)
        y += 10
        qs = [ag.Q[(s, a)] for a in ACTIONS]
        lo, hi = min(qs + [0]), max(qs + [1e-6])
        best = max(range(len(qs)), key=lambda i: qs[i])
        for a, q in zip(ACTIONS, qs):
            f.draw(c, ACTION_NAMES[a], (x, y), GOLD if a == best else WHITE)
            bx, bwid = x + 36, rect.w - 84
            c.fill(DARK, (bx, y + 1, bwid, 5))
            c.fill(GOLD if a == best else RED, (bx, y + 1, int(bwid * (q - lo) / (hi - lo + 1e-6)), 5))
            f.draw(c, f"{q:+.1f}", (rect.right - 8, y), WHITE, anchor="topright")
            y += 9
        if runner.last:
            r = runner.last[2]
            col = GREEN if r > 0.2 else RED_L if r < -0.2 else GREY
            f.draw(c, f"DID {ACTION_NAMES[runner.last[1]]}  GOT {r:+.2f}", (x, y + 2), col)
        y += 16
        if compact:
            return
        y = self.draw_q_table(ag, x, y)
        f.draw(c, "POWERS", (x, y), RED_L)
        y += 10
        for kind, (color, name) in POWER_STYLE.items():
            on = kind in w.active
            box = pygame.Rect(x, y, 9, 9)
            c.fill(color if on else DARK, box)
            c.blit(sprite(ICONS[kind], {"#": INK if on else GREY}), (x + 2, y + 2))
            f.draw(c, name, (x + 13, y + 1), WHITE if on else GREY)
            if on and kind != "SHIELD":
                c.fill(color, (x + 13, y + 9, int((rect.w - 30) * w.active[kind] / env.POWER_STEPS), 1))
            y += 12

    def draw_q_table(self, ag, x, y):
        """Fixed key states and their Q-values; the best action per row is gold."""
        c, f = self.canvas, self.font
        f.draw(c, "Q-TABLE (KEY STATES)", (x, y), RED_L)
        y += 10
        cols = [x + 62, x + 91, x + 120, x + 149]            # right edges of L R S W
        f.draw(c, "STATE", (x, y), GREY)
        for cx, name in zip(cols, "LRSW"):
            f.draw(c, name, (cx, y), GREY, anchor="topright")
        y += 9
        for label, s in KEY_STATES:
            qs = [ag.Q[(s, a)] for a in ACTIONS]
            best = max(range(len(qs)), key=lambda i: qs[i])
            f.draw(c, label, (x, y), WHITE)
            for i, (cx, q) in enumerate(zip(cols, qs)):
                f.draw(c, f"{q:.1f}", (cx, y), GOLD if i == best else GREY, anchor="topright")
            y += 9
        return y + 8

    @staticmethod
    def describe(s):
        if s[0] == CHASE:
            _, pdir, here, side = s
            blocks = ("-", GREY)
            power = ({-1: "CHASE LEFT!", 0: "UNDER IT - STAY", 1: "CHASE RIGHT!"}[pdir], GREEN)
        else:
            above, lh, rh, nd, dist, here, side = s
            if above:
                blocks = ("ABOVE ME", WHITE)
            elif lh or rh:
                blocks = ("NEXT TO ME " + ("<" if lh else ">"), WHITE)
            else:
                blocks = (f"{'LEFT' if nd < 0 else 'RIGHT'} {['NEAR', 'MID', 'FAR'][dist]}", WHITE)
            power = ("NONE TO CATCH", GREY)
        bomb = {0: ("NONE", GREY), 1: ("FALLING ON ME", ORANGE), 2: ("MOVE NOW!", RED)}[here]
        side_txt = {0: "", -1: " L", 1: " R", 2: " L+R"}[side]
        return [("BLOCKS", *blocks), ("BOMB", bomb[0] + side_txt, bomb[1]),
                ("POWER", *power)]

    def draw_buttons(self, buttons, active=()):
        for b in buttons:
            b.draw(self, b.action in active)

    def draw_banner(self):
        if self.banner and SPEEDS[self.speed] <= 4:
            lines, life = self.banner
            cy = FY + 110
            box = pygame.Rect(0, 0, 250, 40)
            box.center = (W // 2, cy)
            pixel_box(self.canvas, box, PURPLE)
            self.font.draw(self.canvas, lines[0], (W // 2, cy - 12), WHITE, 2, "midtop")
            self.font.draw(self.canvas, lines[1], (W // 2, cy + 6), GREY, 1, "midtop")

    def draw_game(self):
        self.draw_bg()
        self.draw_header("THE AI LEARNS TO CLEAR THE PICTURE AS FAST AS IT CAN")
        self.main.draw()
        self.draw_banner()
        self.draw_run_panel()
        self.draw_ai_panel(self.runner)
        self.game_buttons[1].label = SPEED_NAMES[self.speed]
        self.game_buttons[3].label = "BEST PLAY" if self.greedy else "LEARNING"
        self.game_buttons[5].label = "SURE?" if self.reset_armed else "RESET"
        active = (("mode",) if self.greedy else ()) + (("reset_ask",) if self.reset_armed else ())
        self.draw_buttons(self.game_buttons, active)

    def draw_menu(self):
        c, f = self.canvas, self.font
        self.draw_bg()
        self.main.draw(show_ship=False)
        dim = pygame.Surface((W, H), pygame.SRCALPHA)
        dim.fill((6, 5, 16, 215))
        c.blit(dim, (0, 0))
        f.draw(c, "VOID SHOOTER", (W // 2, 40), WHITE, 5, "midtop")
        f.draw(c, "AN AI THAT LEARNS BY REINFORCEMENT (SARSA)", (W // 2, 86), PURPLE_L, 1, "midtop")
        f.draw(c, "CLEAR THE PICTURE FAST - DODGE BOMBS - CATCH POWER-UPS", (W // 2, 98), GREY, 1, "midtop")
        x0 = W // 2 - 150
        for i, (kind, (color, name)) in enumerate(POWER_STYLE.items()):
            x = x0 + i * 78
            box = pygame.Rect(x, 120, 11, 11)
            c.fill(INK, box)
            pygame.draw.rect(c, color, box, 1)
            c.blit(sprite(ICONS[kind], {"#": color}), (x + 6 - len(ICONS[kind][0]) // 2, 123))
            f.draw(c, name, (x + 15, 122), color)
        c.blit(sprite(BOMB, {"#": RED, "h": RED_L, "s": (150, 110, 70), "o": (70, 8, 24), "w": WHITE,
                             "f": GOLD}), (W // 2 - 62, 137))
        f.draw(c, "BOMB = -8  DODGE IT!", (W // 2 - 50, 142), RED_L)
        self.draw_buttons(self.menu_buttons)
        ag = self.runner.agent
        info = "FRESH BRAIN: KNOWS NOTHING" if ag.steps == 0 else \
            f"EXPERIENCE: {ag.episodes} EPISODES  BEST {ag.best or 0:.1f}S"
        f.draw(c, info, (W // 2, 296), GREY, 1, "midtop")
        f.draw(c, "F: FULL SCREEN   ESC: QUIT", (W // 2, 340), DARK, 1, "midtop")

    def draw_explain(self):
        c, f = self.canvas, self.font
        self.draw_bg()
        name, sub, text = PAGES[self.page]
        self.draw_header(f"EXPLANATION {self.page + 1}/{len(PAGES)}: {name}")
        # left: tabs
        rect = pygame.Rect(6, FY, self.fx - 16, H - FY - 28)
        pixel_box(c, rect, PURPLE, "PARTS", f)
        for i, b in enumerate(self.tab_buttons):
            b.draw(self, i == self.page)
        f.draw(c, "CLICK A PART OR", (rect.x + 8, rect.bottom - 30), GREY)
        f.draw(c, "USE < BACK / NEXT >", (rect.x + 8, rect.bottom - 20), GREY)
        # middle: animation
        getattr(self, f"anim_{name.lower()}")()
        # right: text
        x0 = self.fx + self.demo.world.cols * CELL + 10
        box = pygame.Rect(x0, FY, W - x0 - 6, H - FY - 28)
        pixel_box(c, box, GOLD, name, f)
        x, y = box.x + 8, box.y + 8
        f.draw(c, sub, (x, y), GOLD, 1)
        y += 14
        for line in PixelFont.wrap(text, (box.w - 16) // 6):
            f.draw(c, line, (x, y), WHITE)
            y += 10
        if name in ("STATE", "LEARNING"):
            y += 6
            s = self.demo.world.state()
            if name == "STATE":
                f.draw(c, "LIVE STATE:", (x, y), GOLD)
                y += 10
                for label, val, col in self.describe(s):
                    f.draw(c, label, (x, y), GREY)
                    f.draw(c, val, (x + 54, y), col)
                    y += 9
            else:
                ag = self.demo.runner.agent
                qs = [ag.Q[(s, a)] for a in ACTIONS]
                best = max(range(4), key=lambda i: qs[i])
                f.draw(c, "LIVE Q(S,A) - IT PICKS THE TOP ONE:", (x, y), GOLD)
                y += 10
                for a, q in zip(ACTIONS, qs):
                    f.draw(c, f"{ACTION_NAMES[a]:<6}{q:+.1f}", (x, y), GOLD if a == best else WHITE)
                    y += 9
        self.draw_buttons(self.explain_buttons)

    # explanation animations ------------------------------------------
    def frame(self, rect, color):
        if (self.t // 10) % 2:
            pygame.draw.rect(self.canvas, color, rect.inflate(4, 4), 1)
        pygame.draw.rect(self.canvas, color, rect, 1)

    def label(self, text, pos, color=GOLD):
        r = self.font.surf(text, color).get_rect(center=pos).inflate(6, 4)
        r.clamp_ip(pygame.Rect(self.fx - 2, FY - 2, self.demo.world.cols * CELL + 4, H))
        self.canvas.fill(INK, r)
        pygame.draw.rect(self.canvas, color, r, 1)
        self.font.draw(self.canvas, text, r.center, color, anchor="center", shadow=False)

    def empty_field(self):
        w = self.demo.world
        gy = self.demo.px(0, w.ground)[1]
        field = pygame.Rect(self.fx - 4, FY - 4, w.cols * CELL + 8, gy + 14 - FY)
        self.canvas.fill(INK, field)
        for col in range(1, w.cols, 2):
            self.canvas.fill((14, 12, 34), (self.fx + col * CELL, FY - 3, CELL, gy + 10 - FY))
        pygame.draw.rect(self.canvas, PURPLE_D, field, 1)
        return field, gy

    def anim_agent(self):
        field, gy = self.empty_field()
        cx = field.centerx
        bob = int(math.sin(self.t * 0.08) * 4)
        self.demo.draw_ship(cx, 190 + bob, scale=4)
        self.frame(pygame.Rect(cx - 32, 162 + bob, 64, 56), GOLD)
        thought = ["<", ">", "SHOOT", "WAIT", "?"][(self.t // 40) % 5]
        bubble = pygame.Rect(0, 0, 60, 22)
        bubble.midbottom = (cx + 46, 140 + bob)
        self.canvas.fill(WHITE, bubble)
        pygame.draw.rect(self.canvas, INK, bubble, 1)
        for i, (dx, dy, s) in enumerate([(20, 6, 4), (26, 12, 3)]):
            self.canvas.fill(WHITE, (cx + dx, 140 + bob + dy, s, s))
        self.font.draw(self.canvas, thought, bubble.center, INK, 2, "center", shadow=False)
        self.label("THE SPACESHIP = THE AGENT", (cx, 60))
        self.label("IT DECIDES EVERY STEP", (cx, 260), WHITE)

    def anim_environment(self):
        d = self.demo
        d.draw()
        w = d.world
        field = pygame.Rect(self.fx - 4, FY - 4, w.cols * CELL + 8, d.px(0, w.ground)[1] + 14 - FY)
        self.frame(field, GOLD)
        self.label("BLOCKS (THE PICTURE)", (field.centerx, FY + 4))
        if w.bombs:
            bc, br = w.bombs[-1]
            x, y = d.px(bc, br)
            self.label("BOMB", (x + 22, y - 8), RED)
        if w.powerups:
            pc, pr, kind = w.powerups[-1]
            x, y = d.px(pc, pr)
            self.label("POWER-UP", (x + 30, y), POWER_STYLE[kind][0])

    def anim_state(self):
        d = self.demo
        d.draw()
        w = d.world
        gy = d.px(0, w.ground)[1]
        band = pygame.Surface((w.cols * CELL, int(env.DANGER_ROWS * CELL)), pygame.SRCALPHA)
        band.fill((255, 60, 90, 30))
        self.canvas.blit(band, (self.fx, gy - env.DANGER_ROWS * CELL))
        for dc, color in ((-1, BLUE_L), (0, GOLD), (1, BLUE_L)):
            col = w.col + dc
            if 0 <= col < w.cols:
                pygame.draw.rect(self.canvas, color, (self.fx + col * CELL, FY - 3, CELL, gy + 10 - FY), 1)
        self.label("MY COLUMN + NEIGHBOURS", (d.px(w.col, 0)[0], FY + 2))
        self.label("BOMB DANGER ZONE", (self.fx + w.cols * CELL // 2, gy - env.DANGER_ROWS * CELL - 6), RED)

    def anim_actions(self):
        field, gy = self.empty_field()
        phase, k = (self.t // 60) % 4, (self.t % 60) / 60
        cx = field.centerx
        x = cx + int({LEFT: -3 * CELL * k, RIGHT: 3 * CELL * k}.get(phase, 0))
        sy = 230
        if phase == SHOOT and (self.t % 20) < 8:
            pygame.draw.line(self.canvas, RED, (x, sy - 6), (x, FY + 70), 3)
            pygame.draw.line(self.canvas, WHITE, (x, sy - 6), (x, FY + 70), 1)
        self.demo.draw_ship(x, sy + (int(math.sin(self.t * 0.3) * 2) if phase == WAIT else 0), scale=2)
        for i, name in enumerate(ACTION_NAMES):
            box = pygame.Rect(0, 0, 54, 30)
            box.center = (field.x + 34 + i * 62, FY + 40)
            on = i == phase
            self.canvas.fill(GOLD if on else INK, box)
            pygame.draw.rect(self.canvas, GOLD if on else GREY, box, 1)
            sym = ["<", ">", "^", "="][i]  # noqa
            self.font.draw(self.canvas, sym, (box.centerx, box.y + 4), INK if on else WHITE, 2, "midtop", shadow=False)
            self.font.draw(self.canvas, name, (box.centerx, box.bottom + 4), GOLD if on else GREY, 1, "midtop")

    def anim_rewards(self):
        self.demo.draw()
        self.label("WATCH THE REWARDS POP UP", (self.fx + self.demo.world.cols * CELL // 2, FY + 2))

    def anim_learning(self):
        self.demo.draw()
        self.label("Q <- Q + A[R + G*Q' - Q]", (self.fx + self.demo.world.cols * CELL // 2, FY + 2))

    # -------------------------------------------------------------- loop
    def run(self):
        running = True
        while running:
            self.mouse = self.to_canvas(pygame.mouse.get_pos())
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = self.do("quit")
                elif e.type == pygame.KEYDOWN:
                    k = e.key
                    if k in (pygame.K_f, pygame.K_F11):
                        self.fullscreen = not self.fullscreen
                        self.set_display()
                    elif k == pygame.K_ESCAPE:
                        running = self.do("quit" if self.view == "menu" else "menu")
                    elif k == pygame.K_e and self.view != "explain":
                        self.do("explain")
                    elif k == pygame.K_e:
                        self.do("start")
                    elif self.view == "game" and k == pygame.K_UP:
                        self.do("faster")
                    elif self.view == "game" and k == pygame.K_DOWN:
                        self.do("slower")
                    elif self.view == "game" and k == pygame.K_g:
                        self.do("mode")
                    elif self.view == "explain" and k == pygame.K_RIGHT:
                        self.do("next")
                    elif self.view == "explain" and k == pygame.K_LEFT:
                        self.do("prev")
                    elif self.view == "menu" and k == pygame.K_RETURN:
                        self.do("start")
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    for b in self.buttons():
                        if b.rect.collidepoint(self.mouse):
                            running = self.do(b.action)
                            break
            self.t += 1
            self.update()
            {"menu": self.draw_menu, "game": self.draw_game, "explain": self.draw_explain}[self.view]()
            self.present()
            self.clock.tick(FPS)
        pygame.quit()


if __name__ == "__main__":
    Game().run()
