"""
Dog catches the ball -- pixel-art GUI for the SARSA agent.

Uses the environment and agent from dog_ball_sarsa.py, so the learning is
exactly the same SARSA loop; this file only draws it.

Controls (keys or the buttons on the right):
  L        learn mode   (epsilon-greedy, Q-table is updated every step)
  W        watch mode   (greedy, no learning: shows what the dog has learned)
  SPACE    pause / resume
  UP/DOWN  faster / slower
  P        show / hide the learned policy arrows on the ground
  R        reset the dog's brain (empty Q-table)
  F / F11  toggle full screen
  E        explanation screens (agent, environment, state, action, reward)
  ESC      quit
"""

import math
import random

import pygame

from dog_ball_sarsa import ACTIONS, HEIGHT, WIDTH, DogBallEnv, SarsaAgent

# ------------------------------------------------------------------ layout
CELL = 72
FIELD_W, FIELD_H = WIDTH * CELL, (HEIGHT + 1) * CELL
PANEL_W = 330
WIN_W, WIN_H = FIELD_W + PANEL_W, max(FIELD_H + 40, 700)

PALETTE = {
    "b": (176, 112, 56),   # dog brown
    "d": (110, 66, 30),    # dark brown
    "k": (20, 20, 24),     # black
    "w": (245, 245, 235),  # white
    "p": (235, 100, 120),  # tongue
    "y": (210, 235, 60),   # ball
    "g": (150, 180, 40),   # ball seam
}
SKY_TOP, SKY_BOTTOM = (92, 148, 252), (168, 208, 255)
GRASS, GRASS_DARK, DIRT = (76, 168, 64), (52, 128, 48), (140, 96, 56)
PANEL_BG, PANEL_LINE = (28, 30, 44), (70, 74, 100)
TEXT, DIM = (235, 235, 245), (140, 144, 170)
GOOD, BAD, ACCENT = (110, 230, 120), (240, 90, 90), (255, 200, 70)

DOG = [
    "........dd..",
    ".......dbbd.",
    "......dbbbbk",
    "......dbkbbb",
    "d.....bbbbp.",
    "db...bbbbb..",
    ".dbbbbbwbb..",
    "..bbbbbbbb..",
    "..bb.bb.bb..",
    "..dd.dd.dd..",
]
BALL = [
    "..yyyy..",
    ".yyyyyy.",
    "gyyyyyyg",
    "ygyyyygy",
    "yyggggyy",
    "yyyyyyyy",
    ".yyyyyy.",
    "..yyyy..",
]

# frames per step, steps per frame
SPEEDS = [(14, 1), (7, 1), (3, 1), (1, 1), (1, 10), (1, 100), (1, 1000)]
SPEED_NAMES = ["very slow", "slow", "normal", "fast", "x10", "x100", "x1000"]


def sprite(rows, scale):
    surf = pygame.Surface((len(rows[0]) * scale, len(rows) * scale), pygame.SRCALPHA)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != ".":
                surf.fill(PALETTE[ch], (x * scale, y * scale, scale, scale))
    return surf


class PixelFont:
    """Renders text small then scales it up with no smoothing -> pixel look."""

    def __init__(self, size):
        self.font = pygame.font.Font(None, size)

    def draw(self, surf, text, pos, color=TEXT, scale=2, center=False):
        img = self.font.render(text, False, color)
        img = pygame.transform.scale(img, (img.get_width() * scale, img.get_height() * scale))
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        surf.blit(img, rect)


class Button:
    def __init__(self, rect, label, key):
        self.rect, self.label, self.key = pygame.Rect(rect), label, key

    def draw(self, surf, font, active=False):
        pygame.draw.rect(surf, (0, 0, 0), self.rect.move(3, 3))
        pygame.draw.rect(surf, ACCENT if active else (64, 68, 96), self.rect)
        pygame.draw.rect(surf, TEXT, self.rect, 2)
        font.draw(surf, self.label, self.rect.center, (20, 20, 30) if active else TEXT, center=True)


# ------------------------------------------------------------ explanation
PAGES = [
    ("AGENT", "the dog",
     "The agent is the learner and the decision maker. Here it is the dog. "
     "At every step it looks at the situation and decides what to do. "
     "At the start it knows nothing: it gets better only from the rewards it receives."),
    ("ENVIRONMENT", "the field and the ball",
     "Everything the agent interacts with: the 9-column field, the ground and "
     "the falling ball. The dog cannot control it. The dog acts, and the "
     "environment answers with a new situation and a reward."),
    ("STATE", "what the dog sees now",
     "A snapshot of the current situation: the dog's column, the ball's column "
     "and the ball's height, written s = (dog, ball, height). "
     "There are 9 x 9 x 6 = 486 possible states."),
    ("ACTION", "what the dog can do",
     "At every step the dog picks one action: run left, wait, or run right. "
     "Its policy (epsilon-greedy) usually picks the action with the best "
     "Q-value, and sometimes a random one to explore."),
    ("REWARD", "the feedback",
     "+1 if the dog is under the ball when it lands, 0 for a miss, and nothing "
     "while the ball is falling. The dog's goal is to collect as much reward "
     "as possible over many balls."),
]
FALL_FRAMES = 16          # frames per falling step in the demos
GROUND_Y = HEIGHT * CELL + CELL - 16


class Explainer:
    """Animated explanation pages: who is the agent, environment, state, ..."""

    def __init__(self, game):
        self.g = game
        self.page = 0
        x0, full = FIELD_W + 20, PANEL_W - 40
        half = (full - 10) // 2
        self.tabs = [Button((x0, 66 + i * 40, full, 32), name, pygame.K_1 + i)
                     for i, (name, _, _) in enumerate(PAGES)]
        self.nav = [Button((x0, WIN_H - 100, half, 34), "< BACK", pygame.K_LEFT),
                    Button((x0 + half + 10, WIN_H - 100, half, 34), "NEXT >", pygame.K_RIGHT),
                    Button((x0, WIN_H - 56, full, 34), "PLAY THE GAME", pygame.K_e)]
        self.buttons = self.tabs + self.nav
        self.open()

    # ------------------------------------------------------------ control
    def open(self, page=None):
        if page is not None:
            self.page = page
        self.t = 0
        self.round = self.total = 0
        self.popups = []
        self.new_ball()

    def handle_key(self, key):
        if key in (pygame.K_e, pygame.K_ESCAPE):
            return "exit"
        if key == pygame.K_LEFT:
            self.open((self.page - 1) % len(PAGES))
        elif key == pygame.K_RIGHT:
            self.open((self.page + 1) % len(PAGES))
        elif pygame.K_1 <= key < pygame.K_1 + len(PAGES):
            self.open(key - pygame.K_1)
        return None

    # --------------------------------------------------------- demo world
    def new_ball(self):
        self.by, self.fall_t, self.hold = HEIGHT, 0, 0
        if self.page == 4:                      # reward: alternate catch / miss
            if self.round % 2 == 0:
                self.bx = random.randrange(WIDTH)
                self.dog = max(0, min(WIDTH - 1, self.bx + random.choice([-3, -2, 2, 3])))
            else:                               # too far away to reach
                self.dog, self.bx = random.choice([(0, 8), (8, 0)])
        else:
            self.bx = random.randrange(WIDTH)
            self.dog = random.randrange(WIDTH)
        self.dog_from = self.dog
        self.facing = 1

    def update(self):
        self.t += 1
        for p in self.popups:
            p[3] -= 1                          # float up
            p[4] -= 1
        self.popups = [p for p in self.popups if p[4] > 0]
        if self.page in (0, 3):                # these pages animate on their own
            return
        if self.hold:
            self.hold -= 1
            if not self.hold:
                self.round += 1
                self.new_ball()
            return
        self.fall_t += 1
        if self.fall_t < FALL_FRAMES:
            return
        self.fall_t = 0
        self.dog_from = self.dog
        if self.page in (2, 4):                # dog chases the ball
            move = (self.bx > self.dog) - (self.bx < self.dog)
        else:                                  # environment page: dog wanders
            move = random.choice([-1, 0, 1])
        self.dog = max(0, min(WIDTH - 1, self.dog + move))
        if move:
            self.facing = move
        self.by -= 1
        if self.by == 0:
            r = 1 if self.dog == self.bx else 0
            self.total += r
            if self.page == 4:
                x = max(50, min(FIELD_W - 50, self.dog * CELL + CELL // 2))
                self.popups.append(["+1" if r else "0", GOOD if r else BAD, x, GROUND_Y - 120, 70])
            self.hold = 70

    def dog_x(self):
        """Smoothly interpolated dog column."""
        k = min(1.0, self.fall_t / 6) if not self.hold else 1.0
        return self.dog_from + (self.dog - self.dog_from) * k

    # ------------------------------------------------------------ drawing
    def draw_scene(self, dog_col, ball=True, hop=0, facing=1, under=None):
        g, s = self.g, self.g.screen
        s.blit(g.background, (0, 0))
        pygame.draw.rect(s, DIRT, (0, FIELD_H, FIELD_W, WIN_H - FIELD_H))
        if under:
            under()                             # highlights drawn behind the sprites
        if ball:
            bx, by = g.cell_pos(self.bx, self.by)
            lift = 30 if self.by == 0 else 0
            s.blit(g.ball_img, (bx + (CELL - 40) // 2, by + (CELL - 40) // 2 - lift))
        img = g.dog_r if facing > 0 else g.dog_l
        x = int(dog_col * CELL) + (CELL - img.get_width()) // 2
        y = HEIGHT * CELL + CELL - img.get_height() - 12 - hop
        s.blit(img, (x, y))
        return pygame.Rect(x, y, img.get_width(), img.get_height())

    def label(self, text, center, color=ACCENT, font=None):
        font = font or self.g.small
        w = font.font.size(text)[0] * 2 + 20
        h = font.font.get_height() * 2 + 10
        r = pygame.Rect(0, 0, w, h)
        r.center = center
        r.clamp_ip(pygame.Rect(4, 4, FIELD_W - 8, WIN_H - 8))
        pygame.draw.rect(self.g.screen, (0, 0, 0), r.move(3, 3))
        pygame.draw.rect(self.g.screen, PANEL_BG, r)
        pygame.draw.rect(self.g.screen, color, r, 2)
        font.draw(self.g.screen, text, r.center, color, center=True)
        return r

    def tint(self, rect, rgba):
        surf = pygame.Surface(rect.size, pygame.SRCALPHA)
        surf.fill(rgba)
        self.g.screen.blit(surf, rect.topleft)

    def pulse(self, speed=0.12):
        return (math.sin(self.t * speed) + 1) / 2

    def draw_agent(self):
        hop = int(abs(math.sin(self.t * 0.12)) * 14)
        facing = 1 if (self.t // 60) % 2 == 0 else -1
        rect = self.draw_scene(4, ball=False, hop=hop, facing=facing)
        glow = rect.inflate(16 + 8 * self.pulse(), 16 + 8 * self.pulse())
        pygame.draw.rect(self.g.screen, ACCENT, glow, 3)
        # thought bubble: the dog is deciding
        thought = ["?", "<", "o", ">"][(self.t // 30) % 4]
        cx = rect.centerx + 40
        for i, rad in enumerate((4, 7)):
            pygame.draw.rect(self.g.screen, (255, 255, 255),
                             (cx - 6 + i * 12, rect.top - 18 - i * 16, rad * 2, rad * 2))
        bubble = pygame.Rect(0, 0, 120, 64)
        bubble.midbottom = (cx + 40, rect.top - 50)
        pygame.draw.rect(self.g.screen, (255, 255, 255), bubble)
        pygame.draw.rect(self.g.screen, (20, 20, 24), bubble, 3)
        self.g.big.draw(self.g.screen, thought, bubble.center, (20, 20, 24), scale=3, center=True)
        self.label("AGENT = the dog (decides what to do)", (FIELD_W // 2, 40), font=self.g.big)

    def draw_environment(self):
        self.draw_scene(self.dog_x(), facing=self.facing)
        k = self.pulse()
        inset = 6 + int(4 * k)
        pygame.draw.rect(self.g.screen, ACCENT, (inset, inset, FIELD_W - 2 * inset, FIELD_H - 2 * inset), 4)
        self.label("ENVIRONMENT = the dog's world", (FIELD_W // 2, 40), font=self.g.big)
        bx, by = self.g.cell_pos(self.bx, self.by)
        if self.by > 0:
            self.label("ball falls 1 cell / step", (bx + CELL // 2, by - 14), TEXT)
        self.label("field: 9 columns", (FIELD_W // 2, FIELD_H + 30), TEXT)

    def draw_state(self):
        g, s = self.g, self.g.screen
        a = int(110 + 60 * self.pulse())

        def highlights():
            self.tint(pygame.Rect(self.bx * CELL, 0, CELL, FIELD_H), (255, 200, 70, a // 2))
            self.tint(pygame.Rect(int(self.dog_x() * CELL), HEIGHT * CELL, CELL, CELL), (90, 160, 255, a))

        self.draw_scene(self.dog_x(), facing=self.facing, under=highlights)
        for c in range(WIDTH):                                   # column numbers
            g.small.draw(s, str(c), (c * CELL + CELL // 2, FIELD_H + 24),
                         ACCENT if c in (self.dog, self.bx) else DIM, center=True)
        for h in range(1, HEIGHT + 1):                           # heights
            _, y = g.cell_pos(0, h)
            g.small.draw(s, str(h), (12, y + CELL // 2 - 10), DIM)
        self.label(f"s = (dog {self.dog},  ball {self.bx},  height {self.by})",
                   (FIELD_W // 2, 40), font=g.big)
        self.label("dog column", (int(self.dog_x() * CELL) + CELL // 2, HEIGHT * CELL - 20), (130, 180, 255))

    def draw_action(self):
        g, s = self.g, self.g.screen
        phase, f = (self.t // 70) % 3, self.t % 70
        action = [-1, 0, 1][phase]
        k = 0 if f < 15 else min(1.0, (f - 15) / 25)
        if action == 0:                                          # waiting: little hop
            hop = int(abs(math.sin(f * 0.25)) * 8) if f > 15 else 0
        else:
            hop = 0
        self.draw_scene(4 + action * k, ball=False, hop=hop, facing=action or 1)
        names = [("<", "run left"), ("o", "wait"), (">", "run right")]
        for i, (sym, name) in enumerate(names):
            box = pygame.Rect(0, 0, 150, 120)
            box.center = (FIELD_W // 2 + (i - 1) * 180, 200)
            on = i == phase
            pygame.draw.rect(s, (0, 0, 0), box.move(4, 4))
            pygame.draw.rect(s, ACCENT if on else PANEL_BG, box)
            pygame.draw.rect(s, TEXT, box, 3)
            col = (20, 20, 30) if on else TEXT
            g.big.draw(s, sym, (box.centerx, box.centery - 14), col, scale=3, center=True)
            g.small.draw(s, name, (box.centerx, box.bottom - 22), col, center=True)
        self.label("ACTION = one of 3 moves each step", (FIELD_W // 2, 40), font=g.big)

    def draw_reward(self):
        g = self.g
        self.draw_scene(self.dog_x(), facing=self.facing)
        sx = self.bx * CELL
        pygame.draw.rect(g.screen, (40, 110, 40), (sx + 16, GROUND_Y + 2, CELL - 32, 6))
        for text, col, x, y, life in self.popups:
            g.big.draw(g.screen, text, (x + 3, y + 3), (0, 0, 0), scale=4, center=True)
            g.big.draw(g.screen, text, (x, y), col, scale=4, center=True)
        self.label("REWARD:  catch = +1   miss = 0", (FIELD_W // 2, 40), font=g.big)
        self.label(f"total reward: {self.total}   balls: {self.round + (1 if self.hold else 0)}",
                   (FIELD_W // 2, FIELD_H + 30), TEXT)

    def draw_panel(self):
        g, s = self.g, self.g.screen
        x0 = FIELD_W
        pygame.draw.rect(s, PANEL_BG, (x0, 0, PANEL_W, WIN_H))
        pygame.draw.line(s, PANEL_LINE, (x0, 0), (x0, WIN_H), 4)
        g.big.draw(s, "WHAT IS WHAT?", (x0 + 20, 16), ACCENT)
        for i, b in enumerate(self.tabs):
            b.draw(s, g.small, active=i == self.page)
        name, sub, text = PAGES[self.page]
        y = self.tabs[-1].rect.bottom + 22
        g.big.draw(s, name, (x0 + 20, y), ACCENT)
        y += 36
        g.small.draw(s, sub, (x0 + 20, y), DIM)
        y += 32
        for line in self.wrap(text, PANEL_W - 40):
            g.small.draw(s, line, (x0 + 20, y))
            y += 24
        for b in self.nav:
            b.draw(s, g.small)

    def wrap(self, text, width):
        font, lines, line = self.g.small.font, [], ""
        for word in text.split():
            test = f"{line} {word}".strip()
            if font.size(test)[0] * 2 > width and line:
                lines.append(line)
                line = word
            else:
                line = test
        return lines + [line]

    def draw(self):
        [self.draw_agent, self.draw_environment, self.draw_state,
         self.draw_action, self.draw_reward][self.page]()
        self.draw_panel()


# ------------------------------------------------------------------- game
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Dog catches the ball - SARSA")
        self.screen = pygame.Surface((WIN_W, WIN_H))       # fixed-size canvas
        self.fullscreen = True
        self.set_display()
        self.clock = pygame.time.Clock()
        self.small, self.big = PixelFont(16), PixelFont(26)
        self.dog_r = sprite(DOG, 6)
        self.dog_l = pygame.transform.flip(self.dog_r, True, False)
        self.ball_img = sprite(BALL, 5)
        self.background = self.make_background()

        x0, w = FIELD_W + 20, (PANEL_W - 50) // 2
        self.buttons = [
            Button((x0, 0, w, 34), "LEARN", pygame.K_l),
            Button((x0 + w + 10, 0, w, 34), "WATCH", pygame.K_w),
            Button((x0, 0, w, 34), "PAUSE", pygame.K_SPACE),
            Button((x0 + w + 10, 0, w, 34), "RESET", pygame.K_r),
            Button((x0, 0, w, 34), "SLOWER", pygame.K_DOWN),
            Button((x0 + w + 10, 0, w, 34), "FASTER", pygame.K_UP),
            Button((x0, 0, PANEL_W - 40, 34), "POLICY ARROWS", pygame.K_p),
            Button((x0, 0, PANEL_W - 40, 34), "EXPLANATION", pygame.K_e),
        ]
        for b, row in zip(self.buttons, [0, 0, 1, 1, 2, 2, 3, 4]):
            b.rect.y = WIN_H - 234 + row * 44

        self.env = DogBallEnv()
        self.env.reset()
        self.reset_brain()
        self.mode, self.paused, self.speed = "learn", False, 2
        self.show_policy = True
        self.facing = 1
        self.view = "game"
        self.explainer = Explainer(self)

    def set_display(self):
        if self.fullscreen:
            self.display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.display = pygame.display.set_mode((WIN_W, WIN_H))

    def present(self):
        """Scale the canvas to the window, keeping the pixel look and aspect ratio."""
        dw, dh = self.display.get_size()
        self.scale = min(dw / WIN_W, dh / WIN_H)
        size = (int(WIN_W * self.scale), int(WIN_H * self.scale))
        self.offset = ((dw - size[0]) // 2, (dh - size[1]) // 2)
        self.display.fill(PANEL_BG)
        self.display.blit(pygame.transform.scale(self.screen, size), self.offset)
        pygame.display.flip()

    def to_canvas(self, pos):
        return ((pos[0] - self.offset[0]) / self.scale, (pos[1] - self.offset[1]) / self.scale)

    def reset_brain(self):
        self.agent = SarsaAgent()
        self.episode, self.results, self.history = 0, [], []
        self.watch_games = self.watch_catches = 0
        self.s = self.a = None
        self.frame = self.hold = 0
        self.flash = None

    # ---------------------------------------------------------- RL step
    def step(self):
        learning = self.mode == "learn"
        if self.s is None:
            self.s = self.env.reset()
            self.a = self.agent.policy(self.s, greedy=not learning)

        s2, r, done = self.env.step(self.a)               # take A, observe R, S'
        if self.a:
            self.facing = self.a
        a2 = None if done else self.agent.policy(s2, greedy=not learning)  # choose A'
        if learning:
            self.agent.update(self.s, self.a, r, s2, a2, done)  # SARSA update

        if done:
            if learning:
                self.episode += 1
                self.results.append(r)
                self.agent.epsilon = max(0.05, self.agent.epsilon * 0.9997)
                if self.episode % 50 == 0:
                    last = self.results[-200:]
                    self.history.append(sum(last) / len(last))
            else:
                self.watch_games += 1
                self.watch_catches += r
            self.flash = (r, 40)
            self.last_reward = r
            self.s = None
            return True
        self.s, self.a = s2, a2
        return False

    # ------------------------------------------------------------ drawing
    def make_background(self):
        bg = pygame.Surface((FIELD_W, FIELD_H))
        bands = 12
        for i in range(bands):
            t = i / (bands - 1)
            col = [int(SKY_TOP[c] + (SKY_BOTTOM[c] - SKY_TOP[c]) * t) for c in range(3)]
            bg.fill(col, (0, i * FIELD_H // bands, FIELD_W, FIELD_H // bands + 1))
        rnd = random.Random(3)
        for cx, cy in [(70, 60), (330, 110), (480, 40)]:       # pixel clouds
            for dx, dy, w, h in [(0, 8, 64, 16), (12, 0, 36, 16), (40, 4, 20, 12)]:
                bg.fill((255, 255, 255), (cx + dx, cy + dy, w, h))
        ground_y = HEIGHT * CELL + CELL - 16
        bg.fill(GRASS, (0, ground_y, FIELD_W, 16))
        for x in range(0, FIELD_W, 4):                          # grass tufts
            if rnd.random() < 0.4:
                bg.fill(GRASS_DARK, (x, ground_y - 4, 4, 4))
        for x in range(0, FIELD_W, CELL):                       # column marks
            pygame.draw.line(bg, (190, 215, 255), (x, 0), (x, ground_y), 1)
        return bg

    def cell_pos(self, col, y):
        """Top-left of a grid cell; y=0 is the ground row."""
        return col * CELL, (HEIGHT - y) * CELL

    def draw_field(self):
        self.screen.blit(self.background, (0, 0))
        ground_y = HEIGHT * CELL + CELL - 16
        pygame.draw.rect(self.screen, DIRT, (0, FIELD_H, FIELD_W, WIN_H - FIELD_H))

        env = self.env
        # shadow where the ball will land
        sx, _ = self.cell_pos(env.ball_x, 0)
        pygame.draw.rect(self.screen, (40, 110, 40), (sx + 16, ground_y + 2, CELL - 32, 6))

        if self.show_policy:
            state_y = env.ball_y if env.ball_y > 0 else HEIGHT
            for d in range(WIDTH):
                act = self.agent.policy((d, env.ball_x, state_y), greedy=True)
                if all(self.agent.Q[((d, env.ball_x, state_y), a)] == 0 for a in ACTIONS):
                    act = None
                label = {-1: "<", 0: "o", 1: ">", None: "?"}[act]
                col = ACCENT if act is not None else DIM
                self.small.draw(self.screen, label, (d * CELL + CELL // 2, FIELD_H + 20), col, center=True)

        dx, dy = self.cell_pos(env.dog, 0)
        img = self.dog_r if self.facing > 0 else self.dog_l
        self.screen.blit(img, (dx + (CELL - img.get_width()) // 2, dy + CELL - img.get_height() - 12))

        bx, by = self.cell_pos(env.ball_x, max(env.ball_y, 0))
        lift = 30 if env.ball_y == 0 else 0
        self.screen.blit(self.ball_img, (bx + (CELL - 40) // 2, by + (CELL - 40) // 2 - lift))

        if self.flash:
            r, t = self.flash
            msg, col = ("CAUGHT! +1", GOOD) if r else ("MISSED  0", BAD)
            self.big.draw(self.screen, msg, (FIELD_W // 2 + 3, 63), (0, 0, 0), center=True)
            self.big.draw(self.screen, msg, (FIELD_W // 2, 60), col, center=True)

    def draw_panel(self):
        x0 = FIELD_W
        pygame.draw.rect(self.screen, PANEL_BG, (x0, 0, PANEL_W, WIN_H))
        pygame.draw.line(self.screen, PANEL_LINE, (x0, 0), (x0, WIN_H), 4)
        x, y = x0 + 20, 14
        self.big.draw(self.screen, "SARSA DOG", (x, y), ACCENT)
        y += 44
        mode = "LEARNING" if self.mode == "learn" else "WATCHING (greedy)"
        if self.paused:
            mode += "  [paused]"
        self.small.draw(self.screen, mode, (x, y), GOOD if self.mode == "learn" else ACCENT)
        y += 28

        last = self.results[-200:]
        rate = sum(last) / len(last) if last else 0
        lines = [
            f"episodes   {self.episode}",
            f"epsilon    {self.agent.epsilon:.2f}",
            f"catch rate {rate:.0%}  (last 200)",
            f"speed      {SPEED_NAMES[self.speed]}",
        ]
        if self.watch_games:
            lines.append(f"watch      {self.watch_catches}/{self.watch_games} caught")
        for line in lines:
            self.small.draw(self.screen, line, (x, y))
            y += 24

        # Q-values of the current state
        y += 6
        s = self.env.state() if self.env.ball_y > 0 else None
        self.small.draw(self.screen, "Q(s, a) now:", (x, y), DIM)
        y += 24
        for a, name in zip(ACTIONS, ["left", "wait", "right"]):
            q = self.agent.Q[(s, a)] if s else 0.0
            self.small.draw(self.screen, f"{name:>5}", (x, y))
            pygame.draw.rect(self.screen, PANEL_LINE, (x + 70, y + 4, 160, 14))
            pygame.draw.rect(self.screen, GOOD, (x + 70, y + 4, int(160 * max(0, min(1, q))), 14))
            self.small.draw(self.screen, f"{q:.2f}", (x + 240, y))
            y += 22

        # learning curve
        y += 10
        self.small.draw(self.screen, "catch rate over training", (x, y), DIM)
        y += 22
        chart = pygame.Rect(x, y, PANEL_W - 40, 90)
        pygame.draw.rect(self.screen, (16, 18, 28), chart)
        pygame.draw.rect(self.screen, PANEL_LINE, chart, 2)
        pts = self.history[-(chart.width - 4):]
        if len(pts) > 1:
            step = (chart.width - 6) / (len(pts) - 1)
            poly = [(chart.x + 3 + i * step, chart.bottom - 3 - v * (chart.height - 6))
                    for i, v in enumerate(pts)]
            pygame.draw.lines(self.screen, GOOD, False, poly, 2)

        for b in self.buttons:
            active = ((b.key == pygame.K_l and self.mode == "learn")
                      or (b.key == pygame.K_w and self.mode == "watch")
                      or (b.key == pygame.K_SPACE and self.paused)
                      or (b.key == pygame.K_p and self.show_policy))
            b.draw(self.screen, self.small, active)

    # ------------------------------------------------------------- input
    def dispatch(self, key):
        if key in (pygame.K_f, pygame.K_F11):
            self.fullscreen = not self.fullscreen
            self.set_display()
        elif self.view == "explain":
            if self.explainer.handle_key(key) == "exit":
                self.view = "game"
        elif key == pygame.K_e:
            self.view = "explain"
            self.explainer.open()
        else:
            self.handle_key(key)

    def handle_key(self, key):
        if key == pygame.K_l:
            self.mode, self.s = "learn", None
        elif key == pygame.K_w:
            self.mode, self.s = "watch", None
            self.watch_games = self.watch_catches = 0
            self.speed = min(self.speed, 2)
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_UP:
            self.speed = min(len(SPEEDS) - 1, self.speed + 1)
        elif key == pygame.K_DOWN:
            self.speed = max(0, self.speed - 1)
        elif key == pygame.K_p:
            self.show_policy = not self.show_policy
        elif key == pygame.K_r:
            self.reset_brain()

    def run(self):
        while True:
            for event in pygame.event.get():
                quit_key = (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                            and self.view == "game")
                if event.type == pygame.QUIT or quit_key:
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    self.dispatch(event.key)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    buttons = self.explainer.buttons if self.view == "explain" else self.buttons
                    for b in buttons:
                        if b.rect.collidepoint(self.to_canvas(event.pos)):
                            self.dispatch(b.key)
                            break

            if self.view == "explain":
                self.explainer.update()
                self.explainer.draw()
                self.present()
                self.clock.tick(60)
                continue

            if not self.paused:
                every, per_frame = SPEEDS[self.speed]
                self.frame += 1
                if self.hold > 0:
                    self.hold -= 1
                elif self.frame % every == 0:
                    for _ in range(per_frame):
                        if self.step() and per_frame == 1:
                            self.hold = every * 3          # linger on the landing
                            break

            if self.flash:
                r, t = self.flash
                self.flash = (r, t - 1) if t > 1 else None

            self.draw_field()
            self.draw_panel()
            self.present()
            self.clock.tick(60)


if __name__ == "__main__":
    Game().run()
