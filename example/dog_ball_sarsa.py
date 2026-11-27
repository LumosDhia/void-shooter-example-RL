"""
Dog catches the ball -- Reinforcement Learning with SARSA.

Follows Chapter 5 (Reinforcement Learning):
  Agent       -> the dog
  Environment -> a field 9 cells wide; a ball falls from height 6
  State  s    -> (dog position, ball column, ball height)
  Action a    -> run left (-1), wait (0), run right (+1)
  Reward r    -> +1 if the dog is under the ball when it lands, 0 for a miss
  Policy pi   -> epsilon-greedy over Q(s, a)

SARSA update (on-policy TD control):
  Q(S,A) <- Q(S,A) + alpha * [R + gamma * Q(S',A') - Q(S,A)]

Like CartPole, the agent acts at every timestep and only the outcome tells it
whether it did well. Some balls land too far away to reach, so even a
perfect dog cannot catch 100%.

Run:
  python dog_ball_sarsa.py            # train, evaluate, show learned policy
  python dog_ball_sarsa.py --watch    # then watch the trained dog play
"""

import random
import sys
import time
from collections import defaultdict

WIDTH, HEIGHT = 9, 6
ACTIONS = [-1, 0, +1]                       # left, wait, right
ARROWS = {-1: "<", 0: ".", +1: ">"}


# ---------------------------------------------------------------- Environment
class DogBallEnv:
    def reset(self):
        self.dog = random.randrange(WIDTH)
        self.ball_x = random.randrange(WIDTH)
        self.ball_y = HEIGHT
        return self.state()

    def state(self):
        return (self.dog, self.ball_x, self.ball_y)

    def step(self, action):
        """Dog moves, ball falls one cell. Returns (next_state, reward, done)."""
        self.dog = min(WIDTH - 1, max(0, self.dog + action))
        self.ball_y -= 1
        if self.ball_y == 0:                            # ball hits the ground
            reward = 1 if self.dog == self.ball_x else 0
            return self.state(), reward, True
        return self.state(), 0, False

    def reachable(self):
        return abs(self.dog - self.ball_x) <= self.ball_y

    def render(self):
        rows = []
        for y in range(HEIGHT, 0, -1):
            rows.append("|" + "".join("o" if (x == self.ball_x and y == self.ball_y) else " "
                                      for x in range(WIDTH)) + "|")
        rows.append("|" + "".join("D" if x == self.dog else "_" for x in range(WIDTH)) + "|")
        return "\n".join(rows)


# ---------------------------------------------------------------------- Agent
class SarsaAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0):
        self.Q = defaultdict(float)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def policy(self, s, greedy=False):
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)                               # explore
        best = max(self.Q[(s, a)] for a in ACTIONS)
        return random.choice([a for a in ACTIONS if self.Q[(s, a)] == best])  # exploit

    def update(self, s, a, r, s2, a2, done):
        target = r if done else r + self.gamma * self.Q[(s2, a2)]
        self.Q[(s, a)] += self.alpha * (target - self.Q[(s, a)])


# ------------------------------------------------------------------- Training
def train(agent, env, episodes=30_000, report_every=3_000):
    results = []
    for ep in range(1, episodes + 1):
        s = env.reset()
        a = agent.policy(s)                     # choose A from S
        while True:
            s2, r, done = env.step(a)           # take A, observe R, S'
            a2 = None if done else agent.policy(s2)   # choose A' from S'
            agent.update(s, a, r, s2, a2, done) # SARSA update
            if done:
                results.append(r)
                break
            s, a = s2, a2                       # S <- S', A <- A'

        agent.epsilon = max(0.05, agent.epsilon * 0.9997)

        if ep % report_every == 0:
            rate = sum(results[-report_every:]) / report_every
            print(f"episode {ep:6d} | eps {agent.epsilon:.2f} | catch rate {rate:5.1%}")


def evaluate(agent, env, games=5_000, greedy=True):
    caught = reachable = 0
    for _ in range(games):
        s, done = env.reset(), False
        reachable += env.reachable()
        while not done:
            s, r, done = env.step(agent.policy(s, greedy=greedy))
        caught += r
    return caught / games, reachable / games


# -------------------------------------------------------------------- Display
def show_policy(agent, ball_x, ball_y):
    """What the dog does at each position for one ball location."""
    line = "".join(ARROWS[agent.policy((d, ball_x, ball_y), greedy=True)] for d in range(WIDTH))
    marker = " " * ball_x + "o"
    print(f"ball at column {ball_x}, height {ball_y}:")
    print("  " + marker)
    print("  " + line)


def watch(agent, games=5):
    env = DogBallEnv()
    for g in range(1, games + 1):
        s, done = env.reset(), False
        while not done:
            print("\033[2J\033[H" + f"Game {g}/{games}\n" + env.render())
            time.sleep(0.35)
            s, r, done = env.step(agent.policy(s, greedy=True))
        print("\033[2J\033[H" + f"Game {g}/{games}\n" + env.render())
        print("CAUGHT! +1" if r else "Missed. 0")
        time.sleep(1.2)


if __name__ == "__main__":
    random.seed(0)
    env, agent = DogBallEnv(), SarsaAgent()

    rate, _ = evaluate(agent, env, greedy=False)
    print(f"Before training (random dog): catch rate {rate:.1%}")
    print("\nTraining with SARSA...")
    train(agent, env)
    rate, reach = evaluate(agent, env)
    print(f"\nAfter training (greedy dog) : catch rate {rate:.1%}"
          f"  (best possible: {reach:.1%}, the rest land out of reach)\n")

    print("Learned policy  (<  run left   .  wait   >  run right)")
    show_policy(agent, ball_x=2, ball_y=HEIGHT)
    show_policy(agent, ball_x=6, ball_y=3)

    if "--watch" in sys.argv:
        input("\nPress Enter to watch the dog play...")
        watch(agent)
