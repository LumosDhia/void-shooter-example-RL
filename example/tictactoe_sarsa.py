"""
Tic-Tac-Toe learned with Reinforcement Learning (SARSA).

Follows Chapter 5 (Reinforcement Learning):
  Agent       -> chooses where to place X
  Environment -> the board + an opponent who plays O (random moves)
  State  s    -> current configuration of X and O (a 9-char string)
  Action a    -> index (0..8) of an empty cell
  Reward r    -> +1 win, 0 draw, -1 loss (0 for every non-final move)
  Policy pi   -> epsilon-greedy over Q(s, a)

SARSA update (on-policy TD control):
  Q(S,A) <- Q(S,A) + alpha * [R + gamma * Q(S',A') - Q(S,A)]

Run:
  python tictactoe_sarsa.py            # train, evaluate, show Q-values
  python tictactoe_sarsa.py --play     # then play against the trained agent
"""

import random
import sys
from collections import defaultdict

EMPTY, AGENT, OPPONENT = " ", "X", "O"
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]


# ---------------------------------------------------------------- Environment
class TicTacToeEnv:
    """The environment: the board plus a random O opponent."""

    def reset(self):
        self.board = [EMPTY] * 9
        return self.state()

    def state(self):
        return "".join(self.board)

    def legal_actions(self, state=None):
        b = state if state is not None else self.board
        return [i for i, c in enumerate(b) if c == EMPTY]

    def winner(self):
        for a, b, c in LINES:
            if self.board[a] != EMPTY and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def step(self, action):
        """Agent plays X at `action`, then opponent replies.
        Returns (next_state, reward, done)."""
        self.board[action] = AGENT
        if self.winner() == AGENT:
            return self.state(), +1, True           # win
        if not self.legal_actions():
            return self.state(), 0, True            # draw

        self.board[random.choice(self.legal_actions())] = OPPONENT
        if self.winner() == OPPONENT:
            return self.state(), -1, True           # loss
        if not self.legal_actions():
            return self.state(), 0, True            # draw
        return self.state(), 0, False               # game goes on


# ---------------------------------------------------------------------- Agent
class SarsaAgent:
    def __init__(self, alpha=0.2, gamma=0.9, epsilon=1.0):
        self.Q = defaultdict(float)                 # Q(s,a) initialised to 0
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def policy(self, state, actions, greedy=False):
        """epsilon-greedy policy derived from Q."""
        if not greedy and random.random() < self.epsilon:
            return random.choice(actions)           # explore
        best = max(self.Q[(state, a)] for a in actions)
        return random.choice([a for a in actions if self.Q[(state, a)] == best])  # exploit

    def update(self, s, a, r, s2, a2, done):
        target = r if done else r + self.gamma * self.Q[(s2, a2)]
        td_error = target - self.Q[(s, a)]
        self.Q[(s, a)] += self.alpha * td_error


# ------------------------------------------------------------------- Training
def train(agent, env, episodes=50_000, report_every=5_000):
    results = []
    for ep in range(1, episodes + 1):
        s = env.reset()
        a = agent.policy(s, env.legal_actions())    # choose A from S
        while True:
            s2, r, done = env.step(a)               # take A, observe R, S'
            a2 = None if done else agent.policy(s2, env.legal_actions())  # choose A'
            agent.update(s, a, r, s2, a2, done)     # SARSA update
            if done:
                results.append(r)
                break
            s, a = s2, a2                           # S <- S', A <- A'

        agent.epsilon = max(0.05, agent.epsilon * 0.9999)   # explore less over time

        if ep % report_every == 0:
            last = results[-report_every:]
            print(f"episode {ep:6d} | eps {agent.epsilon:.2f} | "
                  f"win {last.count(1)/len(last):5.1%}  "
                  f"draw {last.count(0)/len(last):5.1%}  "
                  f"loss {last.count(-1)/len(last):5.1%}")


def evaluate(agent, env, games=5_000, greedy=True):
    score = {1: 0, 0: 0, -1: 0}
    for _ in range(games):
        s, done = env.reset(), False
        while not done:
            a = agent.policy(s, env.legal_actions(), greedy=greedy)
            s, r, done = env.step(a)
        score[r] += 1
    return {k: v / games for k, v in score.items()}


# ------------------------------------------------------------------- Display
def show(board):
    cells = [c if c != EMPTY else str(i) for i, c in enumerate(board)]
    print("\n".join(" " + " | ".join(cells[r*3:r*3+3]) for r in range(3)))


def show_q(agent, state):
    print("Q-values (what the agent thinks each move is worth):")
    rows = []
    for i, c in enumerate(state):
        rows.append(f"  {c}  " if c != EMPTY else f"{agent.Q[(state, i)]:+.2f}")
    print("\n".join(" " + " | ".join(rows[r*3:r*3+3]) for r in range(3)))


def play_human(agent):
    env = TicTacToeEnv()
    while True:
        env.reset()
        print("\nYou are O. Agent (X) starts.")
        while True:
            s = env.state()
            show_q(agent, s)
            a = agent.policy(s, env.legal_actions(), greedy=True)
            env.board[a] = AGENT
            print(f"\nAgent plays {a}")
            show(env.board)
            if env.winner() or not env.legal_actions():
                break
            move = None
            while move not in env.legal_actions():
                try:
                    move = int(input("Your move (0-8): "))
                except ValueError:
                    pass
            env.board[move] = OPPONENT
            if env.winner() or not env.legal_actions():
                show(env.board)
                break
        w = env.winner()
        print({AGENT: "Agent wins!", OPPONENT: "You win!"}.get(w, "Draw."))
        if input("Again? [y/N] ").lower() != "y":
            return


if __name__ == "__main__":
    random.seed(0)
    env, agent = TicTacToeEnv(), SarsaAgent()

    print("Before training (random policy):", evaluate(agent, env, greedy=False))
    print("\nTraining with SARSA...")
    train(agent, env)
    print("\nAfter training (greedy policy) :", evaluate(agent, env))
    print(f"States x actions learned: {len(agent.Q)}\n")

    show_q(agent, " " * 9)                          # empty board
    print("\nX at 0 and 1, O at 3 and 4 -> agent should complete the row (cell 2):")
    show_q(agent, "XX OO    ")

    if "--play" in sys.argv:
        play_human(agent)
