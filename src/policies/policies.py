import random


class DictPolicy:
    def __init__(self, dict):
        self.dict = dict

    def get(self, state):
        return self.dict.get(state, None)


class RandomPolicy:
    def __init__(self, env, seed=42):
        self.env = env
        self.rng = random.Random(seed)

    def get(self, state):
        return self.rng.choice(self.env.get_valid_actions(state))


class GreedyPolicy:
    def __init__(self, env):
        self.env = env

    def get(self, state):
        def manhattan(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        def move_toward(pos, target):
            dy = target[0] - pos[0]
            dx = target[1] - pos[1]
            if abs(dx) > abs(dy):
                return "RIGHT" if dx > 0 else "LEFT"
            elif dy != 0:
                return "DOWN" if dy > 0 else "UP"
            else:
                return "WAIT"

        actions = self.env.get_valid_actions(state)

        if "DELIVER" in actions:
            return "DELIVER"

        if "PICKUP" in actions:
            return "PICKUP"

        pos, waiting, carrying = state

        carrying_destinations = [self.env.buildings[bidx] for bidx in carrying]
        if carrying_destinations:
            closest_dest = min(carrying_destinations, key=lambda dest: manhattan(pos, dest))
            return move_toward(pos, closest_dest)

        waiting_destinations = [self.env.buildings[i] for (i, bidx) in enumerate(waiting) if bidx is not None]
        if waiting_destinations:
            closest_dest = min(waiting_destinations, key=lambda dest: manhattan(pos, dest))
            return move_toward(pos, closest_dest)

        if pos in self.env.crash_towers:
            actions.remove("WAIT")
            return random.choice(actions)

        return "WAIT"


class QLearningPolicy:
    def __init__(self, env, agent):
        self.env = env
        self.agent = agent

    def get(self, state):
        valid = self.env.get_valid_actions(state)
        return max(valid, key=lambda x: self.agent.Q[state][x])


class DQNPolicy:
    def __init__(self, env, agent):
        self.env = env
        self.agent = agent

    def get(self, state):
        valid = self.env.get_valid_actions(state)
        return self.agent.select_action(state, valid, eval_mode=True)
