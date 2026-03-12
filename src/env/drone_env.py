import hashlib
import random
from collections import Counter

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "PICKUP", "DELIVER", "WAIT"]


def stable_hash(x):
    return int(hashlib.sha256(repr(x).encode()).hexdigest(), 16)


class DroneEnv:
    def __init__(self,
                 m=4, num_buildings=3, num_crash_towers=1, capacity=2,
                 step_cost=-0.1, wait_cost=-0.01,
                 pickup_reward=+3.0, deliver_reward=+15.0, package_penalty=-0.5,
                 invalid_penalty=-3.0, crash_penalty=-50.0,
                 package_spawn_probability=0.18,
                 deterministic_mode=False,
                 init_packages=False, spawn_packages=True,
                 seed=42):

        self.m = m
        self.num_buildings = num_buildings
        self.num_crash_towers = num_crash_towers
        self.capacity = capacity

        self.step_cost = step_cost
        self.wait_cost = wait_cost
        self.pickup_reward = pickup_reward
        self.deliver_reward = deliver_reward
        self.package_penalty = package_penalty
        self.invalid_penalty = invalid_penalty
        self.crash_penalty = crash_penalty

        self.deterministic_mode = deterministic_mode
        self.rng = random.Random(seed)

        total_needed = num_buildings + num_crash_towers
        all_cells = [(i, j) for i in range(m) for j in range(m)]
        sampled = self.rng.sample(all_cells, total_needed)

        self.buildings = sampled[:num_buildings]
        self.crash_towers = sampled[num_buildings:]

        self.spawn_packages = spawn_packages
        self.package_spawn_probability = package_spawn_probability
        self.package_spawn_distribution = list(Counter({i: i + 1 for i in range(num_buildings)}))

        # Reset
        valid_starts = [(i, j) for i in range(self.m) for j in range(self.m)
                        if (i, j) not in self.buildings and (i, j) not in self.crash_towers]

        self.init_drone_pos = self.rng.choice(valid_starts)
        self.init_waiting = [None] * self.num_buildings
        self.init_carrying = []

        if init_packages:
            for i in range(self.num_buildings):
                self.init_waiting[i] = self.rng.choice([w for w in range(self.num_buildings) if w != i])

        self.reset()

    def print_grid(self):
        grid = [["." for _ in range(self.m)] for _ in range(self.m)]
        for i, b in enumerate(self.buildings):
            x, y = b
            grid[x][y] = str(i)
        for x, y in self.crash_towers:
            grid[x][y] = "☠"
        x, y = self.drone_pos
        grid[x][y] = "𖥂"
        for row in grid:
            print(" ".join(row))

    def get_valid_actions(self, state):
        pos, waiting, carrying = state
        x, y = pos
        actions = ["WAIT"]
        if x > 0: actions.append("UP")
        if x < self.m - 1: actions.append("DOWN")
        if y > 0: actions.append("LEFT")
        if y < self.m - 1: actions.append("RIGHT")
        if pos in self.buildings:
            bidx = self.buildings.index(pos)
            if waiting[bidx] is not None and len(carrying) < self.capacity:
                actions.append("PICKUP")
            if bidx in carrying:
                actions.append("DELIVER")
        return actions

    def step(self, action, state=None):
        if state is None:
            state = self._get_state()

        if self.deterministic_mode:
            rng = random.Random(stable_hash((state, action)))
        else:
            rng = self.rng

        pos, waiting_t, carrying_t = state
        waiting = list(waiting_t)
        carrying = Counter(list(carrying_t))

        x, y = pos
        reward = self.step_cost

        if action == "WAIT":
            reward = self.wait_cost
        elif action == "UP" and x > 0:
            x -= 1
        elif action == "DOWN" and x < self.m - 1:
            x += 1
        elif action == "LEFT" and y > 0:
            y -= 1
        elif action == "RIGHT" and y < self.m - 1:
            y += 1

        new_pos = (x, y)

        if new_pos in self.crash_towers:
            carrying = Counter()
            reward = self.crash_penalty

        if action == "PICKUP":
            if new_pos in self.buildings:
                bidx = self.buildings.index(new_pos)
                if waiting[bidx] is not None and len(carrying) < self.capacity:
                    carrying.update([waiting[bidx]])
                    waiting[bidx] = None
                    reward = self.pickup_reward
                else:
                    reward = self.invalid_penalty
            else:
                reward = self.invalid_penalty

        if action == "DELIVER":
            if new_pos in self.buildings:
                bidx = self.buildings.index(new_pos)
                if bidx in carrying:
                    carrying.subtract([bidx])
                    reward = self.deliver_reward
                else:
                    reward = self.invalid_penalty
            else:
                reward = self.invalid_penalty

        reward += sum(self.package_penalty for w in waiting if w is not None)

        if self.spawn_packages and rng.random() < self.package_spawn_probability:
            spawn_choices = [bidx for bidx in self.package_spawn_distribution if waiting[bidx] is None]
            if spawn_choices:
                bidx = rng.choice(spawn_choices)
                destination_choices = [d for d in range(self.num_buildings) if d != bidx]
                waiting[bidx] = rng.choice(destination_choices)

        self.drone_pos = new_pos
        self.waiting = waiting
        self.carrying = carrying

        return self._get_state(), reward

    def reset(self):
        self.drone_pos = self.init_drone_pos
        self.waiting = list(self.init_waiting)
        self.carrying = Counter(list(self.init_carrying))

        return self._get_state()

    def seed(self, seed):
        self.rng = random.Random(seed)

    def get_state(self):
        return (self.drone_pos, tuple(self.waiting), tuple(self.carrying.elements()))
