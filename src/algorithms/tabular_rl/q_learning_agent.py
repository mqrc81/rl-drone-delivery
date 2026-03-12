import random
from collections import defaultdict


class QLearningAgent:
    def __init__(self, actions, alpha=0.1, beta=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.actions = actions
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: dict[state][action] = value
        self.Q = defaultdict(lambda: {a: 0.0 for a in self.actions})

        self.Nstate = defaultdict(int)

    def choose_action(self, state, valid_actions):
        """
        ε-greedy action selection
        """
        # Filter actions based on current state's validity
        valid_actions = list(valid_actions)

        # Exploration
        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        # Exploitation: pick argmax Q
        qvals = self.Q[state]
        best = max(valid_actions, key=lambda a: qvals[a])
        return best

    def update(self, state, action, reward, next_state, next_valid_actions):
        q_sa = self.Q[state][action]

        # Max future Q over next state's valid actions
        max_next = max(self.Q[next_state][a] for a in next_valid_actions)

        # Q-Learning target
        target = reward + self.gamma * max_next

        # Update rule
        self.Q[state][action] += self.alpha * (target - q_sa)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
