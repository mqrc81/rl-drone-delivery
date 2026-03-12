import random

import numpy as np
import torch
from torch import nn, optim

from src.algorithms.deep_rl.dqn_encoding import encode_state
from src.algorithms.deep_rl.dqn_replay import ReplayBuffer


class MLP_Q(nn.Module):
    def __init__(self, input_dim, output_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, env, actions,
                 lr=3e-4,
                 gamma=0.97,
                 epsilon_decay=0.99993,
                 epsilon_min=0.02,
                 batch_size=64,
                 buffer_size=50000,
                 target_update_freq=1000,
                 device=None,
                 hidden=64):

        self.env = env
        self.actions = actions
        self.n_actions = len(actions)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # --- epsilon-greedy ---
        self.epsilon = 1.0
        self.eps_min = epsilon_min
        self.eps_decay = epsilon_decay
        self.total_steps = 0

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # --- networks ---
        sample_state = env.get_state()
        sample_vec = encode_state(sample_state, env)
        input_dim = sample_vec.shape[0]

        self.policy_net = MLP_Q(input_dim, self.n_actions, hidden).to(self.device)
        self.target_net = MLP_Q(input_dim, self.n_actions, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_size)

    # -------------------------------------------------
    # Action selection (mask invalid actions only here)
    # -------------------------------------------------
    def mask_invalid_q(self, qvals, valid_actions):
        valid_set = set(valid_actions)
        masked = qvals.copy()
        for i, a in enumerate(self.actions):
            if a not in valid_set:
                masked[i] = -1e9
        return masked

    def select_action(self, state, valid_actions, eval_mode=False):
        if (not eval_mode) and (random.random() < self.epsilon):
            return random.choice(valid_actions)

        vec = torch.from_numpy(
            encode_state(state, self.env)
        ).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            qvals = self.policy_net(vec).cpu().numpy()[0]

        qvals_masked = self.mask_invalid_q(qvals, valid_actions)
        return self.actions[int(np.argmax(qvals_masked))]

    def update_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    # -------------------------------------------------
    # Learning step (continuing-task Bellman update)
    # -------------------------------------------------
    def compute_td_loss(self):
        if len(self.replay) < self.batch_size:
            return None

        trans = self.replay.sample(self.batch_size)

        states = torch.from_numpy(
            np.stack([encode_state(s, self.env) for s in trans.state])
        ).float().to(self.device)

        next_states = torch.from_numpy(
            np.stack([encode_state(s, self.env) for s in trans.next_state])
        ).float().to(self.device)

        # build invalid-action mask for next states
        invalid_mask = torch.zeros(
            (self.batch_size, self.n_actions),
            dtype=torch.bool,
            device=self.device
        )
        for i, s in enumerate(trans.next_state):
            valid = set(self.env.get_valid_actions(s))
            for a_idx, a in enumerate(self.actions):
                if a not in valid:
                    invalid_mask[i, a_idx] = True

        actions = torch.tensor(
            [self.actions.index(a) for a in trans.action],
            dtype=torch.int64
        ).to(self.device)

        rewards = torch.tensor(
            trans.reward, dtype=torch.float32
        ).to(self.device)

        # Q(s,a)
        q_sa = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # r + γ max_a' Q_target(s',a')
        with torch.no_grad():
            next_q_all = self.target_net(next_states)
            next_q_all[invalid_mask] = -1e9
            next_q = next_q_all.max(dim=1)[0]
            target = rewards + self.gamma * next_q

        loss = nn.functional.mse_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    # -------------------------------------------------
    # Target network update
    # -------------------------------------------------
    def maybe_update_target(self):
        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # -------------------------------------------------
    # Evaluation
    # -------------------------------------------------
    def evaluate(self, env, episodes=5, max_steps=200):
        returns = []
        for ep in range(episodes):
            state = env.reset()
            total = 0.0
            for t in range(max_steps):
                valid = env.get_valid_actions(state)
                action = self.select_action(state, valid, eval_mode=True)
                state, r = env.step(action)
                total += r
            returns.append(total)
        return float(np.mean(returns))

    # -------------------------------------------------
    # Persistence
    # -------------------------------------------------
    def save(self, path):
        torch.save({
            "policy": self.policy_net.state_dict(),
            "target": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy"])
        self.target_net.load_state_dict(ckpt["target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", self.epsilon)
