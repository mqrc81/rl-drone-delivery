import numpy as np

from src.algorithms.deep_rl.dqn import train_dqn
from src.algorithms.deep_rl.dqn_agent import DQNAgent
from src.env.drone_env import ACTIONS
from src.experiments.env_seeds import bigEnvDetSpawn
from src.policies.policies import DQNPolicy, GreedyPolicy
from src.utils.plotting import plot_env
from src.utils.reporting import summarize_dqn_run, simulate_policy

bigEnvDetSpawn.reset()

print("City map:")
bigEnvDetSpawn.print_grid()
print("\nStart state:", bigEnvDetSpawn.get_state())

plot_env(bigEnvDetSpawn)

agent = DQNAgent(
    env=bigEnvDetSpawn,
    actions=ACTIONS,
    lr=3e-4,
    buffer_size=200_000,
    epsilon_decay=0.999992,
    target_update_freq=2000,
    epsilon_min=0.08,
)

bigEnvDetSpawn_dqn_results = train_dqn(
    env=bigEnvDetSpawn,
    agent=agent,
    num_steps=600_000,
    max_steps_per_episode=250,
    warmup_steps=5_000,
    train_freq=1,
    eval_every=5_000,
    eval_episodes=5,
    save_path="./dqn_big_detspawn_100_.pt"
)

summarize_dqn_run(bigEnvDetSpawn_dqn_results)

bigEnvDetSpawn_dqn_rewards = []
bigEnvDetSpawn_dqn_deliveries = []

bigEnvDetSpawn_greedy_rewards = []
bigEnvDetSpawn_greedy_deliveries = []

# DQN
rew, steps, crashes, deliveries = simulate_policy(bigEnvDetSpawn, DQNPolicy(bigEnvDetSpawn, agent), max_steps=250,
                                                  expected_deliveries=None, verbose=False)
bigEnvDetSpawn_dqn_rewards.append(rew)
bigEnvDetSpawn_dqn_deliveries.append(deliveries)

print("==================================")
print("==================================")

# Greedy
rew, steps, crashes, deliveries = simulate_policy(bigEnvDetSpawn, GreedyPolicy(bigEnvDetSpawn), max_steps=250,
                                                  expected_deliveries=None, verbose=True)
bigEnvDetSpawn_greedy_rewards.append(rew)
bigEnvDetSpawn_greedy_deliveries.append(deliveries)

print("==================================")
print("==================================")

print(np.mean(bigEnvDetSpawn_dqn_rewards), np.mean(bigEnvDetSpawn_dqn_deliveries))
print(np.mean(bigEnvDetSpawn_greedy_rewards), np.mean(bigEnvDetSpawn_greedy_deliveries))
