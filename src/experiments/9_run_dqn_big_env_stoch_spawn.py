import numpy as np

from src.algorithms.deep_rl.dqn import train_dqn
from src.algorithms.deep_rl.dqn_agent import DQNAgent
from src.env.drone_env import ACTIONS
from src.experiments.env_seeds import bigEnvStochSpawn
from src.policies.policies import DQNPolicy, GreedyPolicy
from src.utils.plotting import plot_env, plot_dqn_vs_greedy
from src.utils.reporting import summarize_dqn_run, simulate_policy

bigEnvStochSpawn.reset()

print("City map:")
bigEnvStochSpawn.print_grid()
print("\nStart state:", bigEnvStochSpawn.get_state())

plot_env(bigEnvStochSpawn)

agent = DQNAgent(
    env=bigEnvStochSpawn,
    actions=ACTIONS,
    lr=3e-4,
    buffer_size=200_000,
    epsilon_decay=0.999992,
    target_update_freq=2000,
    epsilon_min=0.08,
)

bigEnvStochSpawn_dqn_results = train_dqn(
    env=bigEnvStochSpawn,
    agent=agent,
    num_steps=600_000,
    max_steps_per_episode=250,
    warmup_steps=5_000,
    train_freq=1,
    eval_every=5_000,
    eval_episodes=5,
    save_path="./dqn_big_stochspawn_100.pt"
)

summarize_dqn_run(bigEnvStochSpawn_dqn_results)

bigEnvStochSpawn_dqn_rewards = []
bigEnvStochSpawn_dqn_deliveries = []
bigEnvStochSpawn_dqn_crashes = []

bigEnvStochSpawn_greedy_rewards = []
bigEnvStochSpawn_greedy_deliveries = []
bigEnvStochSpawn_greedy_crashes = []

eval_seeds = range(1000)
for seed in eval_seeds:
    # DQN
    bigEnvStochSpawn.seed(seed)
    rew, _, crashes, deliveries = simulate_policy(bigEnvStochSpawn, DQNPolicy(bigEnvStochSpawn, agent), max_steps=250,
                                                  expected_deliveries=None, verbose=False)
    bigEnvStochSpawn_dqn_rewards.append(rew)
    bigEnvStochSpawn_dqn_deliveries.append(deliveries)
    bigEnvStochSpawn_dqn_crashes.append(crashes)

    # Greedy
    bigEnvStochSpawn.seed(seed)
    rew, _, crashes, deliveries = simulate_policy(bigEnvStochSpawn, GreedyPolicy(bigEnvStochSpawn), max_steps=250,
                                                  expected_deliveries=None, verbose=False)
    bigEnvStochSpawn_greedy_rewards.append(rew)
    bigEnvStochSpawn_greedy_deliveries.append(deliveries)
    bigEnvStochSpawn_greedy_crashes.append(crashes)

print(np.mean(bigEnvStochSpawn_dqn_rewards), np.mean(bigEnvStochSpawn_dqn_deliveries),
      np.mean(bigEnvStochSpawn_dqn_crashes))
print(np.mean(bigEnvStochSpawn_greedy_rewards), np.mean(bigEnvStochSpawn_greedy_deliveries),
      np.mean(bigEnvStochSpawn_greedy_crashes))

plot_dqn_vs_greedy(np.mean(bigEnvStochSpawn_dqn_rewards), np.mean(bigEnvStochSpawn_dqn_deliveries),
                   np.mean(bigEnvStochSpawn_greedy_rewards), np.mean(bigEnvStochSpawn_greedy_deliveries))
