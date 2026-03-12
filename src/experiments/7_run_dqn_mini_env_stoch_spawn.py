import numpy as np

from src.algorithms.deep_rl.dqn import train_dqn
from src.algorithms.deep_rl.dqn_agent import DQNAgent
from src.env.drone_env import ACTIONS
from src.experiments.env_seeds import miniEnvStochSpawn
from src.policies.policies import DQNPolicy, GreedyPolicy
from src.utils.reporting import summarize_dqn_run, simulate_policy

miniEnvStochSpawn.reset()

print("City map:")
miniEnvStochSpawn.print_grid()
print("\nStart state:", miniEnvStochSpawn.get_state())

agent = DQNAgent(
    env=miniEnvStochSpawn,
    actions=ACTIONS,
    lr=3e-4,
    buffer_size=100_000,
    epsilon_decay=0.999978,
)

minEnvStochSpawn_dqn_results = train_dqn(
    env=miniEnvStochSpawn,
    agent=agent,
    num_steps=300_000,  # total environment interactions
    max_steps_per_episode=250,  # same horizon as QL
    warmup_steps=1_000,
    train_freq=1,
    eval_every=5_000,
    eval_episodes=5,
    save_path="./dqn_mini_stochspawn_100.pt"
)

summarize_dqn_run(minEnvStochSpawn_dqn_results)

minEnvStochSpawn_dqn_rewards = []
minEnvStochSpawn_dqn_deliveries = []

minEnvStochSpawn_greedy_rewards = []
minEnvStochSpawn_greedy_deliveries = []

eval_seeds = range(1000)
for seed in eval_seeds:
    # DQN
    miniEnvStochSpawn.seed(seed)
    rew, _, _, deliveries = simulate_policy(miniEnvStochSpawn, DQNPolicy(miniEnvStochSpawn, agent), max_steps=250,
                                            expected_deliveries=None, verbose=False)
    minEnvStochSpawn_dqn_rewards.append(rew)
    minEnvStochSpawn_dqn_deliveries.append(deliveries)

    # Greedy
    miniEnvStochSpawn.seed(seed)
    rew, _, _, deliveries = simulate_policy(miniEnvStochSpawn, GreedyPolicy(miniEnvStochSpawn), max_steps=250,
                                            expected_deliveries=None, verbose=False)
    minEnvStochSpawn_greedy_rewards.append(rew)
    minEnvStochSpawn_greedy_deliveries.append(deliveries)

print(np.mean(minEnvStochSpawn_dqn_rewards), np.mean(minEnvStochSpawn_dqn_deliveries))
print(np.mean(minEnvStochSpawn_greedy_rewards), np.mean(minEnvStochSpawn_greedy_deliveries))

print(minEnvStochSpawn_dqn_results.keys())
print(len(minEnvStochSpawn_dqn_results['total_rewards']))
