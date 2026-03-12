from src.algorithms.deep_rl.dqn import train_dqn
from src.algorithms.deep_rl.dqn_agent import DQNAgent
from src.env.drone_env import ACTIONS
from src.experiments.env_seeds import miniEnvDetSpawn
from src.policies.policies import DQNPolicy
from src.utils.reporting import summarize_dqn_run, simulate_policy

agent = DQNAgent(
    env=miniEnvDetSpawn,
    actions=ACTIONS,
    lr=3e-4,
    buffer_size=100_000,
    epsilon_decay=0.999978,
)

minEnvDetSpawn_dqn_results = train_dqn(
    env=miniEnvDetSpawn,
    agent=agent,
    num_steps=300_000,  # total environment interactions
    max_steps_per_episode=250,  # same horizon as QL
    warmup_steps=1_000,
    train_freq=1,
    eval_every=5_000,
    eval_episodes=5,
    save_path="./dqn_mini_detspawn_100_2.pt"
)

summarize_dqn_run(minEnvDetSpawn_dqn_results)

miniEnvDetSpawn.reset()
minEnvDetSpawn_dqn_rewards, minEnvDetSpawn_dqn_steps, minEnvDetSpawn_dqn_crashes, minEnvDetSpawn_dqn_deliveries = simulate_policy(
    miniEnvDetSpawn, DQNPolicy(miniEnvDetSpawn, agent), max_steps=250, expected_deliveries=None, verbose=True)
print(minEnvDetSpawn_dqn_rewards, minEnvDetSpawn_dqn_steps, minEnvDetSpawn_dqn_crashes, minEnvDetSpawn_dqn_deliveries)

print(minEnvDetSpawn_dqn_results.keys())
print(len(minEnvDetSpawn_dqn_results['total_rewards']))

num_steps = 300_000
steps_per_episode = 250
