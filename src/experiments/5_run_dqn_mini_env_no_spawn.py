from src.algorithms.deep_rl.dqn import train_dqn
from src.algorithms.deep_rl.dqn_agent import DQNAgent
from src.env.drone_env import ACTIONS
from src.experiments.env_seeds import miniEnvNoSpawn
from src.policies.policies import DQNPolicy
from src.utils.reporting import summarize_dqn_run, simulate_policy

agent = DQNAgent(
    env=miniEnvNoSpawn,
    actions=ACTIONS,
    lr=3e-4,
    buffer_size=50_000,
)

minEnvNoSpawn_dqn_results = train_dqn(
    env=miniEnvNoSpawn,
    agent=agent,
    num_steps=100_000,  # total environment interactions
    max_steps_per_episode=100,  # same horizon as QL
    warmup_steps=1_000,
    train_freq=1,
    eval_every=5_000,
    eval_episodes=5,
    save_path="./dqn_mini_nospawn_100.pt"
)

summarize_dqn_run(minEnvNoSpawn_dqn_results)

miniEnvNoSpawn.reset()
minEnvNoSpawn_dqn_rewards, minEnvNoSpawn_dqn_steps, minEnvDetSpawn_dqn_crashes, minEnvDetSpawn_dqn_deliveries = simulate_policy(
    miniEnvNoSpawn, DQNPolicy(miniEnvNoSpawn, agent), max_steps=50, verbose=True, expected_deliveries=3)
print(minEnvNoSpawn_dqn_rewards, minEnvNoSpawn_dqn_steps, minEnvDetSpawn_dqn_crashes, minEnvDetSpawn_dqn_deliveries)
