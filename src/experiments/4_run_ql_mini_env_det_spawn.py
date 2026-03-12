import time

from tqdm import tqdm

from src.algorithms.dp.value_iteration import enumerate_reachable_states, value_iteration
from src.algorithms.tabular_rl.q_learning import train_q_learning
from src.algorithms.tabular_rl.q_learning_agent import QLearningAgent
from src.env.drone_env import ACTIONS, DroneEnv
from src.experiments.env_seeds import miniEnvDetSpawn, SEEDS_QL_MINI_DET_SPAWN
from src.policies.policies import QLearningPolicy, DictPolicy, GreedyPolicy, RandomPolicy
from src.utils.reporting import simulate_policy

miniEnvDetSpawn.reset()

print("City map:")
miniEnvDetSpawn.print_grid()
print("\nStart state:", miniEnvDetSpawn.get_state())

agent = QLearningAgent(
    actions=ACTIONS,
    alpha=0.1,
    beta=0.1,
    gamma=0.97,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.9995
)

miniEnvDetSpawn_ql_returns = train_q_learning(miniEnvDetSpawn, agent, episodes=10000, max_steps=250)

print("\nLearned", len(agent.Q), "states")

rew, steps, crashes, deliveries = simulate_policy(miniEnvDetSpawn, QLearningPolicy(miniEnvDetSpawn, agent),
                                                  max_steps=250, verbose=True, expected_deliveries=None)
print(rew, steps, crashes, deliveries)

MAX_STEPS = 250

dp_rewards = []
dp_deliveries = []
dp_runtime = 0

ql_episodes = []
ql_rewards = []
ql_deliveries = []
ql_runtime = 0

greedy_rewards = []
random_rewards = []

for seed in tqdm(SEEDS_QL_MINI_DET_SPAWN, desc="Running seeds"):
    env = DroneEnv(
        deterministic_mode=True, spawn_packages=True, init_packages=False,
        seed=seed
    )

    # DP RUN
    start = env.reset()
    start_time = time.time()
    states = enumerate_reachable_states(env, start)

    V, pi, _, _ = value_iteration(env, states)

    dp_runtime += time.time() - start_time

    rew, _, _, deliveries = simulate_policy(env, DictPolicy(pi), max_steps=MAX_STEPS, expected_deliveries=None)

    dp_rewards.append(rew)
    dp_deliveries.append(deliveries)

    # QL RUN
    env.reset()
    start_time = time.time()

    agent = QLearningAgent(
        actions=ACTIONS,
        alpha=0.1, beta=0.1, gamma=0.97, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995
    )

    episodes = train_q_learning(env, agent, episodes=10_000, max_steps=MAX_STEPS, verbose=False)

    ql_runtime += time.time() - start_time

    rew, _, _, deliveries = simulate_policy(env, QLearningPolicy(env, agent), max_steps=MAX_STEPS,
                                            expected_deliveries=None)

    ql_episodes.append(episodes)
    ql_rewards.append(rew)
    ql_deliveries.append(deliveries)

    # Baseline RUN
    rew, _, _, _ = simulate_policy(env, GreedyPolicy(env), max_steps=MAX_STEPS)
    greedy_rewards.append(rew)
    rew, _, _, _ = simulate_policy(env, RandomPolicy(env), max_steps=MAX_STEPS)
    random_rewards.append(rew)
