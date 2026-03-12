import time

from tqdm import tqdm

from src.algorithms.dp.value_iteration import value_iteration, enumerate_reachable_states
from src.algorithms.tabular_rl.q_learning import train_q_learning
from src.algorithms.tabular_rl.q_learning_agent import QLearningAgent
from src.env.drone_env import ACTIONS, DroneEnv
from src.experiments.env_seeds import miniEnvNoSpawn, SEEDS_QL_MINI_NO_SPAWN
from src.policies.policies import GreedyPolicy, RandomPolicy, QLearningPolicy, DictPolicy
from src.utils.reporting import simulate_policy

miniEnvNoSpawn.reset()

print("City map:")
miniEnvNoSpawn.print_grid()
print("\nStart state:", miniEnvNoSpawn.get_state())

agent = QLearningAgent(
    actions=ACTIONS,
    alpha=0.1,
    beta=0.1,
    gamma=0.97,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.995
)

miniEnvNoSpawn_ql_returns = train_q_learning(miniEnvNoSpawn, agent, episodes=1000, max_steps=100)

MAX_STEPS = 50

dp_steps = []
dp_crashes = []
dp_rewards = []
dp_deliveries = []
dp_runtime = 0

ql_returns = []
ql_steps = []
ql_crashes = []
ql_rewards = []
ql_deliveries = []
ql_runtime = 0

greedy_returns = []
random_returns = []

for seed in tqdm(SEEDS_QL_MINI_NO_SPAWN, desc="Running seeds"):
    env = DroneEnv(
        deterministic_mode=True, spawn_packages=False, init_packages=True,
        seed=seed
    )

    # DP RUN
    start = env.reset()
    start_time = time.time()
    states = enumerate_reachable_states(env, start)

    V, pi, _, _ = value_iteration(env, states)

    dp_runtime += time.time() - start_time

    rew, steps, crashes, deliveries = simulate_policy(env, DictPolicy(pi), max_steps=MAX_STEPS)

    dp_steps.append(steps)
    dp_crashes.append(crashes)
    dp_rewards.append(rew)
    dp_deliveries.append(deliveries)

    # QL RUN
    env.reset()
    start_time = time.time()

    agent = QLearningAgent(
        actions=ACTIONS,
        alpha=0.1, beta=0.1, gamma=0.97, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995
    )

    returns = train_q_learning(env, agent, episodes=1000, max_steps=100, verbose=False)

    ql_runtime += time.time() - start_time

    rew, steps, crashes, deliveries = simulate_policy(env, QLearningPolicy(env, agent), max_steps=MAX_STEPS)

    ql_returns.append(returns)
    ql_steps.append(steps)
    ql_crashes.append(crashes)
    ql_rewards.append(rew)
    ql_deliveries.append(deliveries)

    # Baseline RUN
    rew, _, _, _ = simulate_policy(env, GreedyPolicy(env), max_steps=50)
    greedy_returns.append(rew)
    rew, _, _, _ = simulate_policy(env, RandomPolicy(env), max_steps=50)
    random_returns.append(rew)
