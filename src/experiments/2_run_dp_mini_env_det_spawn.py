import time

from src.algorithms.dp.policy_iteration import policy_iteration
from src.algorithms.dp.value_iteration import enumerate_reachable_states, value_iteration
from src.experiments.env_seeds import miniEnvDetSpawn
from src.policies.policies import DictPolicy
from src.utils.reporting import simulate_policy

miniEnvDetSpawn.reset()

print("City map:")
miniEnvDetSpawn.print_grid()
print("\nStart state:", miniEnvDetSpawn.get_state())

# enumerate all reachable states deterministically (no spawn)
states = enumerate_reachable_states(miniEnvDetSpawn)
print(f"\nNumber of reachable deterministic states: {len(states)}")

# run value iteration
start_time = time.time()
V_vi, pi_vi, iters_vi, deltas_vi = value_iteration(miniEnvDetSpawn, states, gamma=0.95)
print(f"\nValue iteration converged in {iters_vi} iterations and took {time.time() - start_time:.2f} seconds")

# run policy iteration
start_time = time.time()
V_pi, pi_pi, iters_pi = policy_iteration(miniEnvDetSpawn, states, gamma=0.95)
print(f"Policy iteration converged in {iters_pi} iterations and took {time.time() - start_time:.2f} seconds")

# display policy arrows and heatmap (VI policy)
print("\nGreedy policy (VI) visualized on grid (representative action per cell):")
# print_policy_grid(miniEnvDetSpawn, states, pi_vi)
# plot_value_heatmap(miniEnvDetSpawn, states, V_vi)

# simulate following the VI policy from the start (deterministic)
# print("\nSimulate policy (VI) from start state (deterministic dynamics):")
# hist, delivered = simulate_policy(miniEnvDetSpawn, pi_vi, max_steps=30, verbose=True)

simulate_policy(miniEnvDetSpawn, DictPolicy(pi_vi), max_steps=250, verbose=True, expected_deliveries=None)
