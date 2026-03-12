import time

from src.algorithms.dp.policy_iteration import policy_iteration
from src.algorithms.dp.value_iteration import enumerate_reachable_states, value_iteration
from src.experiments.env_seeds import miniEnvNoSpawn
from src.policies.policies import DictPolicy
from src.utils.plotting import plot_vi_convergence, plot_env
from src.utils.reporting import simulate_policy, print_policy_grid

miniEnvNoSpawn.reset()

print("City map:")
miniEnvNoSpawn.print_grid()
print("\nStart state:", miniEnvNoSpawn.get_state())

# enumerate all reachable states deterministically (no spawn)
states = enumerate_reachable_states(miniEnvNoSpawn)
print(f"\nNumber of reachable deterministic states: {len(states)}")

# run value iteration
start_time = time.time()
V_vi, pi_vi, iters_vi, deltas_vi = value_iteration(miniEnvNoSpawn, states, gamma=0.95)
print(f"\nValue iteration converged in {iters_vi} iterations and took {time.time() - start_time:.2f} seconds")

# run policy iteration
start_time = time.time()
V_pi, pi_pi, iters_pi = policy_iteration(miniEnvNoSpawn, states, gamma=0.95)
print(f"Policy iteration converged in {iters_pi} iterations and took {time.time() - start_time:.2f} seconds")

# display policy arrows and heatmap (VI policy)
print("\nGreedy policy (VI) visualized on grid (representative action per cell):")
print_policy_grid(miniEnvNoSpawn, states, pi_vi)
# plot_value_heatmap(miniEnvNoSpawn, states, V_vi)

# simulate following the VI policy from the start (deterministic)
print("\nSimulate policy (VI) from start state (deterministic dynamics):")
simulate_policy(miniEnvNoSpawn, DictPolicy(pi_vi), max_steps=30, verbose=True, expected_deliveries=3)
# show the explicit mapping for the enumerated states
# print("\nState -> Action (selected enumerated states):")
# for s in states:
#     print(f"{s} -> {pi_vi.get(s)}")

plot_vi_convergence(deltas_vi)
plot_env(miniEnvNoSpawn)

plot_vi_convergence(deltas_vi)
