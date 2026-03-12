import numpy as np


def simulate_policy(env, policy, max_steps=50, expected_deliveries=3, verbose=False):
    s = env.reset()
    total_reward = 0
    crashes = 0
    deliveries = 0

    for t in range(max_steps):
        a = policy.get(s)
        s2, r = env.step(a)
        total_reward += r
        # detect crash
        if env.drone_pos in env.crash_towers:
            crashes += 1
        # detect delivery
        _, waiting, carry = s2
        if r > 0 and a == "DELIVER":
            deliveries += 1
        s = s2
        if verbose:
            print(s, "→", a, f"[{r}]")
        if expected_deliveries is not None and deliveries >= expected_deliveries:
            return total_reward, t + 1, crashes, deliveries

    return total_reward, max_steps, crashes, deliveries


def print_policy_grid(env, states, policy):
    # choose representative action per grid cell (prefer state with no waiting and no carry if present)
    pos_to_action = {}
    for s in states:
        pos = s[0]
        # prefer states with some waiting/carry to pick representative? keep first seen
        if pos not in pos_to_action:
            pos_to_action[pos] = policy.get(s, None)

    arrows = {"WAIT": "○", "UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→", "PICKUP": "P", "DELIVER": "D", None: "·"}
    for i in range(env.m):
        row = ""
        for j in range(env.m):
            act = pos_to_action.get((i, j), None)
            row += arrows.get(act, "?") + " "
        print(row)


def summarize_dqn_run(results):
    rewards = np.array(results["total_rewards"])
    losses = np.array(results["losses"])
    final_eval = results["last_eval_score"]

    print("=== DQN Training Summary ===\n")

    # --- Training stability ---
    if len(losses) > 0:
        print(f"Loss statistics:")
        print(f"  Mean loss: {losses.mean():.4f}")
        print(f"  Std  loss: {losses.std():.4f}")
        print(f"  Final loss: {losses[-1]:.4f}\n")
    else:
        print("No losses recorded (training may not have started).\n")

    # --- Episode rewards (training signal, not evaluation) ---
    if len(rewards) > 0:
        print(f"Training episode returns:")
        print(f"  Mean: {rewards.mean():.2f}")
        print(f"  Std:  {rewards.std():.2f}")
        print(f"  Max:  {rewards.max():.2f}\n")
    else:
        print("No episode rewards recorded.\n")

    # --- Evaluation performance (most important) ---
    print(f"Final greedy evaluation return: {final_eval:.2f}\n")

    # --- High-level qualitative verdict ---
    if final_eval > 0:
        print("Interpretation:")
        print("  ✓ Agent learned a non-trivial policy.")
        if rewards.mean() > 0:
            print("  ✓ Training signal is consistently positive.")
        if losses.std() < losses.mean():
            print("  ✓ Learning appears stable (loss variance moderate).")
    else:
        print("Interpretation:")
        print("  ✗ Agent failed to learn a meaningful policy.")

    print("\n===============================================")
