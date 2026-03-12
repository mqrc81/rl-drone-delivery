def policy_evaluation_iterative(env, states, policy, gamma=0.95, theta=1e-6, max_iters=5000):
    s2i = {s: i for i, s in enumerate(states)}
    V = [0.0] * len(states)
    for _ in range(max_iters):
        delta = 0.0
        V_new = V.copy()
        for i, s in enumerate(states):
            a = policy.get(s, None)
            if a is None:
                continue
            s2, r = env.step(a, state=s)
            v_next = V[s2i[s2]] if s2 in s2i else 0.0
            new_v = r + gamma * v_next
            V_new[i] = new_v
            delta = max(delta, abs(new_v - V[i]))
        V = V_new
        if delta < theta:
            break
    return V


def policy_iteration(env, states, gamma=0.95, max_iter=100):
    s2i = {s: i for i, s in enumerate(states)}
    policy = {}
    for s in states:
        acts = env.get_valid_actions(s)
        policy[s] = acts[0] if acts else None

    it = 0
    for it in range(1, max_iter + 1):
        V = policy_evaluation_iterative(env, states, policy, gamma=gamma)
        stable = True
        for s in states:
            acts = env.get_valid_actions(s)
            if not acts:
                continue
            best_a = None
            best_val = -1e9
            for a in acts:
                s2, r = env.step(a, state=s)
                v_next = V[s2i[s2]] if s2 in s2i else 0.0
                val = r + gamma * v_next
                if val > best_val:
                    best_val = val
                    best_a = a
            if best_a != policy[s]:
                policy[s] = best_a
                stable = False
        if stable:
            break
    return V, policy, it
