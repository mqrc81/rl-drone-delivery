from collections import deque


def enumerate_reachable_states(env, start_state=None):
    """
    BFS enumerate all states reachable via deterministic actions from start_state,
    using strict (structural) valid actions to keep DP consistent.
    """
    if start_state is None:
        start_state = env.get_state()
    q = deque([start_state])
    seen = {start_state}
    while q:
        s = q.popleft()
        actions = env.get_valid_actions(s)
        for a in actions:
            s2, _ = env.step(a, state=s)
            if s2 not in seen:
                seen.add(s2)
                q.append(s2)
    return list(seen)


def value_iteration(env, states, gamma=0.95, theta=1e-6, max_iters=5000):
    s2i = {s: i for i, s in enumerate(states)}
    V = [0.0] * len(states)

    deltas = []

    for it in range(1, max_iters + 1):
        delta = 0.0
        V_new = V.copy()

        for i, s in enumerate(states):
            acts = env.get_valid_actions(s)
            if not acts:
                continue

            best = -1e9
            for a in acts:
                s2, r = env.step(a, state=s)
                v_next = V[s2i[s2]] if s2 in s2i else 0.0
                val = r + gamma * v_next
                best = max(best, val)

            V_new[i] = best
            delta = max(delta, abs(V_new[i] - V[i]))

        V = V_new
        deltas.append(delta)

        if delta < theta:
            break

    # extract greedy policy
    policy = {}
    for i, s in enumerate(states):
        acts = env.get_valid_actions(s)
        if not acts:
            policy[s] = None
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

        policy[s] = best_a

    return V, policy, it, deltas
