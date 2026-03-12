import math


def train_q_learning(env, agent, episodes=2000, max_steps=300, verbose=True):
    returns = []
    log_threshold = episodes // 100

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for t in range(max_steps):
            valid_actions = env.get_valid_actions(state)

            action = agent.choose_action(state, valid_actions)
            next_state, reward = env.step(action)

            next_valid_actions = env.get_valid_actions(next_state)

            agent.Nstate[state] += 1
            bonus = agent.beta / math.sqrt(agent.Nstate[state])
            reward += bonus

            agent.update(state, action, reward, next_state, next_valid_actions)

            total_reward += reward
            state = next_state

        agent.decay_epsilon()
        returns.append(total_reward)

        if verbose and (ep + 1) % log_threshold == 0:
            print(f"{(ep + 1) * 100 // episodes}%", f"({str(ep + 1).zfill(6)}/{episodes})",
                  f"| Eps {agent.epsilon:.2f}", "| Qstates", len(agent.Q), "| Nstates", len(agent.Nstate),
                  "| Mean Rewards", sum(returns[-100:]) // 100)

    return returns
