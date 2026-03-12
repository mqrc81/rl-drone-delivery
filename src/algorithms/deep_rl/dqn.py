from src.algorithms.deep_rl.dqn_agent import DQNAgent


def train_dqn(env,
              agent: DQNAgent,
              num_steps=100_000,  # total env steps
              max_steps_per_episode=200,
              warmup_steps=1000,  # steps before gradient updates
              train_freq=1,  # update frequency (steps)
              target_update_freq=1000,  # sync target net every this many updates
              eval_every=5000,  # run eval every eval_every env steps
              eval_episodes=5,
              save_path=None):
    total_rewards = []
    losses = []
    step = 0
    episode = 0

    state = env.reset()
    episode_reward = 0
    episode_steps = 0

    last_eval_score = None
    updates = 0

    while step < num_steps:
        valid_actions = env.get_valid_actions(state)
        action = agent.select_action(state, valid_actions, eval_mode=False)
        next_state, reward = env.step(action)

        # store transition
        agent.replay.push(state, action, reward, next_state)

        episode_reward += reward
        episode_steps += 1
        step += 1
        agent.total_steps += 1

        # training step
        if step > warmup_steps and step % train_freq == 0:
            loss = agent.compute_td_loss()
            if loss is not None:
                losses.append(loss)
                updates += 1

        # target sync
        agent.maybe_update_target()

        # epsilon decay per step
        agent.epsilon = max(agent.eps_min, agent.epsilon * agent.eps_decay)

        # episode end check
        if episode_steps >= max_steps_per_episode:
            total_rewards.append(episode_reward)
            # reset
            state = env.reset()
            episode_reward = 0
            episode_steps = 0
            episode += 1
        else:
            state = next_state

        # evaluation
        if step % eval_every == 0:
            avg_eval = agent.evaluate(env, eval_episodes, max_steps_per_episode)
            last_eval_score = avg_eval
            print(
                f"{(step * 100 // num_steps):02d}% | Step {step}/{num_steps}  AvgEvalReturn {avg_eval:.2f}  Epsilon {agent.epsilon:.4f}  Replay {len(agent.replay)}")
            # optional save
            if save_path:
                agent.save(save_path)

    return {
        'total_rewards': total_rewards,
        'losses': losses,
        'last_eval_score': last_eval_score
    }
