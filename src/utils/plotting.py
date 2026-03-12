import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches


def plot_vi_convergence(deltas):
    plt.figure(figsize=(5, 3))
    plt.plot(deltas)
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Max Bellman residual")
    plt.title("Value Iteration Convergence")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_value_heatmap(env, states, V):
    s2i = {s: i for i, s in enumerate(states)}
    best_at_pos = {}
    for s in states:
        pos = s[0]
        v = V[s2i[s]]
        if pos not in best_at_pos or v > best_at_pos[pos]:
            best_at_pos[pos] = v
    grid_vals = np.full((env.m, env.m), np.nan)
    for (x, y), v in best_at_pos.items():
        grid_vals[x, y] = v
    plt.figure(figsize=(5, 5))

    # draw buildings, crash towers and drone
    for (x, y) in env.crash_towers:
        plt.text(y, x, "☠", ha="center", va="center", color="red", fontsize=20)
    for (i, (x, y)) in enumerate(env.buildings):
        plt.text(y, x, f"B{i}", ha="center", va="center", color="white", fontsize=16)

    im = plt.imshow(grid_vals, cmap="viridis")
    plt.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    plt.xticks(ticks=range(env.m), labels=range(env.m))
    plt.yticks(ticks=range(env.m), labels=range(env.m))
    plt.colorbar(im, label="Value (max over states at pos)")
    plt.title("Value heatmap")
    plt.show()


def plot_env(env, title=None):
    """
    Static visualization of a DroneEnv instance.
    Intended for reports / PDFs.
    """

    M = env.m  # assuming MxM
    fig, ax = plt.subplots(figsize=(M, M))

    drone_pos, waiting, carrying = env.reset()

    # --- draw grid ---
    for y in range(M):
        for x in range(M):
            rect = patches.Rectangle(
                (x, y), 1, 1,
                linewidth=1,
                edgecolor="black",
                facecolor="#f0f0f0"
            )
            ax.add_patch(rect)

    # --- buildings ---
    for i, pos in enumerate(env.buildings):
        y, x = pos
        rect = patches.Rectangle(
            (x, y), 1, 1,
            facecolor="cornflowerblue",
            edgecolor="black"
        )
        ax.add_patch(rect)

        # building label
        ax.text(
            x + 0.5, y + 0.35,
            f"B{i}",
            ha="center", va="center",
            fontsize=18, fontweight="bold", color="white"
        )

        # waiting packages
        if waiting[i] is not None:
            dest = waiting[i]
            ax.text(
                x + 0.5, y + 0.72,
                f"■→B{dest}",
                ha="center", va="center",
                fontsize=10,
                color="white",
                zorder=5
            )

    # --- crash towers ---
    for (y, x) in env.crash_towers:
        rect = patches.Rectangle(
            (x, y), 1, 1,
            facecolor="firebrick",
            edgecolor="black"
        )
        ax.add_patch(rect)
        ax.text(
            x + 0.5, y + 0.5,
            "⚠︎",
            ha="center", va="center",
            fontsize=20, fontweight="bold", color="white"
        )

    # --- drone ---
    dy, dx = drone_pos
    circle = patches.Circle(
        (dx + 0.5, dy + 0.5),
        0.3,
        facecolor="gold",
        edgecolor="black",
        zorder=10
    )
    ax.add_patch(circle)
    ax.text(
        dx + 0.5, dy + 0.5,
        "✈︎",
        ha="center", va="center",
        fontsize=20,
        zorder=11
    )

    # --- formatting ---
    ax.set_xlim(0, M)
    ax.set_ylim(0, M)
    ax.set_xticks(range(M + 1))
    ax.set_yticks(range(M + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_aspect("equal")
    ax.grid(False)
    ax.yaxis.set_inverted(True)

    if title:
        ax.set_title(title)

    plt.tight_layout()
    plt.show()


def plot_steps(dp_steps, ql_steps):
    # Steps until 3 deliveries
    plt.figure(figsize=(7, 4))
    plt.boxplot([dp_steps, ql_steps], patch_artist=True, labels=["DP", "Q-Learning"])
    plt.title("Steps Until 3 Deliveries")
    plt.ylabel("Steps")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()


def plot_crashes(dp_crashes, ql_crashes):
    # Number of crashes
    plt.figure(figsize=(7, 4))
    plt.boxplot([dp_crashes, ql_crashes], patch_artist=True, labels=["DP", "Q-Learning"])
    plt.title("Crashes per 50-step episode")
    plt.ylabel("Crashes")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()


def plot_rewards(ql_rewards, greedy_rewards):
    # Total rewards after 50 steps
    plt.figure(figsize=(7, 4))
    plt.boxplot([ql_rewards, greedy_rewards], patch_artist=True, labels=["Q-Learning", "Greedy"])
    plt.title("Total Reward After 50 Steps")
    plt.ylabel("Reward")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.show()


def plot_deliveries(dp_deliveries, ql_deliveries):
    # Number of deliveries (sanity check)
    plt.figure(figsize=(7, 4))
    plt.boxplot([dp_deliveries, ql_deliveries], patch_artist=True, labels=["DP", "Q-Learning"])
    plt.title("Deliveries per 50-step episode")
    plt.ylabel("Deliveries")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()


def plot_rewards_bar(rewards_means):
    labels = ["Random", "Greedy", "Q-learning", "DP"]

    plt.figure(figsize=(5, 4))
    bars = plt.bar(labels, rewards_means)

    plt.ylabel("Rewards")
    plt.title("Mean Total Rewards After 50 Steps")

    # annotate values
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.show()


def plot_ql_convergence(episodes, rewards):
    ql_ep = np.array(episodes)  # shape: (seeds, episodes)

    episodes = np.arange(ql_ep.shape[1])
    mean_rewards = ql_ep.mean(axis=0)
    std_rewards = ql_ep.std(axis=0)

    plt.figure(figsize=(5.5, 3.5))

    plt.plot(episodes, mean_rewards, label="Q-learning (mean)")
    plt.fill_between(
        episodes,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.3
    )

    plt.axhline(
        y=np.mean(rewards),
        linestyle="--",
        label="DP optimal (mean)"
    )

    plt.xlabel("Episode")
    plt.ylabel("Episodic return")
    plt.title("Q-learning Convergence")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_multiple_ql_convergence(episodes, rewards):
    def smooth_valid(x, w=200):
        return np.convolve(x, np.ones(w) / w, mode="valid")

    colors = ["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]

    ql_ep = np.array(episodes)
    episodes = np.arange(ql_ep.shape[1])

    mean_curve = ql_ep.mean(axis=0)
    w = 200

    plt.figure(figsize=(5.5, 3.5))

    # individual runs
    for i in range(ql_ep.shape[0]):
        sm = smooth_valid(ql_ep[i], w)
        ep = episodes[w - 1:]  # align x-axis
        plt.plot(ep, sm, alpha=0.4, linewidth=1, color=colors[i])

    # mean curve
    plt.plot(episodes[w - 1:], smooth_valid(mean_curve, w), linewidth=2, color="tab:blue", label="Q-learning (mean)")

    # DP reference
    plt.axhline(y=np.mean(rewards), linestyle="--", linewidth=2, label="DP optimal (mean)")

    plt.margins(y=0.05)

    plt.xlabel("Episode")
    plt.ylabel("Smoothed episodic return")
    plt.title("Q-learning Convergence")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_dqn_vs_greedy(dqn_mean, dqn_deliveries, greedy_mean, greedy_deliveries):
    values = np.array([
        [greedy_mean, dqn_mean],
        [greedy_deliveries, dqn_deliveries],
    ])
    labels = ["Greedy", "DQN"]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), sharey=False)
    colors = ['tab:blue', 'tab:orange']

    axes[0].bar(labels, values[0], color=colors)
    axes[0].set_title("Mean Total Rewards")
    axes[0].set_ylabel("Rewards")
    axes[0].margins(y=0.1)

    for i, v in enumerate(values[0]):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(labels, values[1], color=colors)
    axes[1].set_title("Mean Deliveries")
    axes[1].set_ylabel("Number of Deliveries")
    axes[1].margins(y=0.1)

    for i, v in enumerate(values[1]):
        axes[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Performance of DQN vs Greedy After 250 Steps", fontsize=12)

    plt.tight_layout()
    plt.show()


def plot_dqn_learning_curve(log_text, num_steps):
    eval_returns = list(map(float, re.findall(r"AvgEvalReturn\s+(-?\d+(?:\.\d+)?)", log_text)))
    eval_every = 5000
    eval_steps = list(range(eval_every, num_steps + 1, eval_every))

    plt.figure(figsize=(5.5, 3.5))
    plt.plot(eval_steps, eval_returns, linewidth=2)

    plt.xlabel("Steps")
    plt.ylabel("Greedy evaluation return")
    plt.title("DQN Learning Curve")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_dqn_rewards(means):
    labels = ["DQN", "Q-learning", "DP"]

    plt.figure(figsize=(5, 4))
    bars = plt.bar(labels, means)

    plt.ylabel("Rewards")
    plt.title("Total Rewards After 250 Steps")

    # annotate values
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.show()


def plot_dqn_episode_return_smoothed(rewards):
    # rewards: list of total reward per episode
    rewards = np.array(rewards)

    episodes = np.arange(len(rewards))

    # smoothing (important for proxy curves)
    def moving_average(x, w=50):
        return np.convolve(x, np.ones(w) / w, mode="valid")

    smoothed_rewards = moving_average(rewards, w=50)

    plt.figure(figsize=(5.5, 3.5))
    plt.plot(
        episodes[:len(smoothed_rewards)],
        smoothed_rewards,
        linewidth=2
    )

    plt.xlabel("Episode")
    plt.ylabel("Smoothed episode return")
    plt.title("Training reward trend (proxy learning curve)")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
