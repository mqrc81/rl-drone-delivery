import math


def make_eps_decay(eps_start=1.0, eps_min=0.05, episodes=500_000, target_frac=0.6):
    target_steps = max(1, int(episodes * target_frac))
    decay = math.exp(math.log(eps_min / eps_start) / target_steps)
    return decay
# epsilon_decay = make_eps_decay(episodes=50_000, target_frac=0.6)
# print(epsilon_decay)
