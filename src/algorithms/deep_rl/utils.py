def dqn_epsilon_decay(eps_start=1.0, eps_min=0.05, steps=100_000, target_fraction=0.5):
    return (eps_min / eps_start) ** (1 / (steps * target_fraction))
# dqn_epsilon_decay(target_fraction=0.6, eps_min=0.02, steps=100_000)
