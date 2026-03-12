# Autonomous Drone Delivery: Planning and Learning in a Discrete Environment

This project investigates an autonomous drone delivery task formulated as a Markov Decision Process (MDP) and compares
how different reinforcement learning methods scale with increasing environment complexity. A discrete grid-based
environment is constructed in which a drone must collect and deliver packages while avoiding obstacles and minimizing
cumulative cost.

Three classes of algorithms are evaluated. Dynamic Programming (DP) methods are applied in small environments to obtain
reference solutions. Tabular Q-learning (QL) is then used as a model-free baseline in settings with tractable state
spaces. Finally, Deep Q-Networks (DQN) are employed in larger and stochastic environments where exact and tabular
methods become impractical.

Environmental complexity is increased through ongoing package arrivals and larger grid sizes, introducing
continuing-task dynamics and substantially expanding the state space. These extensions motivate the use of function
approximation and enable evaluation of scalability and robustness.

The goal of this work is to compare planning, tabular learning, and deep reinforcement learning under progressively more
challenging conditions, highlighting the trade-offs between optimality and computational feasibility.

### Full Report

See full report here: [RL Final Project Report](rl-final-project-report.pdf)

