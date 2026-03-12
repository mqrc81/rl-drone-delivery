from src.env.drone_env import DroneEnv

SEED_DP_MINI = 200
SEEDS_QL_MINI_NO_SPAWN = range(200, 300)
SEEDS_QL_MINI_DET_SPAWN = range(300, 305)
SEED_DQN_BIG = 100

miniEnvNoSpawn = DroneEnv(deterministic_mode=True, init_packages=True, spawn_packages=False, seed=SEED_DP_MINI)

miniEnvDetSpawn = DroneEnv(deterministic_mode=True, init_packages=False, spawn_packages=True, seed=SEED_DP_MINI)

miniEnvStochSpawn = DroneEnv(deterministic_mode=False, init_packages=False, spawn_packages=True, seed=SEED_DP_MINI)

bigEnvDetSpawn = DroneEnv(deterministic_mode=True, init_packages=False, spawn_packages=True, seed=SEED_DQN_BIG, m=6,
                          num_buildings=6, capacity=3, num_crash_towers=2)

bigEnvStochSpawn = DroneEnv(deterministic_mode=False, init_packages=False, spawn_packages=True, seed=100, m=6,
                            num_buildings=6, capacity=3, num_crash_towers=2)
