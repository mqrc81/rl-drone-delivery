import numpy as np


def encode_state(state, env):
    """
    state = (pos, waiting_tuple, carry_tuple)
    Returns 1D numpy float32 array
    """
    pos, waiting, carrying = state
    m = env.m
    B = env.num_buildings
    C = env.capacity

    # --- drone position: normalized to [0, 1] ---
    x, y = pos
    pos_vec = np.array([x / float(max(1, m - 1)), y / float(max(1, m - 1)), ], dtype=np.float32)

    # --- waiting packages ---
    # 0.0 = no package
    # (dest + 1) / B = package addressed to building dest
    waiting_vec = np.zeros(B, dtype=np.float32)
    for i in range(B):
        w = waiting[i]
        if w is not None:
            waiting_vec[i] = (w + 1) / float(B)

    # --- carried packages ---
    # counts per destination, normalized by capacity
    carrying_vec = np.zeros(B, dtype=np.float32)
    for dest in carrying:
        carrying_vec[dest] += 1.0

    if C > 0:
        carrying_vec /= float(C)

    return np.concatenate([pos_vec, waiting_vec, carrying_vec]).astype(np.float32)
