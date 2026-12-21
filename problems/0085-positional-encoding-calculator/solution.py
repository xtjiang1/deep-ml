import numpy as np

def pos_encoding(position: int, d_model: int):
    # Your code here
    if position == 0 or d_model == 0:
        pos_encoding = -1
    else:
        pos_encoding = np.zeros((position, d_model), dtype=np.float16)
        for pos in range(position):
            for i in range(d_model//2):
                angle = pos / (10000 ** ((2 * i) / d_model))
                pos_encoding[pos, 2 * i] = np.sin(angle)
                pos_encoding[pos, 2 * i + 1] = np.cos(angle)
    return pos_encoding