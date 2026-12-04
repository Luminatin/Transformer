import math
import random

random.seed(42)  # 每次重新运行，生成同一套数字

def matrix(rows, cols, scale = 1.0):
    return [
        [random.uniform(-1, 1) * scale for j in range(cols)]
        for i in range(rows)
    ]

X = [matrix(8, 32) for b in range(2)]

W_Q = matrix(32, 32, math.sqrt(3 / 32))
W_K = matrix(32, 32, math.sqrt(3 / 32))
W_V = matrix(32, 32, math.sqrt(3 / 32))
W_O = matrix(32, 32, math.sqrt(3 / 32))
W1 = matrix(32, 64, math.sqrt(3 / 32))
W2 = matrix(64, 32, math.sqrt(3 / 64))

import json

data = {
    "X": X,
    "W_Q": W_Q,
    "W_K": W_K,
    "W_V": W_V,
    "W_O": W_O,
    "W1": W1,
    "W2": W2,
}

with open("data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)