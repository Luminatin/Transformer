import json
import numpy as np

NUM_HEADS = 4
D_MODEL = 32
EPS = 1e-6
TOLERANCE = 1e-6

def project(X, W_Q, W_K, W_V):
    # 线性投影：检查维度后计算 Q、K、V
    return X @ W_Q, X @ W_K, X @ W_V


def softmax_rows(S):
    # 逐行 softmax，先减每行最大值避免指数溢出
    S = S - S.max(axis=-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)


def causal_mask(n):
    # 因果掩码：第 i 行屏蔽 j > i 的位置
    mask = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mask[i, j] = -np.inf
    return mask


def attention(Q, K, V, causal=False):
    # 缩放点积注意力，返回权重 A 与输出 O
    d_k = Q.shape[1]
    S = Q @ K.T / np.sqrt(d_k)
    if causal:
        S = S + causal_mask(Q.shape[0])
    A = softmax_rows(S)
    return A, A @ V

def multi_head_attention(X, W_Q, W_K, W_V, W_O, causal=False):
    batch_size, n, d_model = X.shape
    head_dim = d_model // NUM_HEADS

    Q, K, V = project(X, W_Q, W_K, W_V)

    def split_heads(projected):
        # (batch, token, 32) → (batch, token, head, 8) → (batch, head, token, 8)
        return projected.reshape(batch_size, n, NUM_HEADS, head_dim).transpose(0, 2, 1, 3)

    Q, K, V = (split_heads(matrix) for matrix in (Q, K, V))

    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(head_dim)
    if causal:
        scores = scores + causal_mask(n)

    A = softmax_rows(scores)  # (batch, head, query, key)
    head_out = A @ V          # (batch, head, token, head_dim)

    # 先把 token 轴移回前面，再拼接同一个 token 的四头输出。
    combined = head_out.transpose(0, 2, 1, 3).reshape(batch_size, n, d_model)
    O = combined @ W_O
    return A, head_out, O

def layer_norm(X, eps=EPS):
    mean = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)
    return (X - mean) / np.sqrt(var + eps)

def FFN(X, W1, W2):
    # 前馈网络，两个线性层，中间有 ReLU 激活
    return np.maximum(0, X @ W1) @ W2

def transformer_block(X, W_Q, W_K, W_V, W_O, W1, W2, causal=False):
    A, head_out, O = multi_head_attention(layer_norm(X), W_Q, W_K, W_V, W_O, causal=causal)
    Y = X + O
    ffn_out = FFN(layer_norm(Y), W1, W2)
    Z = Y + ffn_out
    return A, head_out, Y, Z

def sinusoidal_position_encoding(n, d_model):
    # 生成正弦位置编码矩阵 (n, d_model)
    positions = np.arange(n)[:, None]       # (n, 1)
    dims = np.arange(d_model)               # (d_model,)
    angles = positions / (10000.0 ** (2 * (dims // 2) / d_model))
    return np.where(dims % 2 == 0, np.sin(angles), np.cos(angles))

def show(name, M):
    # 打印名称、形状与数值
    print(name, "shape =", M.shape)
    print(np.round(M, 6))
    print()

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

X = np.array(data["X"])
W_Q = np.array(data["W_Q"])
W_K = np.array(data["W_K"])
W_V = np.array(data["W_V"])
W_O = np.array(data["W_O"])
W1 = np.array(data["W1"])
W2 = np.array(data["W2"])

head_dim = D_MODEL // NUM_HEADS
for n in (1, 2, 8):
    content = X[:, :n, :]                        # (2, n, 32)
    P = sinusoidal_position_encoding(n, D_MODEL) # (n, 32)
    X_n = content + P[None, :, :]                 # (2, n, 32)
    q0, k0, v0 = project(
        layer_norm(X_n[0]), W_Q[:, :head_dim], W_K[:, :head_dim], W_V[:, :head_dim]
    )

    for causal in (False, True):
        A, head_out, Y, Z = transformer_block(
            X_n, W_Q, W_K, W_V, W_O, W1, W2, causal=causal
        )
        if causal:
            row, col = np.triu_indices(n, k=1)

        A_ref, O_ref = attention(q0, k0, v0, causal=causal)
        head_error = np.max(np.abs(head_out[0, 0] - O_ref))

        print(
            f"n={n}, causal={causal}, A={A.shape}, head_out={head_out.shape}, "
            f"Y={Y.shape}, Z={Z.shape}, 单头输出最大误差={head_error:.3e}"
        )
        if n == 2:
            print(np.round(A[0, 0], 6))

content = X[:, :8, :]
P = sinusoidal_position_encoding(8, D_MODEL)[None, :, :]

def block_output(tokens, *, use_position, causal):
    inputs = tokens + P if use_position else tokens
    _, _, _, Z = transformer_block(
        inputs, W_Q, W_K, W_V, W_O, W1, W2, causal=causal
    )
    return Z

# 实验一：关闭因果掩码，只打乱 token 内容。
perm = np.array([3, 0, 7, 1, 6, 2, 5, 4])
for use_position in (False, True):
    original = block_output(content, use_position=use_position, causal=False)
    shuffled = block_output(
        content[:, perm, :], use_position=use_position, causal=False
    )
    error = np.max(np.abs(shuffled - original[:, perm, :]))
    print(f"重排实验 use_position={use_position}, 最大误差={error:.6e}")

# 实验二：固定位置编码，只改后四个 token，比较前四个输出。
cut = 4
changed = content.copy()
changed[:, cut:, :] += np.linspace(-2.0, 2.0, D_MODEL)

for causal in (True, False):
    original = block_output(content, use_position=True, causal=causal)
    modified = block_output(changed, use_position=True, causal=causal)
    error = np.max(np.abs(modified[:, :cut, :] - original[:, :cut, :]))
    print(f"未来干预 causal={causal}, 前四个位置最大误差={error:.6e}")