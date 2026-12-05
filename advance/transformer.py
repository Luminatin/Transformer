import json
import numpy as np
import os
os.makedirs("results", exist_ok=True)
summary = {}
head_rows = []
inter_rows = []

NUM_HEADS = 4
D_MODEL = 32
EPS = 1e-6
TOLERANCE = 1e-12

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

def multi_head_attention(X, W_Q, W_K, W_V, W_O, causal=False, key_mask=None):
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

    if key_mask is not None:
        key_mask = np.asarray(key_mask, dtype=bool)
        assert key_mask.shape == (batch_size, n), "key_mask 形状必须是 (B, n)"
        scores = np.where(key_mask[:, None, None, :], scores, -np.inf)

    assert np.isfinite(scores).any(axis=-1).all(), "存在一行所有键都被屏蔽"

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

def transformer_block(X, W_Q, W_K, W_V, W_O, W1, W2, causal=False, key_mask=None):
    A, head_out, O = multi_head_attention(layer_norm(X), W_Q, W_K, W_V, W_O, causal=causal, key_mask=key_mask)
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

if __name__ == "__main__":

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

            assert np.allclose(A.sum(-1), 1.0, atol=TOLERANCE), "行和必须为 1"
            assert (A >= 0).all(), "权重不能为负"
            if causal:
                future = np.triu(np.ones((n, n), dtype=bool), k=1)
                assert not np.any(A[..., future]), "屏蔽位必须为 0"

            _, O_ref = attention(q0, k0, v0, causal=causal)
            head_error = np.max(np.abs(head_out[0, 0] - O_ref))
            assert head_error < TOLERANCE, f"n={n}, causal={causal}: 多头与单头不一致"

            summary[f"head_err_n{n}_causal{int(causal)}"] = float(head_error)
            head_rows.append((n, "是" if causal else "否", float(head_error)))

            print(
                f"n={n}, causal={causal}, A={A.shape}, head_out={head_out.shape}, "
                f"Y={Y.shape}, Z={Z.shape}, 单头输出最大误差={head_error:.3e}"
            )
            if n == 2:
                print(np.round(A[0, 0], 6))

    n = 8
    X8 = X[:, :n, :]
    P8 = sinusoidal_position_encoding(n, D_MODEL)
    Xn = X[:, :n, :] + P8[None, :, :]
    Xln = layer_norm(Xn)
    Q8, K8, V8 = project(Xln, W_Q, W_K, W_V)
    split = lambda M: M.reshape(2, n, NUM_HEADS, head_dim).transpose(0, 2, 1, 3)
    Qh, Kh, Vh = split(Q8), split(K8), split(V8)
    S8 = Qh @ Kh.swapaxes(-1, -2) / np.sqrt(head_dim)
    A8, head8, Y8, Z8 = transformer_block(Xn, W_Q, W_K, W_V, W_O, W1, W2, causal=True)
    ffn_h = np.maximum(0, layer_norm(Y8) @ W1)

    rows = [
        ("输入 X", X8.shape), ("PE", P8.shape), ("X+PE", Xn.shape),
        ("LN(X)", Xln.shape), ("Q/K/V 分头", Qh.shape), ("S", S8.shape),
        ("A", A8.shape), ("head_out", head8.shape),
        ("拼接", head8.transpose(0, 2, 1, 3).reshape(2, n, D_MODEL).shape),
        ("O", Y8.shape), ("Y", Y8.shape), ("LN(Y)", layer_norm(Y8).shape),
        ("FFN 隐层", ffn_h.shape), ("Z", Z8.shape),
    ]
    for name, shape in rows:
        print(f"{name:<12} {tuple(shape)}")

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
        summary[f"perm_pos{int(use_position)}"] = float(error)
        inter_rows.append(("重排内容", "有位置" if use_position else "无位置", float(error)))

    # 实验二：固定位置编码，只改后四个 token，比较前四个输出。
    cut = 4
    changed = content.copy()
    changed[:, cut:, :] += np.linspace(-2.0, 2.0, D_MODEL)

    for causal in (True, False):
        original = block_output(content, use_position=True, causal=causal)
        modified = block_output(changed, use_position=True, causal=causal)
        error = np.max(np.abs(modified[:, :cut, :] - original[:, :cut, :]))
        print(f"未来干预 causal={causal}, 前四个位置最大误差={error:.6e}")
        summary[f"future_causal{int(causal)}"] = float(error)
        inter_rows.append(("只改第 5–8 个 token",
                        "因果掩码开" if causal else "因果掩码关", float(error)))

    with open("results/tables.md", "w", encoding="utf-8") as f:
        f.write("# 实验结果\n\n## 表 1 张量形状（n=8）\n\n")
        f.write("| 张量 | 形状 |\n| --- | --- |\n")
        for name, shape in rows:
            f.write(f"| {name} | {tuple(shape)} |\n")

        f.write("\n## 表 2 逐头对照\n\n")
        f.write("| n | 因果掩码 | 最大绝对误差 |\n| --- | --- | --- |\n")
        for n_, c, e in head_rows:
            f.write(f"| {n_} | {c} | {e:.3e} |\n")

        f.write("\n## 表 3 干预实验\n\n")
        f.write("| 干预 | 条件 | 数值 |\n| --- | --- | --- |\n")
        for name, cond, e in inter_rows:
            f.write(f"| {name} | {cond} | {e:.3e} |\n")

        f.write("\n## 汇总\n\n")
        for k, v in summary.items():
            f.write(f"- `{k}` = {v:.6e}\n")