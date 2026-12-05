# -*- coding: utf-8 -*-
"""绘制三张图：4 头注意力热力图、正弦位置编码图、可见性矩阵。

单独文件，不污染 transformer.py：
    python advance/figures.py
输出：
    figures/attention_heads.png
    figures/position_encoding.png
    figures/visibility.png

依赖：numpy、matplotlib。
"""
import json
import os
import sys

import numpy as np

try:
    import matplotlib
except ModuleNotFoundError:
    raise SystemExit("缺少 matplotlib：先运行  python -m pip install matplotlib")

matplotlib.use("Agg")  # 无显示环境也能存图
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG_DIR = os.path.join(ROOT, "figures")
N = 8

sys.path.insert(0, HERE)
import transformer as T  # noqa: E402  有 __main__ 保护，导入不会跑实验


def find_data():
    for p in (os.path.join(ROOT, "data.json"),
              os.path.join(HERE, "data.json"),
              os.path.abspath("data.json")):
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 data.json：先运行 python advance/gen.py")


def load():
    with open(find_data(), encoding="utf-8") as f:
        d = json.load(f)
    X = np.array(d["X"])
    W = {k: np.array(d[k]) for k in ("W_Q", "W_K", "W_V", "W_O")}
    return X, W


def check_maps(A, causal, tag):
    """画图前先校验：行和、非负、屏蔽位严格 0。"""
    assert np.allclose(A.sum(-1), 1.0, atol=1e-12, rtol=0), f"{tag}: 行和必须为 1"
    assert (A >= 0).all(), f"{tag}: 权重不能为负"
    if causal:
        fut = np.triu(np.ones((N, N), dtype=bool), k=1)
        assert not np.any(A[..., fut]), f"{tag}: 屏蔽位必须为 0"


def check_artist(ax, M, tag):
    """确认画布上挂的就是刚校验过的那张矩阵（没被转置/重采样）。"""
    arr = ax.images[0].get_array()
    data = arr.data if np.ma.isMaskedArray(arr) else arr
    assert np.array_equal(np.asarray(data), M), f"{tag}: 画布数据与 A 不一致"


def bad_color_cmap():
    """viridis 副本，被屏蔽的格子画成深灰。"""
    try:
        cmap = matplotlib.colormaps["viridis"].copy()
    except AttributeError:              # 老版本 matplotlib
        cmap = plt.cm.get_cmap("viridis").copy()
    cmap.set_bad("#1f2937")
    return cmap


def draw_attention(A_free, A_causal, path):
    vmax = max(float(A_free.max()), float(A_causal.max()))
    fut = np.triu(np.ones((N, N), dtype=bool), k=1)
    cmap = bad_color_cmap()

    fig, axes = plt.subplots(2, T.NUM_HEADS, figsize=(13, 6.4),
                             constrained_layout=True)
    im = None
    for row, (A, causal) in enumerate(((A_free, False), (A_causal, True))):
        axes[row, 0].set_ylabel("causal mask" if causal else "no mask", fontsize=12)
        for h in range(T.NUM_HEADS):
            ax = axes[row, h]
            mask = fut if causal else np.zeros((N, N), dtype=bool)
            im = ax.imshow(np.ma.masked_where(mask, A[0, h]), cmap=cmap,
                           vmin=0.0, vmax=vmax, interpolation="nearest")
            check_artist(ax, A[0, h], f"row{row}/head{h + 1}")
            ax.set_title(f"head {h + 1}", fontsize=11)
            ax.set_xticks(range(N))
            ax.set_yticks(range(N))
            ax.tick_params(labelsize=8)

    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="weight")
    fig.suptitle(f"Attention weights A, n={N} (rows = query, cols = key)",
                 fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return vmax


def draw_position_encoding(path, n_pos=64):
    pe = T.sinusoidal_position_encoding(n_pos, T.D_MODEL)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.6),
                                   gridspec_kw={"width_ratios": [1, 1.3]},
                                   constrained_layout=True)

    im = ax0.imshow(pe, aspect="auto", cmap="viridis", vmin=-1, vmax=1,
                    interpolation="nearest")
    ax0.set_xlabel("dimension")
    ax0.set_ylabel("position")
    ax0.set_title("sinusoidal PE")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)

    for d, ls in ((0, "-"), (1, "--"), (10, "-"), (11, "--")):
        ax1.plot(pe[:, d], label=f"dim {d}", linestyle=ls)
    ax1.set_xlabel("position")
    ax1.set_ylabel("value")
    ax1.set_title("selected dimensions")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_visibility(path, n=8):
    """可见性矩阵：谁能看谁。1 = 允许，0 = 被遮。

    注意：这是注意力层面的掩码；MLM 的 [MASK] 是输入层面的遮挡，不是这个。
    """
    full = np.ones((n, n))
    causal = np.tril(np.ones((n, n)))          # 含对角线：可以看自己

    # 自检：因果矩阵的严格上三角必须全 0
    assert np.all(causal[np.triu_indices(n, 1)] == 0)
    assert np.all(np.diag(causal) == 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for ax, M, title in ((axes[0], full, "bidirectional (BERT-like)"),
                         (axes[1], causal, "causal (GPT-like)")):
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("key j")
        ax.set_ylabel("query i")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        for i in range(n):
            for j in range(n):
                ax.text(j, i, "1" if M[i, j] else "0", ha="center", va="center",
                        fontsize=8, color="black" if M[i, j] else "#9ca3af")

    fig.suptitle("Visibility: which keys each query may attend to", fontsize=13)
    note = ("attention-level mask; MLM's [MASK] is an input-level hole, "
            "not a mask")
    if hasattr(fig, "supxlabel"):          # matplotlib >= 3.4
        fig.supxlabel(note, fontsize=9, color="#6b7280")
    else:
        fig.text(0.5, 0.02, note, ha="center", fontsize=9, color="#6b7280")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    X, W = load()

    P = T.sinusoidal_position_encoding(N, T.D_MODEL)
    Xn = T.layer_norm(X[:, :N, :] + P[None, :, :])

    A_free, _, _ = T.multi_head_attention(Xn, W["W_Q"], W["W_K"], W["W_V"],
                                          W["W_O"], causal=False)
    A_causal, _, _ = T.multi_head_attention(Xn, W["W_Q"], W["W_K"], W["W_V"],
                                            W["W_O"], causal=True)

    check_maps(A_free, False, "no-mask")
    check_maps(A_causal, True, "causal")

    p1 = os.path.join(FIG_DIR, "attention_heads.png")
    vmax = draw_attention(A_free, A_causal, p1)

    p2 = os.path.join(FIG_DIR, "position_encoding.png")
    draw_position_encoding(p2)

    p3 = os.path.join(FIG_DIR, "visibility.png")
    draw_visibility(p3)

    print(f"已保存 {p1}")
    print(f"已保存 {p2}")
    print(f"已保存 {p3}")
    print(f"A 范围 [{min(A_free.min(), A_causal.min()):.2e}, {vmax:.3f}]；"
          f"8 个面板的数据与 A 逐位一致。")


if __name__ == "__main__":
    main()
