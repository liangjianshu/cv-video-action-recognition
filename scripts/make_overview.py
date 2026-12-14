"""报告主图（Figure 1）：方法总览 + "为什么顺序重要"示意。

    python scripts/make_overview.py      # 输出 report/figures/overview.pdf / .png

上半部分是流水线（冻结骨干提取一次并缓存 → 采样 n 帧 → 时序融合 → 线性分类），
用真实的 HMDB51 帧（需要本地视频；没有时用灰色占位）。下半部分用小人示意坐下 / 站起来：
平均池化看到的是同一组姿态，无法区分；加时间嵌入的 Transformer 看到顺序。
数字取自报告 Table 4 与 §4.3，改动结果后请同步这里的常量。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
CLIP_VIDEO = ROOT / "data/hmdb51/hmdb51/sit/CharlieAndTheChocolateFactory_sit_f_nm_np1_fr_med_3.avi"

# 报告中的数字（Table 4、§4.3）
MEAN_TOP1, TF_TOP1 = 71.57, 74.93
MEAN_SITSTAND, TF_SITSTAND = 22, 5

# ---------------------------------------------------------------- 样式

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
    if (FONT_DIR / name).exists():
        font_manager.fontManager.addfont(str(FONT_DIR / name))

INK = "#1f2328"
INK_2 = "#59636e"
LINE = "#8c959f"
PANEL = "#f6f8fa"
FROZEN = "#257de0"        # 冻结部分：冷色
FROZEN_BG = "#e8f1fd"
TRAIN = "#e8590c"         # 训练部分：暖色
TRAIN_BG = "#fff1e6"
PICK = "#257de0"
GOOD = "#0a7a1f"
CRITICAL = "#d03b3b"
POSE = ["#9dc8f7", "#338ced", "#0f4a96"]   # 三种姿态：站 → 半蹲 → 坐（同一色相由浅到深）

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 7,
    "text.color": INK,
    "pdf.fonttype": 42,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
})


# ---------------------------------------------------------------- 基本图形


def box(ax, x, y, w, h, fc, ec, lw=0.8, r=0.06, z=1, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=LINE, lw=1.0, z=3, style="-|>", ms=6, conn=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=conn or "arc3"))


def snowflake(ax, x, y, r, color=FROZEN, lw=0.9):
    for k in range(6):
        a = np.pi / 2 + k * np.pi / 3
        dx, dy = np.cos(a), np.sin(a)
        ax.plot([x, x + r * dx], [y, y + r * dy], color=color, lw=lw, solid_capstyle="round", zorder=6)
        for s in (-1, 1):  # 枝杈
            b = a + s * np.pi / 4
            px, py = x + 0.6 * r * dx, y + 0.6 * r * dy
            ax.plot([px, px + 0.32 * r * np.cos(b)], [py, py + 0.32 * r * np.sin(b)],
                    color=color, lw=lw * 0.8, solid_capstyle="round", zorder=6)


def flame(ax, x, y, s, color=TRAIN):
    """一个小火苗：表示参与训练的模块。(x, y) 为底部中心，s 为高度。"""
    shape = [(0, 0), (-0.42, 0.08), (-0.40, 0.48), (-0.12, 0.62), (-0.18, 0.86), (0.05, 1.0),
             (0.05, 0.78), (0.30, 0.70), (0.40, 0.42), (0.42, 0.12), (0, 0)]
    codes = [MPath.MOVETO] + [MPath.CURVE4] * 9 + [MPath.CLOSEPOLY]
    outer = [(x + s * a, y + s * b) for a, b in shape]
    inner = [(x + s * a * 0.55, y + s * (b * 0.55 + 0.02)) for a, b in shape]
    ax.add_patch(PathPatch(MPath(outer, codes), fc=color, ec="none", zorder=6))
    ax.add_patch(PathPatch(MPath(inner, codes), fc="#ffd8a8", ec="none", zorder=7))


def badge(ax, x, y, text, fc, ec, color, w=None, h=0.15, fs=6.6, weight="bold"):
    w = w or 0.07 * len(text) + 0.12
    box(ax, x, y, w, h, fc, ec, lw=0.6, r=0.06, z=5)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            weight=weight, zorder=6)
    return w


def person(ax, x, y, pose, h=0.42, color=INK, lw=1.4, chair=True):
    """小人：stand / mid / sit。(x, y) 为脚下中心，h 为站立身高。"""
    P = {
        "stand": dict(head=(0.00, 0.89), neck=(0.00, 0.78), hip=(0.00, 0.46),
                      knee=(0.02, 0.23), foot=(0.03, 0.00), hand=(0.06, 0.48)),
        "mid":   dict(head=(0.17, 0.70), neck=(0.12, 0.61), hip=(-0.10, 0.40),
                      knee=(0.12, 0.25), foot=(0.06, 0.00), hand=(0.26, 0.44)),
        "sit":   dict(head=(-0.06, 0.73), neck=(-0.06, 0.62), hip=(-0.10, 0.31),
                      knee=(0.17, 0.31), foot=(0.17, 0.00), hand=(0.15, 0.36)),
    }[pose]
    def pt(k):
        return x + h * P[k][0], y + h * P[k][1]
    if chair:
        seat_y = y + h * 0.27
        cx0, cx1 = x - h * 0.27, x + h * 0.05
        kw = dict(color="#c9d1d9", lw=lw * 0.9, solid_capstyle="round", zorder=4)
        ax.plot([cx0, cx1], [seat_y, seat_y], **kw)
        ax.plot([cx0, cx0], [y, y + h * 0.66], **kw)
        ax.plot([cx1, cx1], [y, seat_y], **kw)
    kw = dict(color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    for a, b in [("neck", "hip"), ("hip", "knee"), ("knee", "foot"), ("neck", "hand")]:
        (xa, ya), (xb, yb) = pt(a), pt(b)
        ax.plot([xa, xb], [ya, yb], **kw)
    hx, hy = pt("head")
    ax.add_patch(Circle((hx, hy), h * 0.085, fc=color, ec="none", zorder=5))


def frames_from_video(n):
    if not CLIP_VIDEO.exists():
        return None
    from actionrec.data.video import decode_frames
    from actionrec.sampling.samplers import uniform
    f = decode_frames(CLIP_VIDEO)
    return f, [f[i] for i in uniform(len(f), n, False, None)]


# ---------------------------------------------------------------- 主图


def main() -> None:
    W, H = 7.0, 2.44
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    got = frames_from_video(8)
    thumbs = got[1] if got else [np.full((224, 224, 3), 200, np.uint8)] * 8

    # ============ 上半：流水线 ============
    top_y0, top_y1 = 1.20, 2.42
    # 两个阶段的底板
    box(ax, 0.02, top_y0, 3.13, top_y1 - top_y0, FROZEN_BG, "none", r=0.08, z=0)
    box(ax, 3.25, top_y0, 3.73, top_y1 - top_y0, TRAIN_BG, "none", r=0.08, z=0)
    snowflake(ax, 0.16, top_y1 - 0.11, 0.055)
    ax.text(0.26, top_y1 - 0.11, "Stage 1  ·  extract once, frozen & cached", fontsize=7.2, weight="bold",
            color=FROZEN, va="center")
    flame(ax, 3.37, top_y1 - 0.165, 0.11)
    ax.text(3.47, top_y1 - 0.11, "Stage 2  ·  lightweight head, retrained in seconds", fontsize=7.2,
            weight="bold", color=TRAIN, va="center")

    cy = 1.74  # 流水线中线

    # (1) 输入视频：错开叠放的胶片帧
    fw = 0.40
    for k, j in enumerate([0, 2, 4, 7]):
        x0, y0 = 0.13 + 0.075 * k, cy - 0.20 - 0.06 * k + 0.14
        ax.add_patch(Rectangle((x0 - 0.015, y0 - 0.015), fw + 0.03, fw + 0.03, fc=INK, ec="none", zorder=2 + k))
        ax.imshow(thumbs[j], extent=(x0, x0 + fw, y0, y0 + fw), zorder=2.5 + k)
        for s in range(5):  # 胶片孔
            ax.add_patch(Rectangle((x0 + 0.02 + s * 0.085, y0 + fw + 0.002), 0.04, 0.009, fc="#ffffff",
                                   ec="none", zorder=2.6 + k))
    ax.text(0.47, top_y0 + 0.12, "input clip\n($T$ frames)", ha="center", va="center", fontsize=6.0,
            color=INK_2, linespacing=1.1)

    # (2) 冻结编码器：梯形
    arrow(ax, 0.92, cy, 1.12, cy)
    ex = 1.14
    ax.add_patch(Polygon([(ex, cy - 0.32), (ex, cy + 0.32), (ex + 0.66, cy + 0.17), (ex + 0.66, cy - 0.17)],
                         closed=True, fc="#ffffff", ec=FROZEN, lw=1.0, zorder=3))
    snowflake(ax, ex + 0.24, cy + 0.08, 0.075)
    ax.text(ex + 0.29, cy - 0.12, "frozen\nencoder", ha="center", va="center", fontsize=6.4, color=INK,
            linespacing=1.0)
    ax.text(ex + 0.33, top_y0 + 0.12, "CLIP ViT-B/16\nEmbeddingGemma 2", ha="center", va="center",
            fontsize=6.0, color=INK_2, linespacing=1.1)

    # (3) 特征缓存：T 列小方块（每帧一个 D 维向量）
    arrow(ax, 1.82, cy, 2.00, cy)
    rng = np.random.default_rng(3)
    cols, rows = 9, 7
    cw, ch = 0.088, 0.072
    gx, gy = 2.05, cy - rows * ch / 2
    shades = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be"]
    for c in range(cols):
        for r in range(rows):
            ax.add_patch(Rectangle((gx + c * cw, gy + r * ch), cw * 0.86, ch * 0.82,
                                   fc=shades[rng.integers(len(shades))], ec="none", zorder=3))
    ax.text(gx + cols * cw / 2, gy + rows * ch + 0.07, r"$\mathbf{f}_1 \;\cdots\; \mathbf{f}_T$", ha="center",
            fontsize=7, color=INK)
    # 数据库符号
    dbx, dby = gx + cols * cw + 0.10, cy - 0.15
    for k in range(3):
        ax.add_patch(matplotlib.patches.Ellipse((dbx + 0.09, dby + 0.30 - k * 0.11), 0.18, 0.06,
                                                fc="#ffffff", ec=FROZEN, lw=0.7, zorder=4 + k))
    ax.add_patch(Rectangle((dbx, dby + 0.08), 0.18, 0.22, fc="#ffffff", ec="none", zorder=3.5))
    ax.plot([dbx, dbx], [dby + 0.08, dby + 0.30], color=FROZEN, lw=0.7, zorder=4)
    ax.plot([dbx + 0.18, dbx + 0.18], [dby + 0.08, dby + 0.30], color=FROZEN, lw=0.7, zorder=4)
    ax.text(gx + cols * cw / 2 + 0.09, top_y0 + 0.12, "per-frame features\n(cached on disk)", ha="center",
            va="center", fontsize=6.0, color=INK_2, linespacing=1.1)

    # 阶段之间的箭头
    arrow(ax, 3.15, cy, 3.40, cy, color=INK_2, lw=1.1)

    # (4) 采样：T 个刻度中选 n 个，选中帧显示缩略图
    sx0, sx1 = 3.45, 4.55
    ax.plot([sx0, sx1], [cy - 0.18, cy - 0.18], color=LINE, lw=0.8, zorder=3)
    T = 24
    picks = set(np.linspace(1, T - 2, 4).round().astype(int).tolist())
    for i in range(T):
        x = sx0 + (sx1 - sx0) * i / (T - 1)
        sel = i in picks
        ax.plot([x, x], [cy - 0.18, cy - 0.18 + (0.09 if sel else 0.045)], color=PICK if sel else LINE,
                lw=1.3 if sel else 0.6, zorder=4)
    for k, i in enumerate(sorted(picks)):
        x = sx0 + (sx1 - sx0) * i / (T - 1)
        tw = 0.24
        ax.imshow(thumbs[[0, 2, 5, 7][k]], extent=(x - tw / 2, x + tw / 2, cy - 0.02, cy - 0.02 + tw), zorder=5)
        ax.add_patch(Rectangle((x - tw / 2, cy - 0.02), tw, tw, fc="none", ec=PICK, lw=0.9, zorder=6))
        ax.plot([x, x], [cy - 0.08, cy - 0.03], color=PICK, lw=0.7, zorder=4)
    ax.text((sx0 + sx1) / 2, cy + 0.33, "sample $n$ of $T$", ha="center", fontsize=6.6, weight="bold")
    ax.text((sx0 + sx1) / 2, top_y0 + 0.12, "7 training-free samplers\n(by position or content)", ha="center",
            va="center", fontsize=6.0, color=INK_2, linespacing=1.1)

    # (5) 时序融合：token + 时间嵌入 → Transformer
    arrow(ax, 4.62, cy, 4.78, cy)
    fx, fwid = 4.80, 1.12
    box(ax, fx, cy - 0.42, fwid, 0.84, "#ffffff", TRAIN, lw=0.9, r=0.07, z=2)
    flame(ax, fx + fwid - 0.12, cy + 0.27, 0.10)
    ax.text(fx + 0.07, cy + 0.31, "temporal fusion", fontsize=6.6, weight="bold", va="center")
    # n 个 token，每个加上时间嵌入
    for k in range(4):
        tx = fx + 0.12 + k * 0.25
        box(ax, tx, cy - 0.30, 0.16, 0.13, "#9dc8f7", "none", r=0.025, z=3)
        ax.text(tx + 0.08, cy - 0.235, rf"$\mathbf{{f}}_{{t_{k + 1}}}$", ha="center", va="center", fontsize=5.0)
        ax.text(tx + 0.08, cy - 0.11, "+", ha="center", va="center", fontsize=6, color=TRAIN, weight="bold")
        box(ax, tx, cy - 0.02 - 0.05, 0.16, 0.10, TRAIN_BG, TRAIN, lw=0.5, r=0.025, z=3)
        ax.text(tx + 0.08, cy - 0.02, rf"$t_{k + 1}$", ha="center", va="center", fontsize=5.0, color=TRAIN)
    # Transformer 层
    box(ax, fx + 0.10, cy + 0.07, fwid - 0.32, 0.14, TRAIN, "none", r=0.035, z=3)
    ax.text(fx + 0.10 + (fwid - 0.32) / 2, cy + 0.14, "Transformer layer", ha="center", va="center",
            fontsize=5.8, color="#ffffff", weight="bold")
    for k in range(4):
        tx = fx + 0.20 + k * 0.25
        ax.plot([tx, tx], [cy + 0.03, cy + 0.07], color=TRAIN, lw=0.6, zorder=2)

    # (6) 线性分类 + 概率条
    arrow(ax, 5.94, cy, 6.08, cy)
    bx = 6.12
    probs = [("sit", 0.62, GOOD), ("stand", 0.18, LINE), ("talk", 0.07, LINE)]
    ax.text(bx + 0.38, cy + 0.33, "linear head", ha="center", fontsize=6.6, weight="bold")
    for k, (name, p, col) in enumerate(probs):
        yy = cy + 0.12 - k * 0.17
        ax.text(bx + 0.27, yy, name, ha="right", va="center", fontsize=5.8, color=INK)
        ax.add_patch(Rectangle((bx + 0.31, yy - 0.045), 0.45, 0.09, fc="#eaeef2", ec="none", zorder=3))
        ax.add_patch(Rectangle((bx + 0.31, yy - 0.045), 0.45 * p, 0.09, fc=col, ec="none", zorder=4))
    ax.text(bx + 0.42, top_y0 + 0.12, "51 classes", ha="center", va="center", fontsize=6.0, color=INK_2)

    # ============ 下半：为什么顺序重要 ============
    by0, by1 = 0.02, 1.12
    box(ax, 0.02, by0, 6.96, by1 - by0, PANEL, "none", r=0.08, z=0)
    ax.text(0.14, by1 - 0.11, "Why order matters", fontsize=7.2, weight="bold", va="center")
    ax.text(1.26, by1 - 0.11, "sitting down and standing up contain the same poses in opposite order",
            fontsize=6.4, color=INK_2, va="center", style="italic")

    seq = {"sit": ["stand", "mid", "sit"], "stand": ["sit", "mid", "stand"]}
    shade = {"stand": POSE[0], "mid": POSE[1], "sit": POSE[2]}
    rows_y = {"sit": 0.56, "stand": 0.17}
    for label, poses in seq.items():
        yb = rows_y[label]
        ax.text(0.14, yb + 0.20, label, fontsize=7, weight="bold", va="center")
        for k, pose in enumerate(poses):
            px = 0.72 + k * 0.40
            person(ax, px, yb, pose, h=0.40, color=shade[pose], lw=1.3)
            if k < 2:
                arrow(ax, px + 0.15, yb + 0.20, px + 0.27, yb + 0.20, color=LINE, lw=0.7, ms=4)
        if label == "stand":
            arrow(ax, 0.62, yb - 0.07, 1.62, yb - 0.07, color=INK_2, lw=0.6, ms=4)
            ax.text(0.50, yb - 0.07, "time", fontsize=5.4, color=INK_2, ha="right", va="center")

    # 左：平均池化——两段都变成同一个"姿态袋"
    mx = 2.30
    arrow(ax, 1.86, 0.76, mx - 0.02, 0.64, color=LINE, lw=0.8, conn="arc3,rad=-0.1")
    arrow(ax, 1.86, 0.37, mx - 0.02, 0.45, color=LINE, lw=0.8, conn="arc3,rad=0.1")
    box(ax, mx, 0.18, 1.85, 0.72, "#ffffff", LINE, lw=0.7, r=0.06, z=1)
    ax.text(mx + 0.10, 0.80, r"mean pooling  $\mathrm{avg}_t\,\mathbf{f}_t$", fontsize=6.6, weight="bold",
            va="center")
    for k, pose in enumerate(["stand", "mid", "sit"]):  # 无序的姿态袋（打乱位置）
        person(ax, mx + 0.30 + [0.0, 0.42, 0.20][k], 0.27 + [0.06, 0.0, 0.03][k], pose, h=0.30,
               color=shade[pose], lw=1.1, chair=False)
    ax.text(mx + 1.33, 0.52, "same set\nof poses", ha="center", va="center", fontsize=5.8, color=INK_2,
            linespacing=1.05)
    ax.text(mx + 1.33, 0.31, "sit ≈ stand", ha="center", va="center", fontsize=6.6, color=CRITICAL,
            weight="bold")

    # 右：时序融合——同样的姿态，带上时间顺序
    tx0 = 4.42
    box(ax, tx0, 0.18, 2.46, 0.72, "#ffffff", TRAIN, lw=0.8, r=0.06, z=1)
    ax.text(tx0 + 0.10, 0.80, r"Transformer + time embedding  $\mathbf{f}_t + e(t)$", fontsize=6.6,
            weight="bold", va="center")
    for r_i, (label, poses) in enumerate(seq.items()):
        yy = 0.51 - r_i * 0.25
        for k, pose in enumerate(poses):
            px = tx0 + 0.16 + k * 0.23
            person(ax, px, yy, pose, h=0.20, color=shade[pose], lw=0.9, chair=False)
            ax.text(px + 0.02, yy - 0.005, f"$t_{k + 1}$", fontsize=4.6, color=TRAIN, ha="center", va="top")
        ax.annotate("", xy=(tx0 + 0.92, yy + 0.10), xytext=(tx0 + 0.80, yy + 0.10),
                    arrowprops=dict(arrowstyle="-|>", color=LINE, lw=0.6, mutation_scale=4))
        ax.text(tx0 + 0.97, yy + 0.10, f"{label}  ✓", fontsize=6.6, weight="bold", color=GOOD, va="center")
    # 关键数字
    sx = tx0 + 1.62
    ax.plot([sx - 0.10, sx - 0.10], [0.25, 0.70], color="#d0d7de", lw=0.6)
    ax.text(sx, 0.64, "sit↔stand errors", fontsize=5.6, color=INK_2, va="center")
    ax.text(sx, 0.51, rf"{MEAN_SITSTAND} → {TF_SITSTAND}", fontsize=8.5, weight="bold", color=TRAIN,
            va="center")
    ax.text(sx, 0.38, "top-1 (%)", fontsize=5.6, color=INK_2, va="center")
    ax.text(sx, 0.26, rf"{MEAN_TOP1:.1f} → {TF_TOP1:.1f}", fontsize=8.5, weight="bold", color=TRAIN,
            va="center")

    # 平均池化框和时序框之间的"vs"
    ax.text((mx + 1.85 + tx0) / 2, 0.54, "vs", ha="center", va="center", fontsize=7, color=INK_2,
            style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"overview.{ext}")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}/overview.pdf / .png")


if __name__ == "__main__":
    main()
