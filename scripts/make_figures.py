"""生成报告用的图（PDF 给 LaTeX，PNG 给文档预览），输出到 report/figures/。

    python scripts/make_figures.py                # 全部
    python scripts/make_figures.py confusion      # 只画某一张: confusion / frames / sitstand

数据全部来自 results/runs/ 的运行记录；sit/stand 错例帧需要本地有 HMDB51 视频（没有则跳过）。
图中文字用英文，方便直接放进 CVPR 报告。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from actionrec.data.hmdb51 import read_manifest  # noqa: E402
from actionrec.engine.records import load_records  # noqa: E402
from actionrec.sampling.samplers import uniform  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
RESULTS = ROOT / "results"
MANIFEST = ROOT / "data" / "manifest_split1.csv"

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
GOOD = "#0a7a1f"
CRITICAL = "#d03b3b"
# 顺序蓝色色阶（数值越大越深）
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# 每个采样策略固定一种颜色、标记和线型；颜色按调色板顺序分配，与名次无关
SAMPLER_STYLE = {
    "uniform":  ("#257de0", "o", "-"),
    "tsn":      ("#f47230", "s", "-"),
    "dense":    ("#00b894", "^", "-"),
    "motion":   ("#f2a600", "D", "-"),
    "diverse":  ("#ee7fac", "v", "--"),
    "kmeans":   ("#008a17", "P", "--"),
    "semantic": ("#6a4ce2", "X", "--"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.6,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "text.color": TEXT,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}/{name}.pdf / .png")


def runs(experiment: str, **match) -> list[dict]:
    out = [r for r in load_records(RESULTS, experiment)
           if all(r["config"].get(k) == v for k, v in match.items())]
    if not out:
        raise SystemExit(f"{experiment} 里没有匹配 {match} 的运行记录")
    return sorted(out, key=lambda r: r["seed"])


def short(name: str) -> str:
    return name.replace("_", " ")


# ---------------------------------------------------------------- 1. 混淆矩阵


def confusion() -> None:
    recs = runs("backbone_compare", backbone="embeddinggemma2-740m", mode="train", num_frames=8)
    rows = [r for r in read_manifest(MANIFEST) if r["subset"] == "test"]
    classes = sorted({r["class"] for r in read_manifest(MANIFEST)})
    y = np.array([r["label"] for r in rows])
    k = len(classes)
    cm = np.zeros((k, k))
    for r in recs:
        np.add.at(cm, (y, np.array(r["predictions"]["pred"])), 1)
    cm = 100 * cm / cm.sum(axis=1, keepdims=True)  # 每行归一化为百分比，3 个种子平均
    acc = np.mean([r["metrics"]["top1"] for r in recs])

    # 最常见的 8 个混淆对，以及它们涉及的类别（右侧放大图）
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape))[0]
    focus = []
    for a, b in top:
        for c in (a, b):
            if c not in focus:
                focus.append(int(c))
    # 坐下/站起来放在最前面，其余按混淆对出现的顺序（同一对相邻）
    pair_order = {"sit": 0, "stand": 1}
    focus.sort(key=lambda c: pair_order.get(classes[c], 2))

    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.86, 0.035], wspace=0.5)
    ax, az, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels([short(c) for c in classes], rotation=90, fontsize=3.4)
    ax.set_yticklabels([short(c) for c in classes], fontsize=3.4)
    ax.tick_params(length=0, pad=1)
    for a, b in top:
        ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=CRITICAL, lw=0.7))
    ax.set_xlabel("Predicted class", fontsize=7)
    ax.set_ylabel("True class", fontsize=7)
    ax.set_title(f"(a) All 51 classes (top-1 {acc:.2f}%)", fontsize=8, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)

    sub = cm[np.ix_(focus, focus)]
    az.imshow(sub, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    n = len(focus)
    az.set_xticks(range(n))
    az.set_yticks(range(n))
    az.set_xticklabels([short(classes[c]) for c in focus], rotation=50, ha="right", rotation_mode="anchor", fontsize=6)
    az.set_yticklabels([short(classes[c]) for c in focus], fontsize=6)
    az.tick_params(length=0, pad=2)
    top_set = {(int(a), int(b)) for a, b in top}
    for i in range(n):
        for j in range(n):
            v = sub[i, j]
            if v >= 1:
                az.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.2,
                        color="#ffffff" if v >= 45 else TEXT,
                        fontweight="bold" if (focus[i], focus[j]) in top_set else "normal")
            if (focus[i], focus[j]) in top_set:
                az.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=CRITICAL, lw=1.0))
    # 坐下/站起来这一组单独框出
    az.add_patch(Rectangle((-0.5, -0.5), 2, 2, fill=False, ec=TEXT, lw=1.0, ls=(0, (2, 1.5))))
    az.set_title("(b) Classes in the 8 top confusions (boxed)", fontsize=8, loc="left")
    for s in az.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("% of true-class test videos", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.outline.set_visible(False)
    save(fig, "confusion_eg2_8f")


# ---------------------------------------------------------------- 2. 帧数—准确率曲线


def _curve(experiment: str, sampler: str, **match):
    xs, ms, sds = [], [], []
    for n in (1, 2, 4, 8, 16):
        rs = [r for r in load_records(RESULTS, experiment)
              if r["config"].get("sampler") == sampler and r["config"].get("num_frames") == n
              and all(r["config"].get(k) == v for k, v in match.items())]
        if rs:
            acc = [r["metrics"]["top1"] for r in rs]
            xs.append(n)
            ms.append(np.mean(acc))
            sds.append(np.std(acc))
    return np.array(xs), np.array(ms), np.array(sds)


def frames() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"wspace": 0.22})
    panels = [
        (axes[0], "(a) CLIP ViT-B/16, all decoded frames", "sampling_ablation", {"backbone": "clip-vit-b16"},
         list(SAMPLER_STYLE)),
        (axes[1], "(b) EmbeddingGemma 2, 16 cached frames", "sampling_pool16",
         {"backbone": "embeddinggemma2-740m"}, [s for s in SAMPLER_STYLE if s != "dense"]),
    ]
    for ax, title, exp, match, samplers in panels:
        for s in samplers:
            color, marker, ls = SAMPLER_STYLE[s]
            x, m, sd = _curve(exp, s, **match)
            if exp == "sampling_pool16":
                # 16 帧时池里的帧全部取到，所有策略相同：接上骨干对比里的同一个点
                r = runs("backbone_compare", backbone="embeddinggemma2-740m", mode="train", num_frames=16)
                x = np.append(x, 16)
                m = np.append(m, np.mean([q["metrics"]["top1"] for q in r]))
                sd = np.append(sd, np.std([q["metrics"]["top1"] for q in r]))
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, lw=0)
            ax.plot(x, m, ls=ls, color=color, lw=1.5, marker=marker, ms=4.2,
                    mec="#ffffff", mew=0.6, label=s, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlabel("Frames per video")
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2.5)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[1].annotate("all samplers identical\n(whole pool used)", xy=(16, axes[1].lines[0].get_ydata()[-1]),
                     xytext=(9.2, 66.6), fontsize=6, color=TEXT_2, ha="center",
                     arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.6})

    handles = [Line2D([], [], color=SAMPLER_STYLE[s][0], marker=SAMPLER_STYLE[s][1], ls=SAMPLER_STYLE[s][2],
                      lw=1.5, ms=4.2, mec="#ffffff", mew=0.6, label=s) for s in SAMPLER_STYLE]
    head = [Line2D([], [], ls="none", label=t) for t in ("Position-based:", "Content-based:")]
    legend_items = [head[0], *handles[:4], head[1], *handles[4:]]
    leg = fig.legend(handles=legend_items, loc="lower center", ncol=9, frameon=False, fontsize=7,
                     bbox_to_anchor=(0.5, -0.17), handlelength=2.4, columnspacing=1.1, handletextpad=0.5)
    for t in leg.get_texts():
        if t.get_text().endswith(":"):
            t.set_color(TEXT_2)
    save(fig, "frames_vs_accuracy")


# ---------------------------------------------------------------- 3. sit / stand 错例


SITSTAND = [
    "sit/CharlieAndTheChocolateFactory_sit_f_nm_np1_fr_med_3",
    "stand/BIG_FISH_stand_u_nm_np1_fr_med_27",
    "sit/AMADEUS_sit_u_nm_np1_fr_med_4",
    "stand/RETURN_OF_THE_KING_stand_u_cm_np1_fr_med_12",
]


def sitstand() -> None:
    from actionrec.data.video import decode_frames

    recs = runs("backbone_compare", backbone="embeddinggemma2-740m", mode="train", num_frames=8)
    manifest = {r["video_id"]: r for r in read_manifest(MANIFEST)}
    test_ids = [r["video_id"] for r in read_manifest(MANIFEST) if r["subset"] == "test"]
    classes = sorted({r["class"] for r in manifest.values()})

    missing = [v for v in SITSTAND if not (ROOT / manifest[v]["path"]).exists()]
    if missing:
        print(f"跳过 sitstand：本地没有视频 {missing[0]} 等（需要先下载 HMDB51）")
        return

    n_show = 8
    fig, axes = plt.subplots(len(SITSTAND), n_show, figsize=(7.0, 0.98 * len(SITSTAND) + 0.1),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.42})
    for row, vid in enumerate(SITSTAND):
        frames_all = decode_frames(ROOT / manifest[vid]["path"])
        total = len(frames_all)
        # 模型看到的 8 帧：先均匀取 16 帧缓存，再在这 16 帧里均匀取 8 帧
        pool = uniform(total, 16, False, None)
        idx = pool[uniform(16, n_show, False, None)]
        i = test_ids.index(vid)
        preds = [classes[r["predictions"]["pred"][i]] for r in recs]
        conf = np.mean([r["predictions"]["confidence"][i] for r in recs])
        truth = manifest[vid]["class"]
        pred = max(set(preds), key=preds.count)
        ok = pred == truth
        for j, f in enumerate(idx):
            ax = axes[row, j]
            ax.imshow(frames_all[f])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.03, 0.04, f"t={f / max(total - 1, 1):.2f}", transform=ax.transAxes, fontsize=5,
                    color="#ffffff", bbox={"boxstyle": "round,pad=0.15", "fc": "#000000", "alpha": 0.45, "lw": 0})
        mark, color = ("✓ correct", GOOD) if ok else ("✗ wrong", CRITICAL)
        movie = vid.split("/")[1].split(f"_{truth}_")[0]
        axes[row, 0].set_title(
            f"{movie}  ·  true: {truth}  ·  predicted: {pred} ({conf:.2f})",
            fontsize=7, loc="left", pad=3, color=TEXT)
        axes[row, -1].set_title(mark, fontsize=7, loc="right", pad=3, color=color, fontweight="bold")
    save(fig, "sit_stand_examples")


FIGURES = {"confusion": confusion, "frames": frames, "sitstand": sitstand}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
