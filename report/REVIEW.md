# 终稿审稿意见（report.pdf，2026-12-14）

核对依据：
- 仓库 `main` 的运行记录（A 的部分）。
- B 的 PR #1（`SSszyBill:codex/temporal-fusion`）中的 `results/runs/`、`results/mgtt_*.csv` 和融合代码。

下面所有数字都从运行记录里重新算过。显著性检验是 McNemar 配对检验，每个种子单独做；"a/b" 表示只有前者对的测试视频数 / 只有后者对的测试视频数。

Table 4 的 10 个数字与 B 的记录逐一核对，全部一致。

---

## A. 必须改的事实错误

| # | 位置 | 原文 | 问题 | 改为 |
|---|---|---|---|---|
| A1 | §4.2 Backbone comparison | "leads by 3.2 to 5.4 points" | 2 帧时只领先 68.45 − 65.34 = 3.11 | "3.1 to 5.4 points" |
| A2 | §3.3 | "all-frame extraction would take 30+ hours" | 488,429 帧 × 120 ms ≈ 16 小时；实测缓存 16 帧/视频（81,600 帧）用了约 3 小时，按比例全部帧约 18 小时。这个错误最早出自我们的 `docs/method.md`，已同步改正 | "about 18 hours" |
| A3 | §2 | "deterministic point processes" | DPP 是 **determinantal** point processes | "determinantal point processes" |
| A4 | §3.5 式 (1) | z_t = LN(a_t + Emb(t)) | 代码（`fusions/transformer.py`）里，Transformer 层之前**没有** LayerNorm；pre-norm 的 LN 在层内部。Emb(t) 是无偏置线性层作用在标量上，等价于 (τ_t − ½)·**w**，只有一个可学习向量 | 见下方 LaTeX |
| A5 | §3.1 | "…over sampled features (Figure 1):" | 冒号后面没有内容 | 删掉冒号，或改成句号 |
| A6 | Table 3 图注 | "std 0.03–0.30" | 实际最大是 0.21 | "std 0.03–0.21" |
| A7 | 参考文献 [4] | Gemma 3 technical report | 这篇报告不介绍 EmbeddingGemma 2。请引用 EmbeddingGemma 2 的官方模型卡（`litert-community/embeddinggemma-2-740m-litert-lm`），Gemma 3 报告最多作为模型家族的引用 | 补一条 model card 引用 |

式 (1) 建议改为（与代码一致）：

```latex
\mathbf{h}_t = \mathbf{a}_t + 0.1\,(\tau_t - \tfrac12)\,\mathbf{w}, \qquad
\mathbf{o} = \mathrm{LN}\Big(\frac1n\sum_{t=1}^{n}\mathrm{TF}(\mathbf{h})_t\Big),
```

并说明 $\tau_t\in[0,1]$ 是第 $t$ 个采样帧在原视频中的相对时间，$\mathbf{w}\in\mathbb{R}^{128}$ 是可学习向量，TF 是 pre-norm 的 Transformer 层（4 头，FFN 宽 256，GELU，dropout 0.1）。

---

## B. 实验部分（重点）

### B1. 主结果缺显著性检验（建议补上，结论站得住）

| 比较 | 种子 0 | 种子 1 | 种子 2 | 结论 |
|---|---|---|---|---|
| Transformer (tuned) vs Mean | 125/69，p = 7×10⁻⁵ | 113/77，p = 0.011 | 135/73，p = 2×10⁻⁵ | **3 个种子都显著** |
| matched LR vs 无时间嵌入（文中 +1.83） | 79/66，p = 0.32 | 84/43，p = 0.0004 | 76/46，p = 0.008 | 2/3 个种子显著 |
| 无时间嵌入 vs Mean | 103/92，p = 0.47 | 84/102，p = 0.21 | 96/88，p = 0.61 | **没有差别** |
| Attention vs Mean | p = 0.63 | p = 0.38 | p = 0.79 | 没有差别 |
| Global gate vs matched（文中 +1.18） | p = 0.09 | p = 0.10 | p = 0.77 | **不显著** |
| Direct motion vs matched | p = 0.03 | p = 0.56 | p = 0.73 | 只有 1 个种子显著 |
| Normalized MLP gate vs linear gate | p = 0.82 | p = 0.50 | p = 0.26 | 不显著 |

- 第三行是论文最有力的证据，但正文没有用。去掉时间嵌入后，Transformer 和平均池化完全一样（这时它对帧的顺序不敏感）。这说明提升**不是**来自模型容量，而是来自顺序信息。
- 现在 §4.4 用的是"测试时打乱帧"实验来论证"not a capacity effect"。这个实验能证明模型**用到了**顺序，但证明"不是容量"的应该是第三行。两条一起写更严谨。

建议在 §4.4 Temporal fusion 加一句：

> McNemar's test confirms the gain over mean pooling in all three seeds ($p\le0.011$), whereas the same Transformer without the time embedding is indistinguishable from mean pooling ($p\ge0.21$), so the gain comes from order rather than capacity. The gated motion variants are not significantly different from the matched baseline.

### B2. 提升集中在少数类别，而且有类别变差（必须写）

Transformer (tuned) 相比 Mean，3 个种子平均每次多对 51.3 个测试视频：
- **其中 22.7 个（44%）来自 sit 和 stand 两个类**，而这两类只占测试集的 60/1530 = 4%。
- 26 个类别变好，**12 个类别变差**：sword −16.7、dive −14.4、jump −12.2、run −11.1、turn −11.1（单位是百分点）。
- 提升最多的类别：sit +42.2、stand +33.3、swing_baseball +18.9、climb_stairs +16.7。

论文目前完全没提到有类别变差。审稿人会认为 +3.4 个点被描述成了普遍提升。建议在 §4.3 末尾加一句：

> The gain is concentrated: sit and stand alone account for 44% of the net improvement, while 12 classes get worse (e.g., sword −16.7, dive −14.4 points).

### B3. 定性分析与 Figure 2 不完全对应

§4.3 写"timestamp-aware Transformer cuts this confusion"，但 Figure 2(b) 只展示了平均池化的预测。用 Transformer 的运行记录看图中这 4 个视频：

| 视频 | 平均池化（3 个种子） | Transformer（3 个种子） |
|---|---|---|
| CharlieAndTheChocolateFactory（sit） | stand ×3 ✗ | **sit ×3 ✓** |
| BIG_FISH（stand） | sit ×3 ✗ | stand ×1，turn ×2（错误类别变了，没有完全修好） |
| AMADEUS（sit） | sit ×3 ✓ | **fencing ×2**，sit ×1（变差了） |
| RETURN_OF_THE_KING（stand） | stand ×3 ✓ | stand ×2，talk ×1 |

建议在 Figure 2(b) 每行加上 Transformer 的预测。如实展示比只放平均池化更有说服力，也能避免被质疑挑例子。需要的话我可以把这一列加到图里。

### B4. 措辞过强的地方

| 位置 | 原文 | 问题 | 建议 |
|---|---|---|---|
| 摘要、贡献 3、§4.3 | "cannot separate by construction" / "provably cannot tell the two apart" / "provably cannot fix" | 平均池化与帧的顺序无关，只能说它**无法利用顺序**区分。真实的 sit 和 stand 视频内容不同，并不是严格的时间反转；平均池化在 sit 上仍有 30% 判对，所以"provably"不成立 | "cannot use temporal order to separate them" |
| 贡献 1、结论 | "content-aware sampling helps mainly under tight frame budgets" / "pays off only under tight frame budgets" | 没有一项比较显著：1 帧时 semantic vs uniform p = 0.12–0.18，4 帧时 p = 0.07–0.21；在 EmbeddingGemma 2 的 16 帧池里也没有提升。摘要写的"no reliable further gain"才是对的 | "shows at most a non-significant trend under tight budgets" |
| 贡献 1、§4.4 | diverse "favors transitions and blur" / "selects transition/blur/occluded frames" | 我们没有逐帧核查过。实际测到的是：diverse 选的帧与视频平均特征的余弦相似度为 0.936（其他方法约 0.96），所选帧之间的余弦距离为 0.129（其他约 0.09） | "selects atypical frames (lower similarity to the clip mean: 0.936 vs. ≈0.96)" |
| §4.4 Frame sampling | "saturates by 8 frames; mean pooling dilutes key-frame information…" | Table 5 里 CLIP 在 **4 帧**就饱和了（uniform 66.43 → 66.62 → 66.25），"dilutes"也没有实验支持 | 改成 4 帧，删掉"dilutes"那句或标为推测 |
| 摘要、贡献 2、结论 | "nearly free" / "essentially free in parameters and latency" | 参数量：Transformer 头 237,875，平均池化 + 线性头 39,219（多 6 倍），但相对 740M 的骨干可以忽略。**延迟没有测过** | 写出参数量；删掉"latency"，或者补测一次 |
| 贡献 1 标题 | "Frame budget beats frame selection at saturation" | 意思不清楚 | 例如 "More frames, not smarter selection, until saturation" |

### B5. 其他建议

- Table 4 中 "Mean + encoded differences" 比 Mean 低 4.4 个点，Attention 与 Mean 没有差别，正文都没有解释。各加一句即可，例如：差分去掉了外观信息；注意力加权仍然与帧的顺序无关。
- §4.3 的"22 → 5"可以补上两类的准确率：sit 30.0 → 72.2，stand 22.2 → 55.6。注意每类只有 30 个测试视频，样本很小。

---

## C. 局限性（重点）

现有 6 条逐条意见：

| # | 现状 | 意见 |
|---|---|---|
| 1 Single split | 基本对 | 补一句：结果不能直接和文献中三个划分的平均值比较 |
| 2 Optimistic validation | "~82%" 不准确 | 线性头验证集 82–83%，融合头 80–86%。更重要的是没写后果：验证集有泄漏时，选超参可能偏向容量更大的头（Transformer），而且融合头的学习率只用种子 0 选 |
| 3 Small std | 只对线性头成立 | 融合头的标准差是 0.2–1.1，并不小。Table 4 下半部分小于 1 个点的差异都不显著（见 B1） |
| 4 Limited Gemma cache | 对 | — |
| 5 Preprocessing loss | "which has limited impact" **没有实验支持** | 改成 "whose effect we did not measure"。4:3 的视频中心裁剪会丢掉约 1/4 的宽度，可以写出来 |
| 6 Vision only | 对 | — |

**缺失的局限性**（审稿人最可能追问的）：
1. 融合实验只在一个骨干（EmbeddingGemma 2）、一个帧数（8 帧）、一个划分上做过，没有在 CLIP 或其他帧数上验证。
2. 提升集中在 sit 和 stand，而且有 12 个类别变差（B2）。
3. HMDB51 主要靠外观就能识别。要检验"顺序重要"这个结论，最合适的是 Something-Something V2 这类依赖顺序的数据集。
4. 采样策略和时序融合是分开研究的，没有组合起来做实验。

**可直接替换的 LaTeX**（长度与原来相近）：

```latex
\subsection{Limitations}
\begin{enumerate}
\item \textbf{One split, one dataset.} We report HMDB51 split~1 only, so numbers are not directly comparable to the usual three-split average. HMDB51 is largely recognizable from appearance; an order-sensitive benchmark such as Something-Something~V2 would test the temporal claim more directly.
\item \textbf{Narrow fusion study.} All fusion results use one backbone (EmbeddingGemma~2), one budget ($n{=}8$ of 16 cached frames) and three seeds; we did not test them on CLIP, other budgets, or together with content-aware sampling.
\item \textbf{Concentrated gains.} About 44\% of the Transformer's net gain over mean pooling comes from \emph{sit} and \emph{stand} (60 of 1530 test clips), and 12 classes get worse (e.g., \emph{sword} $-16.7$, \emph{dive} $-14.4$ points).
\item \textbf{Optimistic validation.} Many clips share a source video, so the random 10\% holdout overlaps the training sources and validation accuracy (80--86\%) is inflated. We use it only to rank hyperparameters, but the leakage may favor higher-capacity heads, and fusion learning rates were chosen with a single seed. A holdout grouped by source video would avoid this.
\item \textbf{Variance and significance.} Test-time sampling is deterministic, so standard deviations exclude frame-selection variance. Most one-point sampling gaps, and the differences among the motion-gated variants in Table~\ref{tab:fusion}, are not significant under McNemar's test.
\item \textbf{Limited Gemma cache.} EmbeddingGemma~2 caches only 16 frames per clip, restricting its sampling study to this pool and excluding \emph{dense}.
\item \textbf{Input and modality.} Center cropping discards about a quarter of the width of 4:3 clips, and EmbeddingGemma~2 upsamples the $224{\times}224$ crops to 384 instead of using native frames; we did not measure either effect. We use RGB frames only, without audio or optical flow.
\end{enumerate}
```

（`tab:fusion` 请换成 Table 4 实际的 label。）

---

## D. 主图（Figure 1）重画

新图：`report/figures/overview.pdf`，由 `python scripts/make_overview.py` 生成。
- 上半部分是两阶段流水线，使用真实的 HMDB51 帧，冻结模块标雪花，训练模块标火苗。
- 下半部分用小人示意"坐下 / 站起来是同一组姿态的相反顺序"：平均池化分不开，Transformer 加时间嵌入可以分开，并标出关键数字 22 → 5、71.6 → 74.9。

它是通栏图，建议用 `figure*` 放在第 1 页或第 2 页顶部：

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/overview.pdf}
  \caption{\textbf{Overview.} \emph{Top:} Stage~1 encodes every frame once with a frozen image encoder and caches the features; Stage~2 samples $n$ of the $T$ cached features and trains only a lightweight temporal fusion module and a linear classifier, which takes seconds per run. \emph{Bottom:} sitting down and standing up contain the same poses in opposite order. Mean pooling sees the same set of poses and confuses them; adding a time embedding before a single Transformer layer recovers the order, cutting sit/stand confusions from 22 to 5 and raising top-1 from 71.6\% to 74.9\% (EmbeddingGemma~2, 8 frames).}
  \label{fig:overview}
\end{figure*}
```

关于篇幅：新图高约 2.4 英寸，比原来的 Figure 1 多占约 0.4 页。如果超出 7 页，可以：
- 把 Figure 2(a) 的全类别混淆矩阵缩小，或者只保留放大的子矩阵；
- 或把 Table 6 并进正文的一句话。

---

## E. 小问题

- 骨干名称前后不统一：表格里写 "Emb. Gemma 2"，正文写 "EmbeddingGemma 2"。表格里可以保留缩写，但第一次出现时要说明。
- §2 提到 "recurrent models"，但没有给引用（可以引 LSTM，或删掉）。
- 页面版式：Table 5 和 Table 6 落在了结论之后（第 6 页）。建议用 `[t]` 把它们放到 §4.4 附近。
