# 终稿修改清单（report.pdf，2026-12-14）

本清单只写原文和替换后的文字，有 tex 源文件的同学照着逐条查找、替换即可。替换文字都已与运行记录核对过：
- A 的部分：仓库 `main` 的运行记录。
- B 的部分：PR #1（`SSszyBill:codex/temporal-fusion`）的 `results/runs/`、`results/mgtt_*.csv` 和融合代码。

Table 4 的 10 个数字与 B 的记录逐一核对，全部正确，无需改动。

已决定**不改**的两项：
- 不写"提升集中在少数类、部分类别变差"。
- Figure 2 暂不改动，见文末"待讨论"。

---

## 1. 事实错误

**1.1 §2 Related Work**
- 原文：`deterministic point processes diversify the selected subset [6]`
- 改为：`determinantal point processes diversify the selected subset [6]`

**1.2 §3.1 Overview**（冒号后面没有内容）
- 原文：`trains only a lightweight head over sampled features (Figure 1):`
- 改为：`trains only a lightweight head over sampled features (Figure 1).`

**1.3 §3.3 Frozen backbones**
- 488,429 帧 × 约 120 ms ≈ 16 小时。实测缓存 8.2 万帧（每视频 16 帧）用了约 3 小时，按比例全部帧约 18 小时。
- 原文：`(all-frame extraction would take 30+ hours)`
- 改为：`(all-frame extraction would take about 18 hours)`

**1.4 §3.5 式 (1)**
- 问题：代码（`fusions/transformer.py`）在 Transformer 层之前没有 LayerNorm，pre-norm 的 LN 在层内部。Emb(t) 是无偏置线性层作用于标量，等价于一个可学习向量乘以 (τ − ½)。
- 原文中的式 (1)，以及紧随其后的 `where Emb(t) encodes the centered relative timestamp and TF is the Transformer layer.`
- 改为：

```latex
\begin{equation}
\mathbf{h}_t = \mathbf{a}_t + 0.1\,(\tau_t - \tfrac12)\,\mathbf{w}, \qquad
\mathbf{o} = \mathrm{LN}\Big(\frac1n\sum_{t=1}^{n}\mathrm{TF}(\mathbf{h})_t\Big),
\end{equation}
where $\tau_t\in[0,1]$ is the relative time of the $t$-th sampled frame in the clip, $\mathbf{w}\in\mathbb{R}^{128}$ is a learned vector, and TF is the pre-norm Transformer layer (GELU activation).
```

**1.5 Table 3 图注**（实际标准差最大为 0.21）
- 原文：`std 0.03–0.30 omitted for brevity`
- 改为：`std 0.03–0.21 omitted for brevity`

**1.6 §4.2 Backbone comparison**（2 帧时领先 68.45 − 65.34 = 3.11）
- 原文：`EmbeddingGemma 2 leads by 3.2 to 5.4 points`
- 改为：`EmbeddingGemma 2 leads by 3.1 to 5.4 points`

**1.7 参考文献 [4]**
- 问题：Gemma 3 技术报告不介绍 EmbeddingGemma 2。
- 正文 `EmbeddingGemma 2 [4]` 处，请改引 EmbeddingGemma 2 的官方模型卡，加一条 bib：

```bibtex
@misc{embeddinggemma2,
  title        = {{EmbeddingGemma 2} 740M ({LiteRT-LM})},
  author       = {{Google}},
  howpublished = {\url{https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm}},
  year         = {2026}
}
```

---

## 2. 过强的表述

**2.1 摘要**
- 原文：`its chief failure is the reversal pair sit/stand, which pooling cannot separate by construction.`
- 改为：`its chief failure is the reversal pair sit/stand, which order-agnostic pooling cannot separate by temporal order.`

**2.2 摘要末句**
- 原文：`Because the frozen backbone dominates the cost, the added temporal module is negligible in parameters, making explicit temporal order a nearly free and effective signal for frozen-backbone action recognition.`
- 改为：`The added temporal module has only 0.24M trainable parameters, negligible next to the 740M frozen backbone, making explicit temporal order a cheap and effective signal for frozen-backbone action recognition.`

**2.3 贡献 1**
- 原文：`Frame budget beats frame selection at saturation. Order-agnostic mean pooling saturates around eight frames (71.57%); content-aware sampling helps mainly under tight frame budgets, and farthest-point (“diverse”) sampling is significantly worse because it favors transitions and blur over representative frames.`
- 改为：`More frames, not smarter selection, until saturation. Order-agnostic mean pooling saturates around eight frames (71.57%); content-aware sampling shows at most a non-significant trend under tight frame budgets, and farthest-point (“diverse”) sampling is significantly worse because it selects atypical rather than representative frames.`
- 依据：1 帧时 semantic vs uniform 的 p = 0.12–0.18，4 帧时 p = 0.07–0.21。diverse 选的帧与视频平均特征的余弦相似度为 0.936，其他方法约 0.96。

**2.4 贡献 2**
- 原文：`Temporal order is a nearly free signal. A single pre-norm Transformer layer with a learned timestamp embedding raises accuracy to 74.93%;`
- 改为：`Temporal order is a cheap signal. A single pre-norm Transformer layer (0.24M parameters) with a learned timestamp embedding raises accuracy to 74.93%;`

**2.5 贡献 3**
- 原文：`explicit temporal order cuts this to about 5, isolating the failure mode that pooling provably cannot fix.`
- 改为：`explicit temporal order cuts this to about 5, isolating a failure mode that order-agnostic pooling cannot address.`

**2.6 §4.3 Qualitative results**
- 真实的 sit 和 stand 视频内容不同，不是严格的时间反转，所以"provably"不成立。
- 原文：`pooling is order-invariant, so it provably cannot tell the two apart,`
- 改为：`pooling is order-invariant, so it cannot use temporal order to tell the two apart,`
- 原文：`The timestamp-aware Transformer cuts this confusion to about 5 errors,`
- 改为：`The timestamp-aware Transformer cuts this confusion to about 5 errors (sit accuracy 30.0→72.2%, stand 22.2→55.6%; 30 test clips each),`

**2.7 §4.4 Frame sampling**（Table 5 中 CLIP 在 4 帧就饱和；"dilutes" 没有实验支持）
- 原文：`accuracy improves from 1 to 4 frames and saturates by 8 frames; mean pooling dilutes key-frame information as more similar frames are averaged.`
- 改为：`accuracy improves from 1 to 4 frames and then saturates.`
- 原文：`(ii) diverse is worst at 2–4 frames—it selects transition/blur/occluded frames, so representativeness beats diversity for classification;`
- 改为：`(ii) diverse is worst at 2–4 frames—it selects atypical frames (cosine similarity to the clip mean 0.936 vs. ≈0.96 for the other strategies), so representativeness beats diversity for classification;`

**2.8 §5 Conclusion**
- 原文：`Because the frozen backbone dominates the compute, this temporal module is essentially free in parameters and latency.`
- 改为：`This temporal module adds only 0.24M parameters, negligible next to the frozen backbone.`
- 原文：`content-aware selection pays off only under tight frame budgets,`
- 改为：`content-aware selection gives at most a non-significant gain under tight frame budgets,`

---

## 3. §4.4 Temporal fusion：补显著性检验

我补算了 McNemar 配对检验，每个种子单独做：

| 比较 | 种子 0 | 种子 1 | 种子 2 |
|---|---|---|---|
| Transformer (tuned) vs Mean | p = 7×10⁻⁵ | p = 0.011 | p = 2×10⁻⁵ |
| 无时间嵌入 vs Mean | p = 0.47 | p = 0.21 | p = 0.61 |
| Global gate vs matched | p = 0.09 | p = 0.10 | p = 0.77 |
| Attention vs Mean | p = 0.63 | p = 0.38 | p = 0.79 |

- 原文（整段从 `Temporal fusion.` 开始，到 `we do not claim a reliable advantage for adaptive gating.` 为止）
- 改为：

```latex
\paragraph{Temporal fusion.} McNemar's test confirms the gain of the tuned Transformer over mean pooling in all three seeds ($p\le0.011$). The same Transformer without the time embedding is indistinguishable from mean pooling ($p\ge0.21$), and attention pooling, which is also order-agnostic, does not help either ($p\ge0.38$): the gain comes from temporal order, not from extra capacity. At a fixed learning rate of 0.0003, adding the timestamp embedding improves accuracy by 1.83 points over the matched baseline. Shuffling frame content while keeping timestamps fixed drops the tuned Transformer from 74.93\% to 71.42\%, close to mean pooling (71.57\%), whereas the model without the embedding is unaffected. Order sensitivity alone is not sufficient: encoded frame differences change half of the predictions when frames are reversed, yet lower accuracy to 67.14\%. Motion gating (global gate $+1.18$ points over the matched baseline) is not significant ($p\ge0.09$) and does not exceed the tuned Transformer, and a normalized MLP gate adds only 0.22 points over the linear gate; we do not claim a reliable advantage for adaptive gating.
```

---

## 4. §4.5 Limitations：整节替换

改动如下：
- "limited impact" 没有实验支持，改为"没有测量"。
- 验证集准确率的范围从 ~82% 改为 80–86%，并写出泄漏可能带来的后果。
- 写明"标准差偏小"只对线性头成立。
- 新增：只用一个数据集、融合实验范围窄。

```latex
\subsection{Limitations}
\begin{enumerate}
\item \textbf{One split, one dataset.} We report HMDB51 split~1 only, so numbers are not directly comparable to the usual three-split average. HMDB51 is largely recognizable from appearance; an order-sensitive benchmark such as Something-Something~V2 would test the temporal claim more directly.
\item \textbf{Narrow fusion study.} All fusion results use one backbone (EmbeddingGemma~2), one budget ($n{=}8$ of 16 cached frames) and three seeds; we did not test them on CLIP, other budgets, or together with content-aware sampling.
\item \textbf{Optimistic validation.} Many clips share a source video, so the random 10\% holdout overlaps the training sources and validation accuracy (80--86\%) is inflated. We use it only to rank hyperparameters, but the leakage may favor higher-capacity heads, and fusion learning rates were chosen with a single seed. A holdout grouped by source video would avoid this.
\item \textbf{Variance and significance.} Test-time sampling is deterministic, so standard deviations exclude frame-selection variance. Most one-point sampling gaps, and the differences among the motion-gated variants in Table~\ref{tab:fusion}, are not significant under McNemar's test.
\item \textbf{Limited Gemma cache.} EmbeddingGemma~2 caches only 16 frames per clip, restricting its sampling study to this pool and excluding \emph{dense}.
\item \textbf{Input and modality.} Center cropping discards about a quarter of the width of 4:3 clips, and EmbeddingGemma~2 upsamples the $224{\times}224$ crops to 384 instead of using native frames; we did not measure either effect. We use RGB frames only, without audio or optical flow.
\end{enumerate}
```

（`tab:fusion` 请换成 Table 4 实际的 label。）

---

## 5. 主图（Figure 1）替换

新图：`report/figures/overview.pdf`，由 `python scripts/make_overview.py` 生成。删掉原来的 Figure 1 及其图注，换成下面的通栏图，放在第 1 页或第 2 页顶部：

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/overview.pdf}
  \caption{\textbf{Overview.} \emph{Top:} Stage~1 encodes every frame once with a frozen image encoder and caches the features; Stage~2 samples $n$ of the $T$ cached features and trains only a lightweight temporal fusion module and a linear classifier, which takes seconds per run. \emph{Bottom:} sitting down and standing up contain the same poses in opposite order. Mean pooling sees the same set of poses and confuses them; adding a time embedding before a single Transformer layer recovers the order, cutting sit/stand confusions from 22 to 5 and raising top-1 from 71.6\% to 74.9\% (EmbeddingGemma~2, 8 frames).}
  \label{fig:overview}
\end{figure*}
```

新图比原来多占约 0.4 页。如果超出 7 页，可以缩小 Figure 2(a) 的全类别混淆矩阵。

---

## 6. 小问题

- 表格里写 "Emb. Gemma 2"，正文写 "EmbeddingGemma 2"：在 Table 1 的图注中注明缩写。
- §2 的 "recurrent models" 没有引用：补一个 LSTM 的引用，或者删掉这个词。
- Table 5 和 Table 6 落在了结论之后：用 `[t]` 把它们放到 §4.4 附近。

---

## 待讨论（暂不修改）：Figure 2 的 4 个例子

Figure 2(b) 展示的是**平均池化**在 4 个 sit/stand 视频上的预测。如果换成 Transformer 的预测（3 个种子）：

| 视频 | 平均池化 | Transformer |
|---|---|---|
| CharlieAndTheChocolateFactory（sit） | stand ×3，错 | sit ×3，对 |
| BIG_FISH（stand） | sit ×3，错 | stand ×1，turn ×2 |
| AMADEUS（sit） | sit ×3，对 | fencing ×2，sit ×1 |
| RETURN_OF_THE_KING（stand） | stand ×3，对 | stand ×2，talk ×1 |

目前的图和正文没有问题：图只声称展示平均池化的结果。但如果以后有人在图里加 Transformer 的结果，需要知道并不是 4 个例子都被修正了。
