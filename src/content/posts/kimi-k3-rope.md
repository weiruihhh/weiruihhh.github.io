---
title: "Kimi K3 为什么放弃了 RoPE？"
published: 2026-12-28
description: "从线性 Attention 推导出状态矩阵 S，说明衰减机制如何隐式编码相对位置，并对照 KDA 的官方公式与实验结果。"
tags: [大模型, Attention, KDA, RoPE]
category: 大模型
draft: false
---

原版 RoPE 对 Q、K 做旋转，点积时自然带入相对位置 $i-t$，即 $(R_tq_t)^\top(R_ik_i)=q_t^\top R_{i-t}k_i$。

Kimi K3 则别出心裁，放弃了 RoPE，而是引出了 **<span class="md-purple">KDA(Kimi Delta Attention) 来获取相对位置信息</span>**。它的主干架构里每 3 层 KDA 接 1 层 Gated MLA，末尾再加 1 层 Gated MLA。**<span class="md-purple">所有 MLA 层都不再对 Q、K 做显式位置旋转（NoPE）。</span>**

那么为什么 KDA 能替代 RoPE 呢？

## KDA 中的 S 和 Q、K、V 有什么关系？

### 从 Attention 推导出 S

对于单个 Head，$q_t,k_t\in\mathbb R^{d_k}$，$v_t\in\mathbb R^{d_v}$，均用列向量表示。

对于标准的 Attention 机制，假设输入了三个 Token，每个 Token 都会生成自己的 Q、K、V。

那么计算第三个 token 的 Attention 时，有：$o_3=\operatorname{Softmax}\left(\frac{q_3^\top K^\top}{\sqrt{d_k}}\right)V$

采用列向量表示各个 Token，展开来看：$o_3=a_{31}v_1+a_{32}v_2+a_{33}v_3$，其中 $a_{3i}$ 是经过 Softmax 归一化的注意力权重。

接下来我们去掉 Softmax 和缩放项，只关注最简单的线性 Attention。此时第 $t$ 个 Token 的输出为 $o_t=\sum_{i=1}^t(q_t^\top k_i)v_i$。

因为 $q_t^\top k_i$ 是标量，有结合律：$(q_t^\top k_i)v_i=v_i(k_i^\top q_t)=(k_iv_i^\top)^\top q_t$。

所有项都乘同一个 $q_t$，把它提到求和外面，得到 $o_t=(\sum_{i=1}^t k_iv_i^\top)^\top q_t$。

> **<span class="md-green">注意这里的结合律肯定不能直接套到带 Softmax 的 Attention 上。</span>**

我们把括号里的矩阵记作 **<span class="md-pink">$S_t=\sum_{i=1}^t k_iv_i^\top$</span>**，维度为 $d_k\times d_v$。下标 $t$ 表示已经处理完前 $t$ 个 Token。

写成递归形式有：**<span class="md-pink">$S_t = S_{t-1} + k_tv_t^\top$</span>**

最终输出：**<span class="md-pink">$o_t=S_t^\top q_t\in\mathbb R^{d_v}$</span>**

> **<span class="md-green">其实本质上，Query 的作用就是拿着当前的 Q，去历史的 K 中寻找匹配项，再取出对应的 V。可以把 KV 理解成记忆，乘 Q 的时候就代表读取 Q 相关的记忆。所以推理时我们需要保存 KV Cache。</span>**

## S 为什么会包含位置信息？

其实刚才我们推导的这个 S 本身并不具备顺序感知能力。

对于两个 token 的情况：$S_2=k_1v_1^\top+k_2v_2^\top$

即使交换两个 Token 的输入顺序：$S'_2=k_2v_2^\top+k_1v_1^\top$

最终的结果也没有什么不同。

也就是说，固定每个词的 KV，只交换输入顺序，最后用同一个 Query 去读，得到的结果完全一样。并不能解决“小红喜欢小明”和“小明喜欢小红”这个区分问题。

真正能显现出位置信息的是 **<span class="md-purple">衰减机制的引入。</span>**

### 引入衰减机制

在最简单的线性注意力中加入衰减系数 $\alpha$，得到 $S_t=\alpha S_{t-1}+k_tv_t^\top$。假设 $\alpha=0.8$，每写入一个新词，旧记忆就保留 80%。

我们还是以“小红喜欢小明”的例子来说明为什么加了衰减机制后就能显现出位置信息了。

把每句话拆成 3 个词，读完后都问同一个问题：“谁被喜欢？”，即固定 $q=(1,0)^\top$。

此外为了方便计算，假设：

- 人名共用一个 Key：$k_{\text{人名}}=(1,0)^\top$
- “喜欢”的 Key：$k_{\text{动词}}=(0,1)^\top$，其 Value 假设零向量。
- 人名的 Value 用来区分是谁，小红为 $(1,0)^\top$，小明为 $(0,1)^\top$

q 和人名 Key 的点积为 1，和动词 Key 的点积为 0。所以 $S_t^\top q$ 只读出人名信息，两个分量分别对应小红和小明。

从 $S_0=0$ 开始，每写入一个词，就用同一个 Q 看一眼状态里的人名信息。

| 读到第几个词 | 小红喜欢小明 | $S_t$ | 小明喜欢小红 | $S_t$ |
| --- | --- | --- | --- | --- |
| 第 1 个词 | 小红 → $(1,0)$ | $\begin{pmatrix}1&0\\0&0\end{pmatrix}$ | 小明 → $(0,1)$ | $\begin{pmatrix}0&1\\0&0\end{pmatrix}$ |
| 第 2 个词 | 喜欢 → $(0.8,0)$ | $0.8\begin{pmatrix}1&0\\0&0\end{pmatrix}+\begin{pmatrix}0&0\\0&0\end{pmatrix}$ | 喜欢 → $(0,0.8)$ | $0.8\begin{pmatrix}0&1\\0&0\end{pmatrix}+\begin{pmatrix}0&0\\0&0\end{pmatrix}$ |
| 第 3 个词 | 小明 → $(0.64,1)$ | $0.8\begin{pmatrix}0.8&0\\0&0\end{pmatrix}+\begin{pmatrix}0&1\\0&0\end{pmatrix}$ | 小红 → $(1,0.64)$ | $0.8\begin{pmatrix}0&0.8\\0&0\end{pmatrix}+\begin{pmatrix}1&0\\0&0\end{pmatrix}$ |

可以看到，加入衰减后，这两个句子的 $S_3$ 不再相同，同一个 Q 能区分出了人名出现的早晚，即显现出了位置信息。

> **<span class="md-green">此外，在“A 喜欢 B”这个句式里，后出现的 B 恰好是被喜欢的人。换成“小明被小红喜欢”，小明仍然是被喜欢的人，却排在了前面。衰减提供了顺序线索，谁喜欢谁还需要模型结合句式来判断。</span>**

那么问题来了，为什么加入了衰减机制，就能体现出来了相对位置信息呢？

还是从 $S_t=\alpha S_{t-1}+k_tv_t^\top$ 上分析，更抽象意义上，把 0.8 换成常数 $\alpha$，去除 S 合并后其实能得到 $S_t=\sum_{i=1}^{t}\underbrace{\alpha^{t-i}}_{\text{相对位置}}k_iv_i^\top$，相对位置 $t - i$ 就隐藏在衰减的次数上。

乘上 q 之后就是 $o_t=\sum_{i=1}^{t}\underbrace{\alpha^{t-i}}_{\text{位置因素}}\underbrace{(q_t^\top k_i)}_{\text{内容相关性}}\underbrace{v_i}_{\text{实际内容}}$ **<span class="md-red">两个 Token 之间相隔多少步，历史信息就经历了多少次状态更新。</span>**

**<span class="md-purple">所以 K3 系列并没有虽然没用 RoPE，但是并没有放弃相对位置信息，而是隐藏在了历史信息的状态更新里。</span>**

## Kimi K3 官方 KDA 公式

KDA 中并没有把衰减因子固定为某个值，而是根据输入动态生成：$A_t=(I-\beta_tk_tk_t^\top)\operatorname{Diag}(\alpha_t)$

:::note[<span class="md-green">详细拆解 $A_t$ 的这两部分数学含义</span>]

- 首先 $\operatorname{Diag}(\alpha_t)$ 就是 **<span class="md-purple">逐通道的衰减</span>** 了，而不是设置一个全局的衰减因子。像 $\alpha_t=\begin{bmatrix}0.9\\0.5\end{bmatrix}$，每一行的衰减都不同。
- 对于 $I-\beta_tk_tk_t^\top$；假设经过归一化的 Key 为 $k_t=\begin{bmatrix}1\\0\end{bmatrix}$，那么：$k_tk_t^\top=\begin{bmatrix}1\\0\end{bmatrix}\begin{bmatrix}1&0\end{bmatrix}=\begin{bmatrix}1&0\\0&0\end{bmatrix}$（实际上对于单位向量 $k_t$ 而言，$k_tk_t^\top$ 结果即为 **<span class="md-purple">正交投影矩阵</span>**）。它的作用就是筛出在当前 key 这一方向或者说是通道的历史记忆，其他的正交记忆清除。而 $I-k_tk_t^\top$ 则恰好取个补集，表示只清除 Key 方向的所有历史记忆，其他正交记忆都保存了。最终的 $I-\beta_tk_tk_t^\top$ 就表示我们不希望彻底清除 Key 方向的所有历史记忆，而是以衰减的形式，保留一部分。总之，这一部分的含义就是希望对 Key 方向的旧记忆部分保留，对其他方向正交记忆完全保留。

:::

:::note[<span class="md-green">为什么 Delta Rule 还有修正记忆功能？</span>]

将衰减后的历史记忆记作：$\bar S=\operatorname{Diag}(\alpha_t)S_{t-1}$

那么原公式变为：$S_t=(I-\beta_tk_tk_t^\top)\bar S+\beta_tk_tv_t^\top$

展开括号对公因式进行组合可以得到：$S_t=\bar S+\beta_tk_t(v_t^\top-k_t^\top\bar S)=\bar S+\beta_tk_t(v_t-\bar S^\top k_t)^\top$

$v_t$ 表示新的记忆，而 $\bar S^\top k_t$ 则可以理解为历史记忆里，当前 Key 所对应的旧 Value。**<span class="md-purple">$v_t-\bar S^\top k_t$ 就表示新旧记忆的差</span>**

:::

写入时更新 $S_t=A_tS_{t-1}+\beta_tk_tv_t^\top$，读取时仍然计算 $o_t=S_t^\top q_t$。

:::note[<span class="md-green">真实 KDA 中的 t−i 藏在哪里？</span>]

令 $B_i=\beta_i k_iv_i^\top$，则 $S_t=A_tS_{t-1}+B_t$。从零状态出发，展开三步得到 $S_3=A_3A_2B_1+A_3B_2+B_3$。

第 1 个 Token 经历了两次变换，第 2 个经历了一次，第 3 个刚写入。因此，第 $i$ 个 Token 对第 $t$ 个输出的贡献为 $\beta_i[q_t^\top(A_t\cdots A_{i+1})k_i]v_i$，括号内共有 $t-i$ 个状态转移矩阵。

:::

与 RoPE 的 $q_t^\top R_{i-t}k_i$ 对照来看，RoPE 的旋转角由距离和频率决定。**<span class="md-purple">KDA 中距离决定连乘多少个矩阵</span>**，沿途的 Token 还会决定每个矩阵的具体取值。因此相隔同样远，信息保留下来的程度也可能不同。

## Kimi K3 的实验结果

K3 在 MLA 里搞了保留 RoPE 和去掉 RoPE（即 NoPE）的两个版本。都训练了 1.4T Tokens，在 8 项评分上总体有进步。

| 评测 | MLA 保留 RoPE | MLA 使用 NoPE | 分差 |
| --- | --- | --- | --- |
| RULER | 78.8 | 84.3 | +5.5 |
| MRCR | 22.0 | 29.6 | +7.6 |
| LongBench V2 | 35.4 | 35.0 | −0.4 |
| RepoQA | 66.5 | 68.5 | +2.0 |
| **8 项平均** | **51.8** | **54.5** | **+2.7** |

kimi 作者推测，KDA 已经提供了顺序和远近信息，再给全局 MLA 加上 RoPE，可能让它过度依赖短距离的顺序模式，影响向更长上下文迁移。

## \*KDA 与 RNN、LSTM、GRU 的关联

从公式上和记忆的衰减机制上来看，很容易把 KDA 和 LSTM 的遗忘门、输入门啥的联想起来。

- LSTM：$C_t=\underbrace{f_t\odot C_{t-1}}_{\text{遗忘门}}+\underbrace{i_t\odot\tilde C_t}_{\text{输入门}}$，$h_t=o_t\odot\tanh(C_t)$
  - $f_t$：决定保留多少历史记忆。
  - $i_t$：决定写入多少新信息。
  - $o_t$：决定输出多少记忆信息。
- GRU：$h_t=\underbrace{(1-z_t)\odot h_{t-1}}_{\text{保留旧记忆}}+\underbrace{z_t\odot\tilde h_t}_{\text{写入新记忆}}$ 通过更新门控制新旧记忆的比例，重置门则参与候选状态的生成。
- KDA：$S_t=\underbrace{(I-\beta_tk_tk_t^\top)\operatorname{Diag}(\alpha_t)S_{t-1}}_{\text{保留并修正旧记忆}}+\underbrace{\beta_tk_tv_t^\top}_{\text{写入新记忆}}$，$o_t=S_t^\top q_t$

其实物理上理解都是 **<span class="md-purple">保留旧记忆和写入新记忆的两部分</span>** 组成（甚至 LSTM 也能推导出隐式的位置信息）。

不过 KDA **<span class="md-purple">是矩阵记忆而不是向量</span>**，**<span class="md-purple">通过 Query 去检索记忆，而不是一个输出门去筛选记忆</span>**。此外，前面也提到了，KDA 的 Delta Rule，不仅会对记忆保留，**<span class="md-purple">还有修正作用</span>**。

## KDA 的优劣势分析

### 优势

1. 计算复杂度从 $O(N^2d)$ 变为 $O(Nd^2)$
2. 记忆开销固定：只需维护固定大小的状态矩阵 S，历史记忆占用不会随序列长度增长，有利于降低长上下文 Decode 阶段的访存压力。
3. 隐式相对位置，无需额外添加 RoPE，节省步骤。

### 劣势

1. 记忆相关的都有远距离遗忘的风险。
2. 固定大小的记忆矩阵 S，虽然减轻了计算，但也限制了历史信息的保存容量。
