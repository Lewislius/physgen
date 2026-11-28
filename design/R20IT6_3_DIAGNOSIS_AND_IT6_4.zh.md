# R20IT6.3 诊断与 IT6.4（稳定性优先）设计

日期：2026-11-22
对象：IT6.3 `R20IT6.3-contextual-ffn-v3`（71481/73358，400 步完成，40/60 已评，部分控制待完成）
基线：IT6 71124、IT6.2 71279、IT2/IT3 历史结果。
本文只做诊断/设计建议，不修改已训权重、不提交新任务。

---

## 0. 结论

IT6.3 的问题不是“物理模块不够”，而是**在 IT6.2 上同时增加了多个会改变原生生成状态的模块**：

1. **LatentDetailHead**：输出端 1×3×3 卷积 48→128→128→48，alpha 0.1，带独立 σ 调度。它直接改最终 velocity，训练覆盖 85% joint/10% text-only/5% null；普通卷积不是天然高通，容易产生振铃/伪影/破碎纹理。你的“画面伪影和破碎感”与它最吻合。
2. **ContentVideoContext 全视频 attention（14/21）**：在全视频上做 flash attention，会把背景、其他人物、网纹混进来。VP033 的“背景人物半透明、与网纹混合”就是全视频混合的典型表现。
3. **第二次 context_reader**：先看视觉上下文再读 C，读到的内容依赖已经被全视频混合的 temporal；一旦 temporal 混入背景，第二次读取会把物理内容投到错误位置。
4. **NoiseSchedule 每层 σ 多项式**：每个注入层独立学习 γ(σ)，作用于路由/物理 FFN 输入/细节。它可以在某些 σ 段放大物理输入，造成“运动发急/不稳定”；训练日志里 schedule 梯度很小，但一旦系数变化就会直接影响写入。
5. **10% text-only 臂**：模型有 10% 样本在无 reasoning 下训练；正常/关闭/错 reasoning 的 16 例差异很小，说明这条臂没有带来 reasoning 收益，反而可能让物理分支的贡献被稀释。
6. **FFN 输入 operand**：IT6 原本就有，但 IT6.3 又叠加了第二次读取、全视频上下文、σ 调度；多个非线性环节共同放大条件扰动，画质/运动稳定性下降。

**分数证据**：
- IT6.3 40：SA 3.175/PC 3.550/Joint 9；60：SA 3.083/PC 3.617/Joint 12。
- IT6 40：SA 3.125/PC 3.775/Joint 8；60：SA 3.017/PC 3.800/Joint 10。
- IT6.2 40：SA 3.025/PC 3.725/Joint 7；60：SA 2.983/PC 3.717/Joint 12。
- IT3 40：SA 3.075/PC 3.800/Joint 9；60：SA 2.983/PC 3.833/Joint 12。
- IT6.3 的 SA 小幅上升，但 **PC 下降**；normal 16 例 SA 3.3125/PC 3.8125/J5，off 3.25/3.75/J4，reasoning_swapped 3.3125/3.875/J5；normal 并不优于 off/wrong。物理执行没有带来 PC 收益。

**画面证据（现有抽帧）**：
- VP004：无 IT6 的大色块，但尺子大体平直，缺口前段就有；未见弯折→裂纹传播。
- VP019：尖端近景横移，无完整投掷/摆动/落地；SA2/PC5，PC 仍是评估器失真。
- VP026：两人重现，但红黑带状物与衣物/身体混合拉伸，手臂/局部轮廓重叠形变。
- VP033：前景人物异常俯倒/翻转后退出；背景人物半透明并与网纹混合；无清楚双手拦网。

---

## 1. 模块级归因（先做，不加新训练）

IT6.3 已实现同权重控制，先用它们定位“画质变差/运动发急/伪影”来自哪个模块：

| 控制 | 关闭 | 预期诊断 |
|---|---|---|
| `detail_off` | LatentDetailHead | 若伪影/破碎明显减少 → 细节头是主因；直接删除 |
| `schedule_off` | 所有 σ 调度（γ=1） | 若运动不再“发急”、稳定性恢复 → 调度是主因；删除或冻结 |
| `execution_off` | 14/21/28 的物理 FFN 输入 | 若画质/PC 改善 → 物理执行有害；回到 IT6 执行 |
| `content_context_off` | 全视频/局部 temporal | 若 VP033 的半透明/网纹混合减少 → 全视频 attention 是主因 |
| `context_read_off` | 第二次 context_reader | 若物理内容投错位置减少 → 第二次读取是主因 |
| `routing_off` | 0/7 的 routing-only | 若 VP026 主体再次丢失/SA 下降 → routing 是保留项 |
| `local_features_off` | 3×3×3 局部上下文 | 若画质/形体改善 → 局部输入有害 |

这些控制已经在 `EXECUTION_MODES` 里实现，不需要重新训练；先把它们跑完，按“画质/运动/VP026/VP033”四项记录。**不要在没有归因前再加新模块。**

---

## 2. IT6.4：稳定性优先的修正设计

### 2.1 保留（有证据或低成本）

| 模块 | 理由 |
|---|---|
| IT6 的逐词 C（SourceMemory） | 消除 256 槽塌缩；来源身份保留 |
| IT6 的 post-text query + 3×3×3 局部上下文 | 查询接地 |
| IT6 的 FFN 输入 operand（单次原生 FFN） | IT6 稳定；不新增第二读取/全视频混合 |
| 0/7 的 routing-only（IT6.3） | VP026 两人重现，SA 上升；低风险 |
| 过程 state KL（局部邻域） | 已有；保留，不新增 order/endpoint（用户已删除） |
| 85/5 条件臂（joint / joint-null） | 回到 IT6 的训练稳定性；删除 10% text-only |

### 2.2 删除/回退（当前证据指向有害）

| 模块 | 处理 | 理由 |
|---|---|---|
| LatentDetailHead | **删除**（或 alpha=0，先 detail_off 验证） | 输出端卷积直接改 velocity；伪影/破碎/振铃风险；无独立证据证明提升细节 |
| NoiseSchedule 每层 σ 多项式 | **删除/冻结 γ=1** | 可放大某些 σ 段物理输入，造成运动发急/不稳定；训练日志无收益证据 |
| ContentVideoContext 全视频 14/21 | **回退为仅 28 层局部 5×5×5** 或全部关闭 | 全视频混合导致背景半透明/网纹混合；VP033 反证 |
| 第二次 context_reader | **删除** | 依赖被混合的 temporal；多一次读取/写入，放大扰动 |
| 10% text-only 臂 | **删除** | reasoning_swap 仍 10/16 不变；没有收益，可能稀释物理分支 |
| 14/21 的 execution | 先 **execution_off** 对照；若 off 更好则回退到仅 28 或 IT6 的 5 站点 | normal 不优于 off；需归因 |

### 2.3 IT6.4 的执行结构

```
原生 self-attn + text attn（0/7 routing-only）+ FFN（features + operand）一次
0/7: route_query/route_key 只改原生 caption 的注意力偏置；V 原生
14/21/28: IT6 式 FFN operand:
    u = SiLU(W_c read) * W_v([features, local])
    result = semantic + native.ffn(features + u) * fg
28: 可选 5×5×5 局部 content attention（仅局部，不做全视频）
无 detail head / 无 σ 调度 / 无第二 reader
```

- 这是“IT6 稳定执行 + IT6.3 routing 修正 + 一个局部 content attention”的最小组合。
- 如果 `execution_off` 显示物理执行整体有害，则进一步回退到 IT6 的 14/21/28 结构；先恢复画质，再加回一个模块。

### 2.4 训练

- 1600 条、400 步、85% joint / 5% joint-null（回到 IT6 的 95/5）。
- base LoRA rank32；阶段 128+272。
- 过程 state KL 权重 0.03（IT6）或 0.05；不新增 order/endpoint（用户已删除）。
- 不加 text-only 臂；不加 detail/schedule 参数。
- 参数预计 ~1.0–1.1B（比 IT6.3 少 detail/schedule/second reader）。

### 2.5 验收

**Gate 0（现有 IT6.3 控制，不训练）**
- detail_off / schedule_off / execution_off / content_context_off / context_read_off / routing_off / local_features_off。
- 记录：画质（伪影/破碎/半透明/色块）、运动稳定性（是否发急/突变）、VP026 主体、VP033 形体、PC/SA/Joint。
- 目标：找出“画质变差/运动发急”的主因；如果 detail_off 或 schedule_off 恢复，直接删除对应模块。

**Gate 1（IT6.4 400 步）**
- 画质：不差于 IT6；无新伪影/破碎/半透明混合；运动稳定性接近 IT6。
- VP026：两人保留；SA ≥3。
- VP033：形体/动作不差于 IT6；额外肢体计数不增加。
- 40：PC ≥3.75，SA ≥3.15，Joint ≥11；不低于 IT6。
- 60：PC ≥3.80，SA ≥3.05，Joint ≥14（向 IT2 靠拢）。
- 如果 routing 仍伤 PC，先关 routing，保画质/PC，再单独加回。

**Gate 2（物理增强，一次只加一个）**
- 只有在 Gate 1 稳定后，才加：局部 content attention（28 层）→ 800 步/更多数据 → 过程 final/rank（需用户确认，因已删除 order/endpoint）→ 其他。
- 每次 16/40 对照；不一次加多个。

---

## 3. 为什么 IT6.4 比 IT6.3 更可能恢复画质/稳定性

| 问题 | IT6.3 | IT6.4 |
|---|---|---|
| 伪影/破碎 | detail head 输出卷积 + 全视频混合 + 第二 reader | 删除 detail head/第二 reader；只保留 IT6 的 FFN operand |
| 运动发急/不稳 | 每层 σ 调度 + 全视频 attention | 删除 σ 调度/全视频；只用局部/IT6 执行 |
| 半透明/网纹混合 | ContentVideoContext 全视频 | 删除全视频；局部 5×5×5 或关闭 |
| PC 下降 | 多模块叠加、normal 不优于 off | 回到 IT6 执行 + routing（有 SA 证据）；先保 PC |
| reasoning 不变 | 10% text-only 臂 | 删除；回到 95/5；reasoning 归因以后单独做 |
| 细节 | detail head 无证据、可能伪影 | 用 IT6 tail + base LoRA；细节头只在有证据时加回 |

---

## 4. 苏格拉底复核（8 轮）

**R1：为什么 IT6.3 的 SA 上升、PC 下降？**
routing-only 可能让 caption 注意力更集中（SA 升），但 detail head/全视频/第二 reader/σ 调度改变了生成状态，PC 下降。normal 16 例不优于 off/wrong，说明物理执行没有带来 PC 收益；SA 收益可能来自 routing/LoRA，而不是执行。

**R2：为什么“运动发急”？**
σ 调度可以在某些噪声段放大物理输入；全视频 attention 会把远处/背景 token 拉进来，产生非局部跳变；第二 reader 依赖混合上下文，写入方向不稳定。先 schedule_off/content_context_off 验证。

**R3：为什么“伪影/破碎”？**
detail head 是输出端 1×3×3 卷积，直接改 velocity；普通卷积不是高通，可能放大噪声/振铃；训练覆盖 text-only/null 臂，可能学到通用修补而非物理。先 detail_off 验证；若确认，删除。

**R4：为什么“半透明/网纹混合”？**
全视频 attention 在 14/21 把背景/其他人物混入；VP033 背景人物半透明+网纹混合是典型。回到局部 5×5×5 或关闭。

**R5：routing-only 是否值得保留？**
VP026 两人重现、SA 上升；routing_off 的 SA 3.1875 vs normal 3.3125，Joint 3 vs 5。保留，但监控 PC；如果 routing 伤 PC，先关。

**R6：为什么删除 10% text-only 臂？**
它没有让 reasoning_swap 产生差异（10/16 不变）；反而可能让模型在无 reasoning 下学习，稀释物理分支。回到 IT6 的 95/5；reasoning 归因以后单独做。

**R7：为什么不在 IT6.4 加 order/final 损失？**
用户在 IT6.3 明确删除 order/endpoint；先不违背。过程问题先靠 state KL + 局部 content；如果 Gate 1 后仍不完成，再向用户申请 final/rank（不是偷偷加回）。

**R8：IT6.4 能超过 ProPhy 吗？**
先恢复 IT6 画质/PC，再谈超过。IT6 PC 3.775/60 3.800，已经接近 ProPhy 的 65%；但 600 仍未知。IT6.4 的目标是先回到 IT6 水平并修 VP026/VP033；之后用 800 步/更多数据/局部 content 逐步加。不要用一堆不稳定模块假装超过。

---

## 5. 下一步

1. **先跑 IT6.3 已有控制**（不训练）：detail_off、schedule_off、execution_off、content_context_off、context_read_off、routing_off、local_features_off；记录画质/运动/VP026/VP033/PC。
2. **按归因删除**：detail head、σ 调度、全视频 14/21、第二 reader、10% text-only 中确认有害的项。
3. **IT6.4 400 步**：IT6 执行 + routing-only + 可选 28 层局部 content；95/5；400 步。
4. **Gate 1**：画质不差于 IT6、运动稳定、VP026 保留、PC≥3.75、SA≥3.15、Joint≥11。
5. 稳定后再一次加一个物理杠杆：局部 content → 800 步/数据 →（申请）final/rank。
6. 不要在画质/稳定性未恢复前加 detail head/σ 调度/全视频/第二 reader。

---

## 6. 一句话

IT6.3 不是物理更强，而是 **detail head + σ 调度 + 全视频 attention + 第二 reader + text-only 臂**叠加，把 IT6 的稳定性弄丢了；PC 3.550、normal 不优于 off/wrong、VP033 半透明网纹混合都是证据。IT6.4 先做“稳定性优先”：回到 IT6 的 FFN operand + 逐词 C，只保留 0/7 routing-only 和可选的 28 层局部 content，删除 detail/schedule/全视频/第二 reader/text-only；先用现有控制归因，再 400 步 Gate 1。物理增强一次只加一个，不再堆模块。
