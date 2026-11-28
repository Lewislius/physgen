# R20IT6 审阅与 IT6+ 设计优化（基于代码与训练日志）

日期：2026-11-21
范围：`experiments/physical_content_r20i6`，当前正式 run `71124 / r20it6_source_local400`，最后观测 update 205/400。无正式 40/60/600 视频或分数。

---

## 0. 结论

IT6 是 IT2/3 线上一次**真实的结构改进**，但不是能全面超过 ProPhy 的终版：

1. **已解决的表征问题**：256 槽重采样 → 完整逐词 C；route/execute 双 C → 单一来源 C；物理查询从“文本更新前”改为“文本更新后 + 3×3×3 局部上下文”；删除直接 C→V 写入，改为 Q/K + 条件视觉联合 FFN 输入修正。这些直接针对 IT3 的槽塌缩（execute 槽内去均值能量 1.96%、c_pair_cosine 0.888）和 V 写入损伤。
2. **未解决的核心问题**：执行仍是整块 `write_gain · output(conditioned − reference)` 的全局残差；没有有序因果变量；局部上下文只进查询/FFN 输入，没有 token 级局部执行；没有文本侧语义注入；新增的 read matching 在训练中**没有学习**（0.690→0.694）；process 项加权后仅约总损失的 0.25%；1.724B 可训练参数 + 400 步/1 epoch；训练片段 2.67s vs 评测 5.06s。
3. **因此上限**：IT6 可能把 PC 从 IT2 的 65% 再抬一点，但没有机制把 SA 从 27.5% 提到 ProPhy 的 32.0%，也没有机制把 Joint 从 23.3% 提到 26.5%。它的新目标太弱，执行仍是全局的，SA/过程完成度没有独立杠杆。

**建议**：让当前 71124 跑完 400（约 45 分钟）并完成 40/60/600，用它检验“逐词 C + 去 V 写 + FFN 修正”三个假设；随后做 **IT6+ 最小改动**（路径分离执行、替换 L_read、强化 process/final-state、文本侧记忆、冻结/LoRA 原生副本、TRE/重加权），而不是继续在整块差分上加模块。

---

## 1. IT6 机制清单 vs IT2/3

| 维度 | IT2 | IT3 | IT6 | IT6 想解决 | 实际证据 | 剩余问题 |
|---|---|---|---|---|---|---|
| C 表示 | 256 槽 route/execute，route 从读出值、execute 从 Q 更新 | 同上 + specific 残差 | 完整逐词 C：`C_j=N_j+W_update LN(H_j+Attn(H_j,Q))`，长度=词数 | 地址/执行脱节、槽均值稀释 | `complete_word_count_not_query_count=[9,5]`；word_update 梯度正 | 256 个 query 仍组织全词；无相位/时间；无生成证据 |
| 物理查询 | 文本更新前 norm3 输入 | 文本更新前 | 文本更新后 semantic + 3×3×3 depthwise 局部上下文 | 读取脱离当前主体/接触/局部形体 | `local_off` 输出敏感度 0.348；`different_source` 11.07 | 局部只在 query/FFN 输入；执行仍全局 |
| 执行 | Q/K 条件更新 + 整块差分 | Q/K/V 条件更新 + write_gain 1.5 | 去 V 写；Q/K + `u=SiLU(W_c read)*W_v[ffn;local]`，`ffn_input+=W_update u` | 直接 V 写损伤；Q/K-only 内容不足 | IT3 value_off PC 4.0/SA 3.1875/Joint 4；ffn_update 梯度正 | **仍是整块 conditioned−reference 差分**；Q/K/FFN 差异可全局改色/形变 |
| 监督 | FM/tail + route 均值 | FM/tail + route 均值 | FM/tail + L_read + process(spatial+temporal) | 无关 reasoning 无惩罚；过程停滞 | L_read 0.690→0.694（未学）；process 加权 ~0.0006；process contract correct/static 0，stall 0.66 | L_read 权重 0.0005 且平；process 0.03 且全局；无 final/order |
| 参数 | 1.575B | 1.575B | **1.724B**（physics_video 818M、physics_read 331M、physics_write 236M、enhancement 282M、LoRA 57M） | 更强执行 | 全尺寸 48.16 GiB training / 57.8 GiB 分项检查 | 比 IT3 更大；1600 样本/400 步=1 epoch |
| 注入 | 0/7/14/21/28 整块 | 0/7/14/21/28 整块 | 同 5 整块 | 多层但不集中后部 | 5 个深度匹配副本 | 不是 progressive/anisotropic；5 处同构 |
| 数据 | 1600/400 | 1600/400 | 1600/400 | 同协议 | — | 2.67s vs 5.06s；human 22.4% vs benchmark 32%；caption 145 vs 16 词 |
| 评测 | 40/60/600 | 40/60/600 | 40/60/600 计划 | 同协议 | 无正式结果 | 无按 category/action、无过程检查表、无 3 seeds、无画质指标 |

---

## 2. IT6 相比 IT2/3 真正解决了什么

### 2.1 表征：从“256 个会塌缩的槽”到“完整逐词 C”

IT3 的 `execute` 槽内去均值能量只剩 1.96%，`c_pair_cosine` 0.888；256 个 slot 近似一个向量。IT6 的 C 长度等于来源词数，每个词保留自己的 native Wan 编码 `N_j`，Qwen 增强 `W_update LN(H_j+Attn(H_j,Q))` 回到同一个词。物理 K/V 投影同一份 C，不再有 route/execute 两套地址。这是**正确的方向**：来源身份不再被固定槽和公共更新稀释。

但要注意：`Q` 仍是 256 个 query；`back_to_words` 把 query 的增强分配回词。若 256 个 query 塌缩，逐词 C 仍可能同质。当前报告没有 query pairwise cosine/使用熵，建议补测。**逐词 C 解决的是“词身份”，不是“词顺序/时间”。**

### 2.2 查询：从“文本更新前”到“文本更新后 + 局部上下文”

IT3 用 `norm3` 输入（文本更新前）做物理查询；IT6 用 `semantic`（文本更新后）并加 3×3×3 depthwise 局部上下文。`local_query` 零初始化，初始不影响原生；训练后可把当前主体/场景/接触/局部形体带入读取。机制检查 `local_off` 输出敏感度 0.348，`different_source` 11.07，说明局部/来源路径确实影响输出。**这是对的，但局部只影响“读什么”，不影响“在哪里执行”。**

### 2.3 执行：删除直接 V 写，加入条件视觉联合 FFN 修正

IT3 把 `value_update(read_c)` 直接加到被读取的 V；IT6 保留 V 原生，改为：

```
u_i = SiLU(W_c read_i) * W_v[FFN_input_i; local_i]
FFN_input_i <- FFN_input_i + W_update u_i
```

所有中间宽度 3072（FFN 内部 14336），无低维瓶颈；`W_update` 零初始化。`condition` 选择操作，`visual` 用当前视觉+局部特征塑形。这比 Q/K-only 更有内容执行能力，也避免了“公共 C 内容直接加到 V、被所有目的位置取走”的损伤路径。IT3 value_off 的 16 例 PC 4.0/SA 3.1875/Joint 4 支持这个方向，但样本很小。

### 2.4 监督：read matching + process

- L_read 用实际生成读取 `r` 与 `LayerNorm(stopgrad(h_after_text))` 的余弦，和 donor memory 的 `wrong_read` 做 `softplus((wrong-own)/0.2)`；不新增分类头，不跑错误视频。方向是对的：它想惩罚“读错来源”。
- process 用 `x0_hat` 的空间区域分布 + 时间分布匹配；`correct/static=0`、`artificial_stall=0.66`，说明它能识别停滞。方向也是对的。

**但两者目前都没有足够力量**，见下节。

### 2.5 工程

official-fresh、初始 native error 0.0、五处深度匹配、原生文本冻结、梯度/阶段/恢复、共用采样前向、两路 CFG、全尺寸检查，这些都做得扎实。IT6+ 应保留。

---

## 3. IT6 没有解决什么：12 个具体缺口

### 3.1 执行仍是整块 conditioned−reference 全局残差

`GroundedPhysicalBlock.forward`：

```
reference = _execute(state, ..., read=None)
conditioned = _execute(state, ..., read, local, execute_ffn)
return write_gain * output(conditioned - reference)
```

差值包含 self-attention Q/K 变化、text cross-attn、FFN 输入修正；它被加到视频 state 的所有 token 上。**去 V 写只删掉了一条损伤路径，没有改变“整块差分可以全局改色/形变”的事实。** IT5 的黑帧、IT5.3 的主体消失、IT3 的形变都来自这一类全局写入；IT6 没有结构性的路径分离。

### 3.2 没有有序因果变量

逐词 C 是无序词集合；没有“初态→作用→结果”的相位/时间变量。process 项是全局区域分布匹配 + 时间分布匹配，它可以把第 3 帧的状态匹配到第 18 帧，只要分布相似。**它没有局部顺序/完成度约束。** 用户要求的“可学习物理因果潜变量”在 IT6 中不存在。

### 3.3 局部上下文只进查询/FFN 输入，没有 token 级局部执行

`LocalContext` 3×3×3 depthwise 只产生 query 的局部项和 FFN 的 `visual` 输入；最终执行仍是全局块差分。contact/collision 需要**局部残差**，不是只让全局读取“看到局部”。ProPhy 的 REB 是 token-level spatially localized；IT6 只做到 query-side。

### 3.4 没有文本侧语义注入

原生 text cross-attn 仍只读原 caption T5；逐词 C 只影响物理分支。SA 要从 27.5 到 32+，必须让原生文本路径读到 Qwen 的主体/关系/场景/材质。IT6 没有 ProPhy SEB 的等价物；它的“语义”只通过物理分支间接影响视频。

### 3.5 L_read 在训练中几乎不学习

训练日志（update 1→205）：

| 指标 | step 1 | step 50 | step 100 | step 150 | step 205 |
|---|---:|---:|---:|---:|---:|
| read_matching | 0.6903 | 0.5209 | 0.6916 | 0.6949 | 0.6938 |
| weighted_read | 0.000011 | 0.00026 | 0.000346 | 0.000347 | 0.000346 |
| generation | 0.261 | 0.481 | 0.226 | 0.232 | 0.245 |
| process | 0.0476 | 0.0240 | 0.0169 | 0.0165 | 0.0267 |
| weighted_process | 0.000028 | 0.000328 | 0.000468 | 0.000392 | 0.00062 |

- read_matching 在 0.69 附近震荡，**没有下降趋势**；`softplus(0)≈0.693`，说明 own/wrong 的余弦差≈0，模型没有学会区分来源。
- 权重 0.0005 使 weighted_read 只有 generation 的 ~0.14%；即使有梯度，也不足以塑造读取。
- donor 是“相似 caption”的来源配对，不是物理矛盾；wrong 与 own 可能物理等价，margin 本身可能是假负例。
- 更重要的是：**这是一个 correct-vs-wrong margin，和用户目标文件里“不以低余弦或故意损坏错误条件制造收益”“不引入 correct-vs-wrong margin”相冲突。** 建议把 L_read 从训练损失中移除，改为诊断；用真实下一步状态预测替代。

### 3.6 process 项太弱且全局

- 权重 0.03，`(spatial+temporal)/2`，时间项显式 0.015；加权后 ~0.0006，只有 generation 的 ~0.25%。
- `real_objective_checks` 输出梯度比 0.1%–3.1%（生成项为 1），小 Wan 探针 3.2%–9.8%。
- process 是 4×4 区域 + 全局时间分布；没有 ±2 帧窗口、没有末帧结果、没有 ranking、没有时长条件。
- 它可以在不完成动作的情况下匹配分布；`stall=0.66` 只证明能识别人为停滞，不证明生成会完成过程。

### 3.7 1.724B 参数 / 1 epoch

`parameter_count`：physics_video 818M（5 个完整 native 副本全部可训练）、physics_read 331M、physics_write 236M、enhancement 282M、LoRA 57M。1600 样本 × 400 步 / batch4 = **1 epoch**。这是 IT3/IT5 的同一问题：参数远大于数据，物理模块很可能学到训练集偏移，而不是物理规律。IT6 的参数比 IT3 还大。

### 3.8 训练/评测时长错配

训练 clip 中位 2.67s（1.33–4.44s）；评测 81 帧 @16fps = 5.06s。process 项是在 2.67s 上学的；评测要求 5s 完成。**过程完成度的一部分天花板来自数据时长，而不是模块。**

### 3.9 文本/类别分布错配

benchmark 600：Sports 422 例（70.3%）、Object Interactions 159 例；训练 human 22.4%、benchmark 32%；caption 145 词 vs prompt 16 词。IT6 没有 TRE、没有 human/sports 重加权、没有时长条件。**SA 的人体/运动失败与覆盖不足一致。**

### 3.10 注入仍是 5 个同构整块，不是 progressive/anisotropic

ProPhy 是 semantic experts（SEB）+ refinement experts（REB）+ progressive anisotropic injection；IT6 是 5 个同构整块 + 查询局部项。没有“浅层语义、中层局部、深层细节”的分工；也没有文本侧/视频侧的双路。

### 3.11 没有画质/伪影的独立约束

没有 stats/energy loss、没有零均值/正交（也不需要硬约束），但也没有任何数据驱动的“主体能量/全局统计”匹配。`write_gain=1.5`、`output` 单位初始化；全尺寸检查只验证初始等价，不验证训练后残差幅值。**IT5 黑帧的教训没有被结构性吸收。**

### 3.12 评测仍不全面

计划有 40/60/600，但没有：
- 按 category（Sports/Object Interactions）和 top action 分层；
- 过程检查表（初态/作用/结果/顺序/应有状态）；
- 3 seeds；
- VBench/清晰度/伪影率；
- 与 ProPhy 的六项通过率逐项对照；
- 600 的 matched native（现有 native 参考是 unipc + official negative，candidate 是 shifted Euler + empty T5；`reference_results.json` 明确说 matched_control_ready=false，虽然已有 70666 matched native，需要统一）。

---

## 4. 为什么这些缺口会封顶“全面超过 ProPhy”

ProPhy-Wan 600：SA 32.0 / PC 65.0 / Joint 26.5；HARD180 12.2/48.9/7.2。IT2 600：27.5/65.0/23.3。**PC 已经追平，差距在 SA/Joint。**

- IT6 的逐词 C + 去 V 写 + FFN 修正主要作用在 **PC/内容执行**；它没有一个强 SA 杠杆（文本侧语义注入），所以 SA 很难从 27.5 到 32。
- 它的 process 项太弱/太全局，无法把 Joint 从 23.3 抬到 26.5；过程不完成时，SA 和 PC 都可能卡在 3–4 分。
- 它的整块全局差分仍可能损伤 SA；即使 PC +1 点，SA −1 点，Joint 不会涨。
- 它的 1.7B/1 epoch 和 2.67s 数据限制了泛化。

**结论：IT6 是“更好的 IT3”，不是“超过 ProPhy 的架构”。** 它需要 IT6+ 的四条结构性改动：路径分离执行、文本侧语义、局部执行、有序/完成度监督；再加数据 TRE/重加权。

---

## 5. IT6+ 最小改动设计（推荐先做）

目标：保留 IT6 的逐词 C、post-text query、local context、FFN 修正；用最小代码改动去掉全局块差分和无效 L_read，补上 SA/过程/数据杠杆。预计可训练参数从 1.724B 降到 ~0.9B 以下。

### 5.1 执行：把 conditioned−reference 换成 token-local 加法残差

当前：

```
reference = _execute(state, ..., read=None)
conditioned = _execute(state, ..., read, local, execute_ffn)
return write_gain * output(conditioned - reference)
```

IT6+：

```
# native block output x and semantic state are already computed by
# native_block_with_semantic_state; do NOT recompute a reference block.
read = reader(semantic, local, memory)          # 逐词 C 读取
delta_i = W_o ( SiLU(W_c read_i) ⊙ W_v [x_i; local_i] )
delta_i = alpha_l * RMS(x_i) * delta_i / (RMS(delta_i)+eps)
x = x + delta_i
```

- 原生 block 的输出逐位保留；物理只追加 token-local 残差。
- `W_o` 零初始化；`alpha_l` 可学习（初始 0.1）。没有 gate/clamp。
- `reader` 仍用 IT6 的 post-text query + local context；`W_c/W_v/W_o` 全宽 3072，无低维瓶颈。
- 不再需要 `GroundedPhysicalBlock.native` 的完整副本；只保留 reader 的 cross-attn q/k/v/o 副本 + local/condition/visual/ffn_update。**physics_video 818M 直接移除。**
- 这从结构上消除“整块差分全局改色/形变”的路径；VP004 尺子不会再被整块差值读没。

### 5.2 监督：移除 L_read，换成真实状态预测

- 删除 `negative_memory`/`wrong_read`/`softplus` margin。它当前不学习、权重太小、且与“不做 wrong-condition margin”的约束冲突。
- 新增训练期一步转移头（推理时移除）：
  ```
  z_i = LN(W_z [read_i ; local_i ; p(t_i)])
  Δŝ_i = T(z_i, x_i)
  L_trans = ||Δŝ_i − (s_{i,t+1}^{real} − s_{i,t}^{real})||² / scale
  ```
  全宽 3072，输出 48 通道（latent 空间，不是低维瓶颈）；权重 0.10。
- 保留 process spatial+temporal，但改为 **±2 帧局部窗口** + **末帧状态** + **末帧 vs 初帧 ranking**；权重 0.10–0.20，逐项消融。
- 移除 route/read 的均值/对比目标；让生成损失 + 转移/状态损失成为唯一物理信号。正确 reasoning 的收益由真实视频预测自然产生；错误 reasoning 只作为推理控制，不作为训练 margin。

### 5.3 文本侧语义记忆（TSRM-lite）

在 3–5 个中浅层，原生 text cross-attn 之后追加：

```
h_i ← h_i + W_o^t · softmax(W_q^t LN(h_i) · (W_k^t C)^T/√d) · W_v^t C
```

- `C` 是 IT6 的逐词 C；`W_o^t` 零初始化；原生 caption K/V 冻结且仍被使用。
- 这是 SA 的主要杠杆：Qwen 的主体/关系/场景/材质进入原生文本路径。
- 每个站点独立 q/k/v/o；无 gate/clamp；全宽。

### 5.4 相位/时间

- 在逐词 C 上加入 **词位置相位嵌入**：`C_j ← C_j + e(pos_j)`；reader query 加 `p(t)`（归一化帧索引）和 duration token。
- 不把词硬分组成 16 阶段；相位是软位置编码，保留逐词身份。
- 这样 reader 可以在不同时间读取不同词段，给“初态→作用→结果”一个时间轴，而不引入伪标签。

### 5.5 参数效率

- 移除 5 个完整 native 副本：physics_video 818M → 0。
- 保留 reader（q/k/v/o + local + query/key update）~331M、condition/visual/ffn_update ~236M、enhancement 282M、LoRA 57M；约 **0.9B**。
- 可选：reader 的 q/k/v/o 初始化自 native text cross-attn 后做 LoRA rank32，进一步降参；但先保留全宽，避免用户不喜欢的低维瓶颈。
- 若仍过拟合：5 站点 → 4，enhancement rounds 2→1，RPE query 256→128（需检查）。

### 5.6 数据

- **TRE**：用同一批 1600 源视频重编码 81 帧 @16fps（5.06s）；78.4% 源视频 ≥5s；复用现有 caption/Qwen reasoning；不新增 Qwen 调用。
- **human/sports 重加权**：caption 关键词命中 human/sport/ball/athlete/player 的样本 ×1.5–2.0；不新增数据。
- 若 TRE 不允许：加 duration token + 时间尺度；明确把 2.67s vs 5.06s 列为风险。

### 5.7 评测

- 600/HARD180；按 category（Sports 422/Object Interactions 159/未标 19）和 top action 分层。
- 40/60 过程检查表：初态、作用、结果、顺序、应有状态变化；官方 PC 与过程完成度分开。
- 3 seeds（42/43/44）在 40 例。
- 画质：60 例逐视频抽帧，统计主体消失/过度形变/色块/偏色/条纹/网格/雪花/平色/细节；VBench aesthetic/sharpness 辅助。
- 控制：no_phys、reasoning_swap、local_off、ffn_condition_off、process_off、text_memory_off、transition_off、400/800。
- 目标：ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；40 PC≥3.85、SA≥3.25、Joint≥13。

---

## 6. IT7 完整设计（若 IT6+ 仍不够）

如果 IT6+ 的 600 结果显示 SA 仍低于 32 或 Joint 仍低于 26.5，升级到 R21-PHYRE v2（见 `design/R21_PHYRE_DESIGN_v2.zh.md`）：

- RPE 16 有序相位 + scene/principle/duration；
- SPE 浅层语义 FiLM；
- TSRM 文本侧记忆；
- LIRE 局部 3×3×3 细化专家；
- CSF 逐 token 状态 + 训练期转移；
- 路径分离 + 尺度等变残差 + 统计/能量损失；
- 末帧/排序/±2 帧/时长；
- TRE + 重加权 + 600 分层评测。

IT6+ 是 IT6 的最小演进；IT7 是完整重构。先做 IT6+，因为当前 71124 的结果能直接检验“逐词 C/去 V 写/FFN 修正”的假设，避免一次性推翻。

---

## 7. 苏格拉底复核（10 轮）

**R1：逐词 C 是否已经解决来源问题？**
它解决“词身份不被 256 槽稀释”，但不解决“词顺序/时间”，也不保证物理读取用上正确来源；L_read 平在 0.69 说明训练信号没有让模型区分来源。需要 transition/process 监督。

**R2：去掉 V 写是否已经解决画质损伤？**
只删掉一条路径。整块 conditioned−reference 仍包含 Q/K/FFN 差异，可以全局改色/形变。必须路径分离。

**R3：L_read 是否值得保留？**
当前不学习、权重 0.0005、donor 是相似来源（假负例风险），且与“不做 wrong-condition margin”的约束冲突。建议移除，改为真实下一步状态预测。

**R4：process 项是否足够？**
它识别停滞（0.66）但加权仅 ~0.0006，且全局 4×4/时间分布；不能保证顺序/完成。需要 ±2 帧、末帧、ranking、时长。

**R5：SA 从哪里来？**
IT6 没有文本侧语义注入；原生 text cross-attn 只读原 caption。必须加 TSRM；否则 SA 很难从 27.5 到 32。

**R6：为什么过程不完成？**
训练 2.67s vs 评测 5.06s；没有时长条件/末帧监督；process 项太弱。TRE + duration + final-state 是直接杠杆。

**R7：1.724B/1 epoch 是否过拟合？**
是。移除 5 个 native 副本可降到 ~0.9B；再加 human 重加权/TRE。若仍过拟合，再减站点/查询。

**R8：为什么 IT6 仍可能比 IT3 好？**
逐词 C 去掉了槽塌缩；去 V 写减少一条损伤；FFN 修正增加内容执行。这些是真实的机制改进，但仍需 600 验证。

**R9：IT6+ 是否又是“打补丁”？**
不是。它改的是执行信息流（整块差分 → 路径分离 token-local 残差）、监督（wrong margin → 真实转移/状态）、语义路径（仅视频侧 → 文本侧+视频侧）、数据（2.67s → 5s）。四项都是结构性改动。

**R10：如何确保不是只在 40 例上好看？**
600/HARD180 主门禁 + 分层 category/action + 3 seeds + 过程检查表 + 画质审计；40/60/16 只做归因。

---

## 8. 当前 run 的处理建议

- **不要 kill 71124**。它已到 205/400，约 45 分钟跑完；它的价值是检验：
  1. 逐词 C 是否让 PC/SA 比 IT3 更稳；
  2. 去 V 写 + FFN 修正是否减少主体/纹理损伤；
  3. process 项是否对 40/60 有可测影响（即使权重小）。
- 跑完后生成 40/60，先看实际视频：VP002/VP004/VP003/VP015 的主体/形变/过程；再看 600/HARD180。
- 若 IT6 的 SA 仍回退或 read_matching 仍平，按 IT6+ 改；若 IT6 的 SA/PC 都明显改善，IT6+ 可以只做路径分离 + 文本侧 + 数据，减少改动。
- 不要在当前 run 上改配置/权重；IT6+ 用新目录/新快照，保留 IT6 结果作为对照。

---

## 9. 未解决问题

1. TRE 是否允许（视频重编码，非新 Qwen 预处理）。
2. 400 vs 800 步：IT6 当前 400/1 epoch；IT6+ ~0.9B 参数，400 步可能仍不够。
3. L_read 移除后，正确/错误 reasoning 的归因如何验证：用推理控制（reasoning_swap）而非训练 margin。
4. transition head 的稳定性/长程一致性：先一步，多步只做消融。
5. 文本侧记忆站点数（3 vs 5）与 SA/过拟合的权衡。
6. 5 个 native 副本移除后，读者是否仍有足够容量表达物理：读者保留全宽 q/k/v/o + local/FFN，应足够；需 Gate 1 验证。
7. 600 matched native 协议：现有 70666 是 matched；需确认 solver/negative 与 candidate 完全一致。
8. ProPhy 全文未读：目前依据摘要/表 1（SEB/REB/MoPE/progressive/VLM distillation）；具体注入/数据未确认。

---

## 10. 一句话

IT6 修好了“C 的来源身份”和“V 写入”两个局部问题，但它的执行仍是全局块差分、监督仍是弱/无效的辅助项、SA/过程/数据没有独立杠杆；所以它是更好的 IT3，不是超过 ProPhy 的终版。IT6+ 的最小改动是：**路径分离的 token-local 残差 + 文本侧语义记忆 + 真实状态转移监督 + 末帧/时长/局部过程 + 冻结/LoRA 原生副本 + TRE/重加权 + 600 分层评测**。
