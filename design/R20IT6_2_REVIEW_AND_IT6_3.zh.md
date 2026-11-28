# R20IT6 / IT6.2 审阅与 IT6.3 设计（语义路由 + 内容时间关联 + 全秩过程监督 + 推理边际）

日期：2026-11-22
范围：`physical_content_r20i6`（IT6，71124/73001）与 `physical_content_r20i6_2`（IT6.2，71279/73156）。两者均已完成 400 步、40/60 和配对 16；无 600/HARD180。本文只做分析与设计建议，不修改模型、数据、评分或提交任务。

---

## 0. 结论

IT6.2 修掉了 IT6 的两个明确问题：

1. **整块 conditioned−reference 双执行差分**被移除，改成“原生 FFN 输入上的条件 operand”；参数从 1.724B 降到 1.170B；VP004/VP019 的彩色块崩坏消失。
2. **过程损失**从全局 4×4 分布改为同位置锚定的局部时空邻域（2×2/4×4，±2 时间、3×3 空间），权重 0.03→0.10，输出梯度比 11.5%–26.4%。

但 IT6.2 没有解决“超过 ProPhy”的核心问题，而且出现了新的、可定位的设计缺陷：

- **40/60 整体退步**：40 SA 3.025/PC 3.725/Joint 7；60 2.983/3.717/12。低于 IT2（3.150/3.725/11；3.050/3.750/14），40 也低于 IT3（3.075/3.800/9）。
- **语义补充造成主体/构图替代**：VP026 正常两人不完整，semantic_off 人物回来，SA 2→3。训练日志与梯度检查给出原因：`semantic_value` 是新的 value 流，且在 10% text-null/reasoning-only 臂里被训练去“补全场景”；其梯度 3.12/2.21/1.86 远大于 reader 的 ~2e-4 与 ffn_update 的 ~2e-2。它已经不是“物理补充”，而是“第二套文本值”。
- **时间模块不是跨位置关联**：`TemporalPhysicalContext` 在 reshape 后沿同一空间格点跨全部时刻做 attention；人物大幅移动后，同一格点可能已是背景或另一部位。VP033 的头颈/手臂不稳定、异常跃起/蜷缩/跌落，就是这类问题的表现。
- **过程监督仍是秩受限的分布匹配**：9 个空间 key 中心化后秩≤8，45 个时空 key 秩≤44；对正交方向的结构误差不敏感。它能识别人为停滞，但不能保证接触发生、结果出现、肢体完整。
- **reasoning 有效收益极弱**：16 例换无关 reasoning，14 例 SA/PC 完全不变；SA/PC 各只 +0.0625，Joint +1。逐词来源保真解决了接口混淆，但没有强迫执行通路使用正确过程内容。
- **PC=5 与画质崩坏同时出现**：官方 PC 评估只问“视频是否遵守物理规律”，不带 caption；空画面/抽象画面/崩坏画面可能因为没有可见违反而得 5。IT6 VP004/VP019 是 SA2/PC5，Joint 不通过。**PC=5 不是物理或画质证据。**
- **时长/速度未对齐**：1600 条训练缓存 81 帧，源 PTS 中位 2.6693s；固定 40/60 输出 81 帧@24fps=3.375s；600 协议 16fps=5.0625s。IT6.2 的时间查询用 0–1 相对索引，不用源 PTS 秒数；这会让“运动速率过快/过慢”和“过程不完成”无法被条件化。

**判断**：IT6.2 是“更好的 IT6”，但不是“超过 ProPhy 的架构”。它需要 IT6.3 的四条结构性改动：语义从 value 注入改为 routing-only；时间从同格点改为内容驱动的全视频/多尺度关联；执行从 FFN 输入 operand 改为 block 后 token-local 残差；过程监督从秩受限 KL 改为全秩直接项 + 时间排序 + 末态锚定；同时把 reasoning 训练臂从 text-null 改为 text-only，并用推理边际 CFG 与 read 重建让推理真正进入执行。

---

## 1. 分数事实

### 1.1 固定 40 / 完整 60（24fps，同 prompt/seed42）

| 版本 | 40 SA | 40 PC | 40 Joint | 60 SA | 60 PC | 60 Joint |
|---|---:|---:|---:|---:|---:|---:|
| 原生 Wan | 3.0250 | 3.6250 | 9/40 | 2.9167 | 3.6833 | 13/60 |
| IT2 | 3.1500 | 3.7250 | 11/40 | 3.0500 | 3.7500 | 14/60 |
| IT3 | 3.0750 | 3.8000 | 9/40 | 2.9833 | 3.8333 | 12/60 |
| IT6 | 3.1250 | 3.7750 | 8/40 | 3.0167 | 3.8000 | 10/60 |
| IT6.2 | 3.0250 | 3.7250 | 7/40 | 2.9833 | 3.7167 | 12/60 |

IT6.2 在 40 上退步最明显；60 与 IT3 接近，仍低于 IT2。**逐词 C、去 V 写、FFN operand、局部过程项没有转化为 40/60 的整体收益。**

### 1.2 配对 16（同一 checkpoint，推理关路）

| 模式 | SA | PC | Joint |
|---|---:|---:|---:|
| IT6.2 normal | 3.1250 | 3.9375 | 5 |
| off | 3.1250 | 3.8750 | 3 |
| reasoning_swapped | 3.0625 | 3.8750 | 4 |
| semantic_off | 3.0625 | 4.0625 | 4 |
| temporal_off | 3.1250 | 3.8750 | 3 |
| local_off | 3.1875 | 3.8750 | 5 |

- normal vs off：SA 相同，PC +0.0625，Joint +2；物理通路有弱正效应。
- reasoning_swapped：SA −0.0625，PC −0.0625，Joint −1；14/16 不变，正确推理没有稳定收益。
- semantic_off：SA +0.0625，PC +0.125（相对 normal PC −0.125），Joint −1；语义补充有收益也有损伤，VP026 是明确的构图替代。
- temporal_off：SA 相同，PC +0.0625，Joint +2；时间模块当前没有稳定收益，关闭反而 Joint 更好。
- local_off：SA −0.0625，PC +0.0625，Joint 相同；局部模块也没有稳定收益。

### 1.3 重点样本

| 样本 | IT6.2 分数 | 实际画面 | 结论 |
|---|---|---|---|
| VP004 塑料尺弯折开裂 | SA2/PC4 | 尺子可辨，但主要是直尺出现裂口，未显示可信弯折受力 | PC=4 不代表过程完成；SA 低 |
| VP019 受损标枪投掷 | SA2/PC5 | 颜色恢复，清楚尖端近景，但背景近单色，无完整投掷/落地 | **PC=5 + SA2**：官方 PC 的失真 |
| VP026 两人拉弹力绳 | SA2/PC3 | 正常只有大幅带状物，两人不完整；semantic_off 人物回来 SA3 | 语义 value 注入替代构图 |
| VP033 起跳拦网 | SA2/PC3 | 头颈/手臂轮廓不稳，异常跃起/蜷缩/跌落，无清楚双手拦网 | 时间模块同格点，不是身体部位关联 |

---

## 2. IT6.2 相对 IT6/IT3 解决了什么

| 维度 | IT3 | IT6 | IT6.2 | 解决 | 剩余 |
|---|---|---|---|---|---|
| 执行 | 整块 conditioned−reference 差分，V 写 | 同，去 V 写 + FFN 修正 | **去整块差分**；原生 FFN 输入加 operand`u=SiLU(W_c r)⊙W_v[f,local,temporal]` | 彩色块崩坏（VP004/VP019）消失；参数 1.724B→1.170B | operand 仍改原生 FFN 输入，仍可全局改状态；主体/动作未解决 |
| C | 256 槽 | 逐词 C | 逐词 C + 语义/时间 | 词身份保留 | 无顺序；语义 value 流替代构图 |
| 查询 | 文本前 | 文本后 + 局部 | 文本后 + 局部 + 时间 | 更接地 | 时间不是跨位置 |
| 语义 | 无 | 无 | 0/7/14 语义 value 注入 | 有语义补充 | **VP026 构图替代**；gradient 过大 |
| 过程 | 无 | 全局 4×4 | 局部 2×2/4×4 ±2/3×3，权重 0.10 | 有局部过程梯度 | 秩受限；无接触/结果/肢体 |
| 训练 | 85/10/5? | 95/5? | 85 joint / 10 text-null reasoning-only / 5 joint-null | 想训练推理使用 | 10% 臂把语义 value 训练成“补场景”，反而伤 SA |
| 时间 | 无 | 无 | 相对 0–1 | 有时间轴 | 无绝对秒数/时长 |

---

## 3. 为什么 IT6.2 仍不够：十条根因

### 3.1 语义补充是“第二套文本值”，不是“语义路由”

`semantic_update` 的核心：

```
q = 原请求词的原生 K
k,v = C 的 K,V
associated = Attn(q,k,v)
values = W_sem(associated)                 # 新的 value 内容
result = native_text_attention(Q_video, K_text, values)  # 用新 value 替换/混杂原生 V
```

这不是“给原生文本注意力加一个偏置”，而是**向原生文本注意力注入一套新的 value**。它可以把画面从“两个人拉绳”改成“带状物占满画面”，因为新 value 可以直接覆盖原生文本值的内容。VP026 的 semantic_off 恢复人物，正是这条通路的直接证据。

梯度检查进一步说明：

| 参数 | 层 0 | 层 7 | 层 14 |
|---|---:|---:|---:|
| semantic_value.weight | **3.1176** | **2.2095** | **1.8616** |
| reader.q/k/v | ~2e-4 | ~2e-4 | ~2e-4 |
| ffn_update.weight | 2.5e-2 | 1.6e-2 | 1.3e-2 |

语义 value 的梯度比物理 reader 大约 4 个数量级，比 operand 大约 2 个数量级。**训练实际在把语义通路当成主执行器，而不是把物理读取当成主执行器。**

### 3.2 10% text-null/reasoning-only 臂放大了这个错误

训练臂分布：joint_present 1348（84.25%）、reasoning_only 174（10.875%）、joint_null 78（4.875%）。

`reasoning_only` 臂把原生文本值置空，只保留请求 key 和 reasoning 值。为了在文本值为空时仍生成视频，模型必须让 `semantic_value` 承担**整幅场景的重建**。于是它学会了“补全主体/背景”，在正常 85% 臂里也会抢原生文本值的工作，造成构图替代。**这个臂的初衷是训练推理使用，实际训练的是语义通路当画家。**

### 3.3 时间模块是同一格点跨时间，不是跨位置关联

`TemporalPhysicalContext`：

```
query/key/value = native self-attn on state
axial reshape -> (spatial, heads, time, dim)
attention across time at the SAME spatial position
```

对 VP033：人物从画面左侧起跳、到右侧拦网；同一空间格点在前后帧可能是背景、地板或另一部位。沿同一格点读时间，无法把“同一头/手/躯干”在不同位置的 feature 关联起来。3×3×3 局部卷积只给 query 一个邻域，不改变“同一格点读时间”的结构。**所以时间模块不能解决大幅运动的形变/额外肢体。**

### 3.4 过程监督是秩受限的分布匹配

`neighborhood_state_loss` 用局部 key 的 softmax：

- 空间 2×2 cell：9 个 key（3×3 邻域），中心化后秩≤8。
- 时间 4×4 cell：45 个 key（±2 时间 ×3×3 空间），中心化后秩≤44。

预测的误差如果落在 key 张成的正交补（例如某个肢体/纹理方向整体偏移），KL 不敏感。它能识别“人为停滞/倒序”（real_process_check：exact 0，reverse 0.245，stall 0.090），但不能保证接触发生、结果出现、肢体完整。**这是“过程损失有梯度但生成不改善”的结构原因。**

### 3.5 reasoning 没有成为执行的必要条件

16 例换 reasoning，14 例 SA/PC 不变；说明模型在正常生成时几乎不依赖 reasoning。原因：

- 原生文本 caption 已经足够生成一个“看起来合理”的视频；reasoning 是额外信息，模型可以忽略。
- 物理 operand 的幅度/梯度相对生成项较小；`physics_read` 梯度只有 0.005，`physics_write` 0.216（主要来自 semantic_value/ffn_update）。
- 10% text-null 臂让 semantic_value 学会补场景，而不是让物理读取学会用 reasoning。
- 没有显式的“推理→执行”对齐目标；过程损失也不要求 reasoning。

### 3.6 PC=5 与坏画面同时出现：评估器失真

官方 PC prompt：

> “Does this video adhere to the physical laws? Rate 1–5.”

它**不带 caption**。一个空画面、抽象色块、或没有可辨物体的视频，可能因为没有“可见的物理违反”而得 5。IT6 VP004/VP019 是 SA2/PC5；IT6.2 VP019 也是 SA2/PC5。**PC=5 不代表“尺子弯折开裂”或“标枪落地”完成，也不是画质合格。** Joint（SA≥4 且 PC≥4）不通过，才是更真实的信号。

### 3.7 执行仍在原生 FFN 输入上加全宽 operand

IT6.2 去掉了整块双执行差分，但 `operand` 仍被加到 `features`，再进入原生 14336 宽 FFN：

```
result = semantic + native.ffn(features + operand) * fg
```

这会改变原生 FFN 的非线性响应，进而改变整个生成状态；它不是“block 后 token-local 残差”。全宽 operand 可以影响所有通道，造成色彩/形体变化。**“没有 V 写”不等于“没有全局写入”。**

### 3.8 时长/速度未条件化

- 训练：81 帧，PTS 中位 2.6693s。
- 固定 40/60：81 帧@24fps=3.375s。
- 600：81 帧@16fps=5.0625s。
- IT6.2 时间查询：`linspace(0,1,t)`，相对索引；不用源 PTS 秒数。

模型不知道“这段视频应该是 2.67s 还是 5.06s”，也无法把动作速率对齐到目标时长。**用户看到的“运动速率过快”有数据/条件原因，不只是采样。**

### 3.9 参数/训练预算

1.170B 可训练：enhancement 282M、physics_read 567M、physics_write 264M、LoRA 57M。1600 样本/400 步 = 1 epoch。虽然比 IT6 小，但仍远大于数据；语义/时间模块容易过拟合到训练集构图。

### 3.10 评测不全面

- 无 600/HARD180。
- 无按 category/action 分层（Sports 422、Object Interactions 159）。
- 无过程检查表（初态/作用/结果/顺序/应有状态）。
- 无 3 seeds。
- 无画质/伪影/主体消失/额外肢体统计。
- 无 quality-aware PC（collapse 过滤）。

---

## 4. IT6.3 设计：语义路由 + 内容时间关联 + 全秩过程 + 推理边际

目标：保留 IT6.2 的“原生 attention 一次、逐词 C、局部过程项、去整块差分”，用结构性改动解决上述十条。所有改动都不是 gate/clamp/fallback；它们是信息流、监督目标或评测口径的变化。

### 4.1 语义补充：value 注入 → routing-only 注意力偏置

**删除** `semantic_value`、`associated` 的新 value 流、`semantic_update` 对原生文本 V 的替换。

**改为**：在原生文本 attention 的 logits 上加一个由“请求词 ↔ C”对齐得到的偏置：

```
A_native = softmax( Q_video K_text^T / √d + B )
B_ij = (W_a read_i) · (W_b text_j) / √d      # 每视频 token × 每文本 token
h_text = A_native V_native                   # V 仍是原生 caption 值
```

- `W_a/W_b` 零初始化 → 初始严格原生。
- `B` 只重分配原生文本值的注意力，**不能合成新主体/新场景**；VP026 的“两人被带状物替代”在结构上不可能由 routing 产生。
- `B` 可按文本 token 去均值（只改变相对权重，不改变总注意力质量），这是 routing 的定义，不是防御性约束。
- 语义信息来自 `read_i`（物理读取）和 `text_j`（原请求词）；请求中的主体/工具/背景仍决定可用值。
- **删除 10% text-null/reasoning-only 臂。** 它训练 semantic_value 补场景，是 VP026 的直接原因。

### 4.2 推理边际：text-only 臂 + 推理 CFG + read 重建

**训练臂改为 85% joint（text+reasoning）、10% text-only（text 全、reasoning 空）、5% joint-null。** 这样：

- text-only 臂训练的是“没有 reasoning 时的生成”，不要求任何模块补全场景；native text 值仍在。
- joint − text-only 的差就是 reasoning 的边际效应；它可以通过推理 CFG 在推理时被放大/检验。
- joint-null 保留给原有的无条件 CFG。

**推理 CFG（可选但推荐）**：

```
v = v_text + s_text (v_joint − v_text) + s_phys (v_joint − v_text_only)
```

或者更简单：用 `v_text_only` 作为 `v_joint` 的负条件，单独一层 physical guidance。`s_phys` 在 16/40 上扫描；如果 reasoning 真有效，s_phys>0 应提升 PC/过程；如果无效，s_phys 应接近 0。**这是可证伪的归因，不是 wrong-condition margin。**

**read 重建**：训练期一个小的全宽解码器从 `read` 重建 reasoning 的池化表示：

```
L_recon = ||D(read) − Pool(reasoning_words)||²
```

权重 0.02。它不替代生成，只保证“实际执行的 read 携带 reasoning 内容”；如果 read 不携带，重建损失会推动它。不是蒸馏、不是对比、不是错误条件。

**梯度平衡**：记录 `operand RMS / features RMS`、`semantic bias RMS`、各 role 的梯度；如果 physics_read 仍只有 physics_write 的 1/40，用 per-group gradient normalization（优化器技巧，不是 gate）给 read/operand 足够信号。

### 4.3 时间关联：同格点 axial → 内容驱动全视频/多尺度

**删除** `TemporalPhysicalContext` 的 axial 同格点 reshape。

**改为**在 14/21 两层做**全视频 flash attention**，其余 3 层做局部 5×5×5 窗口：

```
q_i = W_q h_i + W_qr read_i
k_j = W_k h_j + W_kr read_j
v_j = W_v h_j
temporal_i = FlashAttn(rope3D(q_i), rope3D(k_j), v_j, window)
```

- 全视频 attention 让任意 token 在任意时间/位置找到移动的身体部位；局部窗口在其余层控成本。
- 没有轨迹、框、掩码、object slot；只是内容相似度的全视频 attention。
- Q/K 由物理 read 条件化，所以时间上下文是“物理相关”的，不是重复原生 self-attn。
- 对 VP033：手从头/肩的位置移动到球的位置，内容 attention 可以跨位置关联；同格点 axial 不能。
- 成本：8190 token 的 flash attention 在 2 层约等于原生 self-attn 的 2/30；可接受。

### 4.4 执行：FFN 输入 operand → block 后 token-local 残差

**保留**：原生 self-attn、text attn、FFN 全部原样；逐词 C；reader；local；temporal。

**改为**：

```
native_out = semantic + native.ffn(features) * fg      # 原生 block 完整输出
delta_i = W_o ( SiLU(W_c read_i) ⊙ W_v [native_out_i; local_i; temporal_i] )
native_out = native_out + alpha_l * delta_i            # W_o 零初始化；alpha 可学习
```

- 不再把 operand 加到 FFN 输入；原生 FFN 的非线性响应逐位保留。
- `alpha_l` 初始 0.1，可学习；不做 `delta/RMS(delta)`（IT6.2 已拒绝该 1/epsilon 初始化）。
- 浅层（0/7）只做 routing-only，不加 delta，避免改布局；中层（14/21）局部残差；深层（28）细节残差。这是 progressive，不是 gate。
- 这是路径分离：物理信息有自己的加法通道，不能替换原生 attention/V/FFN。

### 4.5 过程监督：全秩直接项 + 时间排序 + 末态

保留当前局部邻域 KL（空间 2×2、时间 4×4 ±2/3×3），权重 0.10；增加三项：

1. **全秩直接项**（补 KL 的正交补盲区）：

```
L_direct = mean_i ||z_i − r_i||² / (Var(r_i)+eps)
```

权重 0.05；只对同索引真实状态，不做帧差分。它不是 RGB，也不是轨迹。

2. **时间排序**（真实状态差决定 margin，静止/周期不罚）：

```
L_rank = mean_i,k relu( ||z_i−r_i||² − ||z_i−r_{i+k}||² + m·||r_i−r_{i+k}||² )
k = ±2, ±4；m=0.2
```

如果真实状态相同，margin=0，不强制“末帧必须不同于初帧”。权重 0.05。

3. **末态锚定**：

```
L_final = mean_cells ||z_T−r_T||² / (Var(r_T)+eps)
```

权重 0.10；直接约束“作用后应有的状态”。

4. **区域权重 = 真实局部方差**（不是帧差分）：变化大的区域权重高；静止区域不被强行推动。

总过程损失 = 0.10*KL + 0.05*L_direct + 0.05*L_rank + 0.10*L_final，逐项消融；不盲目堆 mean/energy。

### 4.6 时长/速度：绝对 PTS + 时长条件 + TRE（需授权）

- 时间坐标改为**源 PTS 秒数 / 参考时长**（如 5s），不再用 `linspace(0,1,t)`。
- 增加 `duration_seconds` token（3.375s for 24fps、5.0625s for 16fps；训练用源时长）。
- 可选 TRE：用同一批 1600 源视频重编码 3.375s/5.06s 片段（78.4% 源视频 ≥5s），复用现有 caption/Qwen reasoning；不新增 Qwen。需用户确认这是否算“新的 Qwen 预处理”。
- 如果 TRE 不允许：至少用绝对 PTS + duration token；明确把 2.67s vs 3.375s/5.06s 列为风险。

### 4.7 参数效率

- 删除 5 个完整 `TemporalPhysicalContext` 的 self-attn 副本？保留 2 个全视频 + 3 个局部窗口；全宽 reader/operand 不变。
- 目标 0.9–1.0B；如果仍过拟合，减站点/增强层数，不牺牲 routing/路径分离。
- 语义 value 流删除后，physics_write 的 264M 会减少；剩余主要是 reader/temporal/operand。

### 4.8 评测：quality-aware + 分层 + 过程

- 官方 40/60/600/HARD180 不变；新增：
  - **PC_valid** = PC≥4 且未崩坏（luma 方差/颜色熵/边缘能量/最大颜色桶；用现有 visual_failure 指标）。
  - **Joint_valid** = SA≥4 且 PC≥4 且未崩坏。
  - 按 category（Sports 422、Object Interactions 159、未标 19）和 top action 分层。
  - 40/60 过程检查表：初态、作用、结果、顺序、应有状态变化。
  - 3 seeds（42/43/44）在 40 例。
  - 画质：60 例逐视频抽帧，统计主体消失/过度形变/额外肢体/色块/偏色/条纹/网格/雪花/平色/细节。
- **不要用 PC=5 作为物理/画质证据**；VP004/VP019 是明确反例。

---

## 5. 苏格拉底复核（12 轮）

**R1：IT6.2 不是已经去掉整块差分了吗？为什么画质还坏？**
去掉的是“双执行相减”，但 operand 仍加在原生 FFN 输入上；它改变 FFN 的非线性响应。路径分离要放到 block 之后，且只加 token-local 残差。

**R2：语义补充为什么会导致 VP026 主体消失？**
因为它注入的是新的 value 流，不是 routing；10% text-null 臂又训练它补全场景。梯度 3.1 vs reader 2e-4 是直接证据。改为 routing-only，并删除 text-null 臂。

**R3：routing-only 语义会不会太弱，SA 提不上去？**
routing 只能重分配原生 caption 值，不能合成新主体；但 SA 的提升来自“让正确的 caption 词被更强地读到”，加上 C 的物理 read 进入 operand。先验证 VP026 保主体，再看 40/60 SA；如果 SA 不够，再考虑在**物理 operand**里加语义内容，而不是在原生文本 V 里加。

**R4：时间模块为什么要全视频 attention？**
因为同格点 axial 不能关联移动部位。全视频/多尺度内容 attention 让 token 在任意位置/时间找到同一身体部位；不需要轨迹/框/掩码。

**R5：过程 KL 已经有局部窗口，为什么还不够？**
它是秩受限的：9/45 个 key 中心化后秩≤8/44；正交方向的结构误差不可见。加全秩直接项、时间排序、末态锚定。

**R6：L_rank 会不会强迫静止/周期视频产生假运动？**
不会。margin 由真实状态差 `||r_i−r_{i+k}||²` 决定；真实状态相同则 margin=0。它不是“末帧必须不同于初帧”的假进度。

**R7：reasoning 为什么 14/16 不变？**
因为模型可以忽略它；semantic_value 学的是补场景，不是物理。改为 text-only 臂 + 推理 CFG + read 重建 + 梯度平衡，让 reasoning 的边际效应可测、可用。

**R8：PC=5 的崩坏视频怎么解释？**
官方 PC 不带 caption，只问“是否遵守物理规律”；空/抽象/崩坏画面可能没有可见违反，得 5。SA=2、Joint 不通过。必须用 quality-aware PC/Joint 和过程检查，不能拿 PC=5 当物理证据。

**R9：运动速率过快怎么解决？**
当前时间用 0–1 相对索引，不知道 2.67s/3.375s/5.06s。改绝对 PTS + duration token；可选 TRE。不要用调慢播放冒充物理提升。

**R10：额外的手/腿/头怎么解决？**
主因是物理 operand/语义 value 改布局，破坏原生人体先验。改为浅层 routing-only、block 后 token-local 残差、内容时间关联；原生 attention/V/FFN 不动。再加画质审计统计额外肢体。

**R11：1.17B/1 epoch 还是过拟合吗？**
是。删除语义 value 流、减少 temporal 副本、TRE/重加权；400 vs 800 对照。先减参数，再加数据。

**R12：怎么保证不是只在 16 例上好看？**
600/HARD180 主门禁 + 分层 category/action + 3 seeds + 过程检查 + quality-aware；16 例只做归因。

---

## 6. 评测与门禁

### Gate 1（400 步 + 40/16，快速淘汰）

- normal vs off：PC ≥ +0.15；SA 不低于 off。
- reasoning_swapped：normal 的 SA/PC 至少一项 ≥ +0.10，且 ≥60% 配对不降；否则 reasoning 仍未生效。
- semantic_off：VP026 人物必须保留；normal SA ≥ semantic_off SA。
- temporal_off：VP033 的形体/动作应改善，而不是关闭更好。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块、额外肢体计数下降。
- operand RMS/features RMS、semantic bias RMS、各 role 梯度必须记录；如果 read/operand 梯度仍远小于 semantic/ffn，先修梯度平衡。

### Gate 2（600/HARD180，主门禁）

| 指标 | ProPhy-Wan | IT6.3 目标 |
|---|---:|---:|
| ALL600 SA | 32.0% | >32.0% |
| ALL600 PC | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时报告 PC_valid/Joint_valid、按 category/action、5 分制均值、配对 CI。

### Gate 3（归因/画质）

- semantic_routing_off、text_only_arm、reasoning CFG 0/0.5/1.0、temporal_full_off、temporal_local_off、residual_off、direct_off、rank_off、final_off、400/800。
- 3 seeds；60 例过程检查表；VBench aesthetic/sharpness；人工审计。

---

## 7. 为什么 IT6.3 有可能超过 ProPhy

ProPhy 的强项是 SEB（文本驱动视频级物理原则）+ REB（token 级空间局部细化）+ progressive anisotropic injection + VLM 蒸馏。IT6.2 有逐词 C/局部 query/FFN operand/局部过程，但没有：
- 保住构图的语义路径（value 注入替代）；
- 跨位置时间关联（同格点）；
- 全秩结构/过程监督；
- 稳定的推理边际。

IT6.3 用 **routing-only 语义**保住构图并提升 SA，用 **内容时间关联**解决移动部位，用 **全秩过程+末态**提升 PC/Joint，用 **text-only 边际+reasoning CFG+read 重建**让 reasoning 真正进入执行。这四条正好对应 ProPhy 的 SEB/REB/过程和语义分工，但不用 VLM 蒸馏，而是用真实视频 latent 状态监督。

---

## 8. 当前状态与建议

- IT6/IT6.2 均已完成并保留；IT6.2 的 40/60 没有超过 IT2/IT3；没有 600/HARD180。
- 按现有记录，用户指示“暂不更新、实现或提交新版本”。本文只是分析/设计建议，不提交训练或评测。
- 如果用户授权下一版，建议按 IT6.3 的顺序做：
  1. 先做语义 routing-only + 删除 text-null 臂 + VP026 小样本验证；
  2. 再做内容时间关联 + VP033 小样本验证；
  3. 再做全秩过程/末态 + 40/60；
  4. 最后 600/HARD180 + 分层/3 seeds/quality-aware。
- 不要同时改所有变量；每步用 16/40 做归因，用 600 做最终门禁。

---

## 9. 未解决/需授权

1. TRE 是否允许（视频重编码，非新 Qwen 预处理）。
2. 推理 CFG 第三路是否允许（IT5.3 曾选择“无第三路”）；如果不允许，text-only 臂只用于训练边际，推理仍用 joint。
3. 全视频 attention 2 层的显存/速度；需全尺寸 check。
4. 过程全秩项与 FM 的冗余；需消融。
5. 语义 routing-only 的 SA 上限；如果不够，考虑把语义内容放进物理 operand，而不是原生文本 V。
6. 400 vs 800 步；IT6.3 参数降低后再评估。
7. 600 matched native 协议统一（solver/negative）。
8. ProPhy 全文细节未读；目前依据摘要/表 1。

---

## 10. 一句话

IT6.2 修掉了颜色崩坏和整块差分，但语义补充被训练成“第二套文本值”（VP026）、时间模块仍是同格点（VP033）、过程损失秩受限、reasoning 边际几乎为零；PC=5 的崩坏样本是评估器失真，不是物理收益。IT6.3 的结构性解法是：**语义 routing-only、内容驱动全视频时间关联、block 后 token-local 残差、全秩过程+时间排序+末态、text-only 边际+reasoning CFG+read 重建、绝对 PTS/时长条件、quality-aware 600 分层评测。**
