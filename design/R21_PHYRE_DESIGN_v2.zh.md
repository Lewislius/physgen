# R21-PHYRE v2：物理推理与交互细化引擎（全面设计）

日期：2026-11-21
定位：基于 R20IT2/IT3 的诊断与代码/数据/评测管线，重构物理分支的完整系统设计。不是训练提交授权。

---

## 0. v2 相对 v1 的修正：上一版漏了什么

v1 抓住了“物理模块改写原生生成”这个核心矛盾，但不够全面。v2 明确补上六类缺口：

1. **数据时长错配**：训练片段中位 2.67s（1.33–4.44s），评测 81 帧 @16fps = 5.06s。物理过程在训练中学的是短时动力学，评测要求 5s 完成度。必须做同时长重编码或时长条件化。
2. **数据分布错配**：benchmark 600 中 422 例（70.3%）是 Sports and Physical Activities，159 例 Object Interactions；训练集 human 覆盖 22.4%，benchmark 32.0%。长 caption 中位 145 词，benchmark 16 词。架构再好也不能凭空补数据覆盖。
3. **只有全局相位，没有 token 级局部交互**。ProPhy 的关键是 Semantic Experts + **Refinement Experts（token-level, spatially localized）**；v1 的 DPA 是全局记忆 cross-attention，对 contact/collision 不够。v2 增加局部时空细化专家（LIRE）。
4. **没有文本侧注入**。v1 只改视频特征；SA 的提升需要让原生 text cross-attention 读到 Qwen 的语义/过程细节。v2 增加文本侧推理记忆（TSRM），与原生 caption K/V 并存。
5. **没有真正的因果状态监督**。v1 只有局部 state matching；v2 增加逐 token 物理状态 `z_i` + 训练期 transition head（预测下一帧真实 latent state），让 `z_i` 必须“可预测下一步”，再用 phase shuffle/swap 验证因果性。
6. **非破坏机制仍是硬约束**。v1 的零均值/正交/RMS 有“防御性设计”嫌疑，也阻止合法的全局光照/消失。v2 改为**路径分离 + 尺度等变残差 + 数据驱动的统计/能量/状态损失**；硬投影只作为消融，不作为主设计。

---

## 1. 目标分解：物理一致性到底包含什么

把“物理一致性”拆成五个可分别设计、分别验收的子问题：

| 子问题 | 具体失败 | 需要的机制 |
|---|---|---|
| 1. 主体/身份保持 | 主体消失、肢体错位、材质漂移 | 原生路径保真 + 局部能量/统计匹配 |
| 2. 接触/碰撞因果 | 该接触没接触、碰撞后无反应、穿模 | token 级局部时空细化 + 状态转移监督 |
| 3. 过程顺序/完成度 | 初态→作用→结果缺失、动作不落地、不裂纹 | 有序相位 + 局部窗口状态 + 末帧结果 + 时长条件 |
| 4. 材质/形变响应 | 刚性物体像布、过度形变、无碎屑/蒸汽 | 局部细化 + Qwen 材质描述 + 细节损失 |
| 5. 语义/关系一致 | 主体/关系/场景错、SA 回退 | 文本侧推理记忆 + 场景 token + prompt 重建 |

评测也必须分开：官方 PC（通用物理合理性）、SA（语义匹配）、Joint、以及**过程完成度人工/规则核验**。只用官方 PC 会把“画面变慢变清楚”误判为物理提升。

---

## 2. 证据与数据审计

### 2.1 已有评测结论（摘要）

- IT2 600：SA 通过 27.50%、PC 65.00%、Joint 23.33%；HARD180 11.67/50.00/6.67。
- IT3 600：SA 26.17%、PC 61.83%/64.00%、Joint 22.17%/22.67%；40 例 PC 3.800 但 600 回退。
- ProPhy-Wan 论文表 1：600 SA 32.0/PC 65.0/Joint 26.5；HARD180 12.2/48.9/7.2。
- IT5.3 16 例：normal 3.250/3.938/6；reasoning_swap 3.375/4.000/6；context_off 3.313/3.938/7。**正确推理没有额外收益。**
- IT3 351–400 步：write RMS 5.28%，execute 槽内去均值能量 1.96%，c_pair_cosine 0.888。**C 塌缩。**
- 画面：IT5 VP005 黑帧；IT5.3 VP004 尺子消失、VP003 肢体错位、VP002 不弓形、VP003 不落地。

### 2.2 数据审计（本次新增）

**时长**（1600 条训练序列）：

- clip 时长：min 1.33s，median 2.67s，max 4.44s；81 帧，源 FPS 20–60。
- 评测：81 帧 @16fps = 5.06s。
- 源视频可用时长：≥5s 的有 1255/1600（78.4%）；≥4s 1397/1600（87.3%）；≥2.7s 1566/1600（97.9%）。源时长中位 8.0s。
- **含义**：训练动力学比评测快约 1.9 倍；物理分支学到的相位速度/过程完成度与评测不一致。必须做同时长重编码（TRE）或时长条件化（DTS）。

**caption/类别**：

- 训练 caption 中位 145 词（550–1319 字符）；benchmark prompt 中位 16 词（9–42 词）。
- benchmark：Sports and Physical Activities 422/600（70.3%），Object Interactions 159/600（26.5%），19 例未标。
- 训练关键词覆盖：collision 62.7%、contact 64.0%、fluid 47.5%、deform 41.1%、fall 38.8%、rotation 23.9%、flow_gas 34.2%、human 22.4%、material 59.9%、vehicle 17.5%。
- **含义**：物理现象覆盖不差，但 human/sports 相对不足；长 caption 描述的是“稳定 + 细节”，benchmark 是“短动作”。SA 的人体形态失败与 human 覆盖不足一致。
- manifest 的 `category/interactions/objects/motion_peak` 字段在选中的 1600 条里 806 条为 None、其余为 unlabeled/0，**不可用作分层标签**；只能用 caption 关键词做采样重加权，不能做模型条件。

**reasoning**：

- 1600 条 reasoning：中位 58 词（37–82），3–4 条 relations；无缺失。
- `analysis_complete` 为 True 的比例需在实现前审计；已有 `R20FT-full-legacy-reasoning-causal-repairs-v1` 修复版。
- **含义**：K=16 相位足够覆盖 58 词；但 reasoning 仍可能过度推断（如把划手抬臂归因于水阻力）。需要 prompt grounding 与重建损失，不能盲信 reasoning。

### 2.3 逐例 tradeoff 仍然成立

IT2 vs 原生 600：PC 净增 36 例，SA 净增 3 例，Joint 净增 1 例；ΔSA/ΔPC 相关 −0.096。contact 类 PC −0.05。**不解决 SA 与 contact，不可能全面超过 ProPhy。**

---

## 3. 根因再审视（在 v1 六轮之上补三轮）

### 第 7 轮：为什么“过程不完成”不是单纯物理模块问题？

训练片段中位 2.67s，评测 5.06s。模型在训练中看到的动作在 2.67s 内完成；评测要求在 5s 内从初态走到结果。原生 Wan 有 5s 先验，但物理分支的相位/状态监督是在 2.67s 上学的，容易把“动作做完”学成“动作做到一半”。**必须让训练时序与评测时序一致，或显式条件化时长。**

### 第 8 轮：为什么“画面细节不足”不能只靠物理模块补？

训练 caption 145 词，benchmark 16 词；训练画面多是真实场景的静态细节，benchmark 是快速运动。物理残差如果只在 3072 维特征上做全局读，无法生成局部高频结构（裂纹、碎屑、水花）。**需要 token 级局部细化专家（LIRE）和末层细节残差；同时不能改原生 attention，否则运动形变。**

### 第 9 轮：为什么 ProPhy 能同时提升 SA 和 PC？

ProPhy 的结构是 Semantic Experts（SEB，视频级物理原则）+ Refinement Experts（REB，token 级空间局部动力学）+ progressive anisotropic injection + VLM distillation。**它把“语义原则”和“局部动力学”分开，并用 VLM 蒸馏给 refinement 提供空间监督。** R20IT2/IT3 只有全局 C + 整块差分，既没有语义/局部两层分工，也没有空间监督；所以 PC 和 SA 互相挤占。R21 必须补上这两层分工，并用真实视频的 latent 动力学替代 VLM 蒸馏。

---

## 4. 与 ProPhy 的机制对照与超越路径

| 维度 | ProPhy | R20IT2/3 | R21-PHYRE |
|---|---|---|---|
| 语义专家 | SEB，从 text 推断视频级物理原则 | 256-slot C，均值主导 | RPE：16 有序相位 + scene + principle |
| 局部细化 | REB，token-level 空间局部 | 无，只有全局残差 | LIRE：3×3×3 局部时空 + 相位条件 |
| 注入 | progressive anisotropic，多层 | 0/7/14/21/28 整块差分 | SPE 浅层 + TSRM 文本侧 + LIRE 中深层，progressive |
| 监督 | VLM 蒸馏 + 生成损失 | FM/tail + 全局 state | 真实 latent 转移 + 局部 state + 末帧结果 + 统计/能量 |
| 非破坏 | 未强调 | 物理块改写原生 | 原生 block 逐位保留；加法残差 |
| 过程完成 | 未强调 | 全局 matching，易匹配远时刻 | 相位-时间 + ±2 帧 + 末帧 + 时长 token |
| SA 风险 | 蒸馏可能改善语义 | SA 回退 | 文本侧记忆 + prompt 重建 + 统计匹配 |

**超越路径**：ProPhy 用 VLM 蒸馏获得局部物理监督；R21 不用蒸馏，而是用**真实视频的 latent 状态转移**作为自监督，加上**有序相位**提供过程结构，再用**非破坏执行**保住 SA。三条一起，才有机会在 Joint 上超过 ProPhy，而不是只追 PC。

---

## 5. 架构总览：R21-PHYRE

```
Qwen reasoning words ─┐
request words ────────┼→ RPE → M = [phase 1..16, scene, principle, duration]
native T5 caption ────┘                    │
                                           ├→ TSRM（文本侧，多个深度）
视频 latent → Wan patch → [Wan block] → +SPE/LIRE 残差 → ...
                                           │
                                           └→ CSF（逐 token 物理状态 z_i；训练期 transition head）

原生 block 内部：self-attn / text cross-attn / FFN / V / O 全部按原样执行。
物理模块只做两件事：在文本 cross-attn 后追加 TSRM 残差；在 block 输出后追加 LIRE 残差。
```

### 5.1 模块清单

| 模块 | 位置 | 作用 | 参数量（约） |
|---|---|---|---:|
| RPE 相位编码器 | 一次/样本 | 完整 reasoning → 有序相位 + scene + principle + duration | 140M |
| SPE 语义物理专家 | 层 0–4 | 视频级物理原则 FiLM 调制 | 20M |
| TSRM 文本侧推理记忆 | 层 2/6/10/14/18/22/26 | 让原生 text cross-attn 读 Qwen 语义/过程 | 190–260M |
| LIRE 局部交互细化 | 层 6/12/18/24/28 | 3×3×3 局部时空 + 相位条件残差 | 230–280M |
| CSF 因果状态场 | 与 LIRE 共用 | 逐 token 状态 `z_i`；训练期 transition head | 20M |
| DTS 时长/时间尺度 | RPE 内 | 时长 token + 相位时间缩放 | 5M |
| 视频 LoRA | 全 30 层 | 原生视频路径适配 | ~100M |
| 合计 | | | ~700M（< IT5.3 1.67B） |

---

## 6. 模块细节

### 6.1 RPE：推理相位编码器

输入：完整 Qwen reasoning words `W_r∈R^{N×4096}`（N 中位 58）、request words `W_c∈R^{M×4096}`。

```
R = W_r P_r,  C = W_c P_c,  P_r,P_c ∈ R^{4096×3072}
```

K=16 相位 query `Q_k`，相位中心 `c_k=(k+0.5)/K`，reasoning word 归一化位置 `pos_j`：

```
a_{k,j} = softmax_j( (Q_k W_a)·(R_j W_b)^T/√d − λ(c_k−pos_j)^2 )
m_k = Σ_j a_{k,j} R_j W_v + e_k
```

- `λ>0` 可学习；`e_k` 相位嵌入。
- 场景 token `m_s` 用 cross-attention 读 `C`。
- 原则 token `m_p` 用 self-attention 对 `[m_1..m_K, m_s]` 汇聚。
- 时长 token `m_d`：从 reasoning 的时间副词/动词学习，输出一个标量时间尺度 `τ`（初始 1.0）；`p(t,τ)` 使用 `t/τ` 的归一化时间。
- 对 `[m_1..m_K, m_s, m_p, m_d]` 做 1–2 层全宽 self-attention，输出 `M`。
- **prompt grounding**：一个小型训练期重建头从 `M` 预测 request words 的均值/协方差（或 T5 句向量）；权重 0.02，保证 `M` 不丢掉主体/关系/场景。不是蒸馏，是自监督重建。
- **reasoning consistency bias**：`a_{k,j}` 加一个从 reasoning word 与 request word 相似度得到的软偏置（可学习温度），不硬筛句子；防止过度推断的词主导相位。
- 没有 256 slot、没有 route/execute、没有均值对齐。

### 6.2 SPE：语义物理专家（浅层）

在层 0–4，用 `m_p` 生成零初始化 FiLM：

```
γ_l, β_l = W_γ^l m_p, W_β^l m_p
h_i ← h_i · (1+γ_l) + β_l
```

- `W_γ,W_β` 零初始化 → 初始严格等价原生。
- 这是调制，不是 gate；模型可以学到任意强度。
- 作用：在浅层把“这是什么物理原则/场景”注入，改善布局/主体/关系（SA）。

### 6.3 TSRM：文本侧推理记忆

在层 `{2,6,10,14,18,22,26}`，原生 text cross-attn 照常执行；另外让视频 token 读 `M`：

```
q_i = W_q^t LN(h_i)
k_j = W_k^t m_j,  v_j = W_v^t m_j,  m_j ∈ M
r_i = softmax(q_i k^T/√d) v
h_i ← h_i + W_o^t r_i
```

- `W_o^t` 零初始化；全宽 3072，无低维瓶颈。
- 原生 caption K/V 仍冻结、仍被使用；TSRM 是**追加记忆**，不替换文本分配。
- 作用：把 Qwen 推理中的主体、关系、材质、过程细节送入原生文本路径，直接改善 SA/PC。
- 每个站点独立 q/k/v/o；`M` 共享。

### 6.4 LIRE：局部交互细化专家

在层 `{6,12,18,24,28}`：

```
h → (T,H,W,C)
c_i = Conv3x3x3_depthwise(h)_i          # 局部时空上下文，无 object slot
r_i = CrossAttn( W_q(LN(h_i)+p(t_i,τ)), M )
u_i = W_u [r_i ; c_i]                   # 6144→3072 全宽
δ_i = W_o ( SiLU(u_i) ⊙ h_i )           # W_o 零初始化
h_i ← h_i + δ_i
```

- `Conv3x3x3_depthwise` 是逐通道 3D 卷积，窗口 3 帧 ×3×3 空间；覆盖局部接触/碰撞，不做轨迹、不做框/掩码。
- `W_u` 全宽 6144→3072；`W_o` 全宽 3072→3072；无低维瓶颈。
- 作用：token 级、空间局部的物理细化，对应 ProPhy 的 REB，但用真实视频状态监督而非 VLM 蒸馏。
- 可在深层（24/28）用 5×5×3 窗口，强化裂纹/碎屑/水花细节。

### 6.5 CSF：因果状态场

对每个 token：

```
z_i = LN( W_z [r_i ; c_i ; p(t_i,τ)] )     # 3072 全宽
```

训练期增加一个**转移头**（推理时移除）：

```
Δŝ_i = T(z_i, s_i)                        # 预测下一帧 clean latent 变化
L_trans = ||Δŝ_i − (s_{i,t+1}^{real} − s_{i,t}^{real})||² / scale
```

- 这不是推理时的显式状态演化；它只在训练中迫使 `z_i` 可预测下一步，使因果信息“产生—学习—注入”有明确路径。
- 用 phase shuffle/swap 检验：打乱相位后 `L_trans` 应显著上升；否则相位没有因果作用。
- 多步（t+1,t+2,t+4）转移只作为可选消融；主设计用一步，避免长程不稳定。

### 6.6 非破坏执行：路径分离 + 数据驱动约束

- 原生 block 输出 `h` 逐位保留；`δ_i` 只在 block 后追加。
- **尺度等变**：`δ_i ← α_l · RMS(h_i) · δ_i/(RMS(δ_i)+ε)`；`α_l` 可学习，初始 0.1；`W_o` 零初始化 → 初始 δ=0。不是幅值上限，模型可学到任意 α。
- **数据驱动统计损失**（替代 v1 的硬零均值/正交）：
  ```
  L_stats = Σ_t,c ( mean(s_{c,t}) − mean(r_{c,t}) )²/σ²
          + ( std(s_{c,t}) − std(r_{c,t}) )²/σ²
  L_energy = Σ_{c,t} ( ||s_{c,t}||² − ||r_{c,t}||² )² / (||r_{c,t}||²+ε)²
  ```
  权重 0.05–0.1。它们允许真实视频中的全局光照变化（火、爆炸），但惩罚无依据的偏色/黑帧/主体能量消失。
- **可选的软正交正则**：`L_orth = (δ_i·h_i)²/(||δ_i||²||h_i||²)`，权重 0.01，仅作为消融；模型可以违反它。不是硬投影。
- 没有 gate、clamp、sigmoid 混合、fallback 分支。

### 6.7 DTS：时长/时间尺度条件

- `m_d` 预测 `τ`；`p(t,τ)` 用 `t/τ`。
- 训练：`τ` 来自 clip 时长；评测：`τ` 对应 5s。
- 可选数据方案 TRE：用同一批 1600 源视频重编码 5s 片段（78.4% 源视频 ≥5s），复用现有 caption/Qwen reasoning；不新增 Qwen 预处理。若用户不批准 TRE，用 DTS + 现有 2.67s 数据，并明确这是风险。

### 6.8 过程完成推理

- **末帧结果损失** `L_final`：末帧局部状态匹配真实末帧；权重 0.10。
- **末帧排序损失** `L_rank`：预测末帧状态应更接近真实末帧而非真实初帧：
  ```
  L_rank = max(0, d(s_T, r_T) − d(s_T, r_0) + m)
  ```
  权重 0.05；不涉及 RGB/帧差分。
- **相位进度软先验**（推理可选）：相位注意力加一个随帧索引单调的偏置，强度可学习/验证；对可逆/静止过程可关闭。作为消融，不作为硬约束。
- **时长 token**：让模型知道要“用 5s 完成”，而不是 2.67s。

---

## 7. 训练

### 7.1 损失

```
L = 0.8·L_FM + 0.2·L_tail
  + 0.30·L_state          # 4×4/8×8 cell，±2 帧局部窗口 KL
  + 0.10·L_final          # 末帧状态
  + 0.05·L_rank           # 末帧 vs 初帧排序
  + 0.10·L_trans          # CSF 一步转移
  + 0.08·L_stats          # 全局/局部统计
  + 0.08·L_energy         # 局部能量
  + 0.02·L_prompt         # prompt 重建
  + 0.01·L_orth（可选）
```

- 删除 route 槽均值对齐。
- 不新增对比损失、错误 reasoning margin、verifier、蒸馏、RL。
- 所有损失都用真实视频 latent，不用 RGB/帧差分/轨迹/框/掩码。

### 7.2 阶段

| 阶段 | 更新 | 模块 | 目的 |
|---|---:|---|---|
| 0（可选） | 1–100 | RPE 重建 warmup | 让相位先学会读 reasoning |
| A | 101–300 | RPE + SPE + TSRM + LIRE + CSF | 物理通道先学，原生冻结 |
| B | 301–800 | + 视频 LoRA rank64 | 联合适配 |

- 400 步协议：A=1–160，B=161–400；同时报告 400 vs 800。
- 数据：1600 固定顺序；human/sports caption 采样权重 ×1.5–2.0；5% 条件 dropout。
- 若批准 TRE：5s 重编码片段替换原 clip；否则用 DTS。
- 优化：AdamW，LR RPE 5e-5 / 适配器 3e-5 / LoRA 2e-5；warmup 20；cosine 到 20%；分组裁剪 1.0；bf16 + fp32 master；gradient checkpointing。

### 7.3 参数与显存

- 约 700M 新增可训练（含 LoRA），比 IT5.3 1.67B 少约 58%。
- 预计全尺寸峰值 32–38 GiB；单张 RTX6000 96GB 可训练。
- TSRM/LIRE 的 8190 token 全视频 attention 需要 checkpointing；LIRE 用 depthwise conv + 局部窗口，避免额外 O(N²)。

---

## 8. 数据方案

### 8.1 TRE：同时长重编码（建议批准）

- 用现有 1600 源视频，重编码 81 帧 @16fps（5.06s）片段；复用现有 caption 和 Qwen reasoning。
- 78.4% 源视频 ≥5s；其余用最长可用片段 + DTS。
- 不新增 Qwen 调用；只新增 VAE 编码。需用户确认“暂不做新的 Qwen 预处理”是否允许视频重编码。
- 目的：让训练动力学与评测时序一致，直接改善过程完成度/运动细节。

### 8.2 采样重加权

- 用 caption 关键词（human、sport、ball、athlete、player 等）给 1600 条加权；human/sports ×1.5–2.0。
- 不新增数据、不改 caption、不改 reasoning；只改采样概率。
- 目的：补 benchmark 70% Sports/Human 的覆盖缺口。

### 8.3 reasoning grounding

- 使用 `R20FT-full-legacy-reasoning-causal-repairs-v1` 修复版缓存；实现前审计 `analysis_complete`、空 relations、过度推断比例。
- `L_prompt` 重建 + 软一致性偏置，防止 reasoning 中的过度推断主导相位。
- 不挑选句子、不替换原句；保留完整推理。

---

## 9. 评测与验收

### 9.1 主门禁

| 指标 | ProPhy-Wan | R21 目标 |
|---|---:|---:|
| ALL600 SA 通过 | 32.0% | >32.0% |
| ALL600 PC 通过 | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时报告 5 分制均值、配对 CI、SA/PC 混淆矩阵。

### 9.2 分层评测（v2 新增）

- **按 category**：Sports and Physical Activities 422 例、Object Interactions 159 例、未标 19 例；分别报告 SA/PC/Joint。
- **按 action**：top 20 action（mechanical bull、yoyo、bulldozing、folding、ice skating、shoveling、cricket、volleyball、bouncy castle、hula hoop、knife throw、pouring beer、necktie、candles、parasailing、spiking、trimming、uncovering、backflip、bending/deform、collision/deflect、badminton、archery、digging、lifting、billiards、golf 等）逐项报告。
- **按难度**：HARD180 单独。
- **按运动幅度**：用 caption 关键词分 low/mid/high motion；重点看 high motion 的 SA/形变。

### 9.3 过程完成度（v2 新增）

- 40/60 例逐条建立 **过程检查表**：初态是否可见、作用是否发生、结果是否出现、顺序是否正确、作用后是否有应有状态变化。
- 官方 PC 只回答“是否遵守物理规律”，不等于“提示的过程是否完成”；两者分开报告。
- 600 例用官方 PC；40/60 用检查表 + 人工。必要时用 `PROMPT_RULE` 做辅助（不作为训练信号）。

### 9.4 实际画质

- 60 例逐视频抽帧：主体消失、过度形变、色块、偏色、条纹/网格/雪花、平色空画面、细节丢失。
- 通过：0 灾难；≤3/60 中度；主体消失/色块 0；细节不差于原生。
- 辅助：VBench aesthetic/sharpness、动态程度；不替代人工。

### 9.5 重复性

- 40 例 3 个种子（42/43/44）；报告均值/方差；避免单 seed 结论。
- 16 例配对控制只做归因，不做主结论。

### 9.6 控制矩阵

| 控制 | 目的 | 通过标准 |
|---|---|---|
| no_phys | 全物理关 | normal PC 高 ≥0.20；SA 不低 |
| reasoning_swap | 换 reasoning | normal PC 高 ≥0.15；≥60% 配对不降 |
| phase_shuffle | 打乱相位顺序 | normal PC 高 ≥0.10；L_trans 显著更低 |
| phase_mean | 相位均值 | normal PC 高 ≥0.10 |
| scene_off | 关 scene token | SA 应下降；否则 scene 无效 |
| text_memory_off | 关 TSRM | SA/PC 应下降 |
| local_off | 关 LIRE | contact/collision 应下降 |
| transition_off | 关 CSF 转移 | 过程完成度应下降 |
| stats_off | 关统计/能量 | 色块/主体消失应回归 |
| duration_off | 关 DTS | 5s 过程完成度应下降 |
| dense vs sparse | 注入站点数 | 边际收益 |
| 400 vs 800 | 训练预算 | 判断 1 epoch 是否瓶颈 |

---

## 10. 失败模式与回退决策树

1. **SA 仍回退**：
   - 看 stats_off/energy_off：若关掉后回退更严重，说明统计/能量是必要的，保留并调权重。
   - 看 TSRM off：若 TSRM 导致回退，减小 TSRM 权重/站点，保留 LIRE。
   - 看 LIRE off：若 LIRE 导致形变，缩小窗口/减站点，不改原生。
   - 若 no_phys 也回退：训练/数据问题，不是物理模块。
2. **PC 不涨**：
   - normal vs no_phys 无差 → 残差太小/梯度断；检查 α、W_o 梯度、站点。
   - normal vs reasoning_swap 无差 → 相位没用上推理；检查 RPE 对齐、prompt 重建、scene token。
   - phase_shuffle 无差 → 顺序没用；检查 DTS、局部 state、L_trans。
   - 都有差但 PC 低 → 数据/backbone 上限；先 TRE + human 重加权，再考虑 WISA20k。
3. **过程不完成**：
   - 看 L_final/L_rank/DTS：逐项关闭；若 DTS 有效，TRE 是下一步。
   - 若 5s 仍然半程，增加末帧权重/时长 token 强度，或用 TRE。
4. **细节不足**：
   - 深层 LIRE + tail 权重；若仍不足，评估 5s TRE / 更高分辨率 / latent refiner（需单独授权）。
5. **contact/collision 不涨**：
   - 检查 LIRE 窗口（3×3×3→5×5×3）、CSF 转移、local state cell 大小。
   - 若仍不涨，考虑 **latent-space velocity expert**（全宽输出端专家）作为 fallback，不改原生 backbone。
6. **相位塌缩**：
   - 看 pairwise cosine/使用熵；增加 K 或 λ，不加对比损失。
7. **计算超限**：
   - 先减 TSRM 站点（7→5）、LIRE 站点（5→4）、RPE 层数（2→1）；不牺牲非破坏路径。

---

## 11. 计算与实施计划

| 步骤 | 内容 | 预计 |
|---|---|---|
| 1 | 代码：RPE/SPE/TSRM/LIRE/CSF/DTS + 损失 + 控制开关 | 5–7 天 |
| 2 | CPU/小 Wan 检查：初始等价、梯度、相位熵、零初始化、checkpoint | 2 天 |
| 3 | 全尺寸 4 步 disposable check：显存/速度/梯度 | 0.5 天 |
| 4 | Gate 1：400 步 + 40/16 + 60 例画质 | 3–5 天 |
| 5 | Gate 2：800 步 + 600/HARD180 + 分层 | 7–10 天（600 视频 ×~145s，分片） |
| 6 | Gate 3：控制矩阵 + 3 seeds + 人工过程审计 | 3–5 天 |
| 7 | 若失败：按决策树迭代 | 预留 |

- 600 视频生成约 600×145s ≈ 24 GPU-hours；可在集群分片。
- 训练 800 步预计 2–3 天（取决于实际吞吐）；先做 4 步 check 估时。

---

## 12. 苏格拉底复核（12 轮）

**R1：这不还是“加模块”？**
不是。R21 改变了三件事：物理信息的来源（完整 reasoning → 有序相位）、注入的位置（语义/文本/局部三层，progressive）、执行的方式（原生路径保真 + 加法残差 + 数据驱动约束）。它不是给旧 C 加 FFN。

**R2：为什么这次 PC 会真的涨，而不是通用扰动？**
因为 normal 必须优于 reasoning_swap 和 phase_shuffle，且 `L_trans` 在 shuffle 下显著变差；这是可证伪的门禁。如果相位没有因果作用，Gate 1 直接失败，不会进入 600。

**R3：为什么 SA 不再回退？**
原生 attention/QKV/FFN/V 全部不动；物理只在文本侧追加记忆、在 block 后追加残差；统计/能量损失直接惩罚主体能量消失和偏色。即使残差很大，它也不能替换原生读。VP004 的尺子不会再被“读混合”移走。

**R4：零均值/正交没了，会不会又出现色块/黑帧？**
主设计用数据驱动统计/能量损失，而不是硬约束。训练时若残差把画面推黑，`L_stats/L_energy` 会上升；同时尺度等变残差 + 零初始化 + α warmup 保证早期稳定。若仍出现，`stats_off` 消融会直接定位；必要时再加软正交正则，而不是 gate。

**R5：局部细化会不会又改坏运动？**
LIRE 只在 block 输出后加残差，不改当前 block 的 attention/QKV；局部 3×3×3 上下文只影响残差内容，不影响原生运动轨迹。运动形变的主要风险来自改 attention 读，R21 不做。

**R6：相位/CSF 是不是显式状态演化？**
CSF 的 transition head 只在训练期存在，推理时移除；推理没有递推状态机。它是“让 z_i 可预测下一步”的辅助监督，不是显式演化。长程一致性由 phase-time + 局部 state + 末帧损失约束；phase_shuffle/swap 验证因果性。

**R7：为什么 ProPhy 的 VLM 蒸馏我们没有，还能超过它？**
ProPhy 用蒸馏获得 token 级空间物理监督；R21 用**真实视频 latent 的一步转移**作为自监督（不需要教师），并用**有序相位**提供过程结构。蒸馏有教师偏差和成本；真实 latent 转移直接对齐数据。若 Gate 2 证明不够，再讨论是否允许蒸馏（当前约束禁止）。

**R8：1600 条数据够吗？**
覆盖度审计显示 collision/contact/fluid/deform 都不低（41–64%），主要缺口是 human/sports（22.4% vs 32%）和时长（2.67s vs 5.06s）。采样重加权 + TRE 可以在不新增数据的情况下补这两个缺口。若 600 的分层仍显示某类无提升，再讨论 WISA20k。

**R9：为什么 600 的 SA 能从 27.5 到 32+？**
三条 SA 杠杆：TSRM 把 Qwen 的主体/关系/场景送入原生文本路径；scene token + prompt 重建防止语义漂移；非破坏执行阻止 SA 回退。ProPhy 的 SA 32 也是在 27 的基线上加 5 点；R21 需要同样的语义注入，而不是只保画质。

**R10：过程完成度怎么保证？**
末帧状态 + 末帧排序 + ±2 帧局部窗口 + 时长 token + 可选相位进度先验；40/60 用过程检查表人工核验。不是只靠官方 PC。

**R11：会不会又只在 40 例上好看？**
主门禁是 600/HARD180；40/60/16 只做配对归因；3 seeds；分层 category/action。任何只在 40 例成立的提升不算。

**R12：如果 400 步不够怎么办？**
400 步是历史协议，不是物理上限。800 步 = 2 epoch；700M 参数 + TRE + 重加权。先做 400 vs 800 对照；若 800 明显更好，目标版本用 800 并注明协议差异。若 800 仍不够，减模块/加数据，而不是盲目加步数。

---

## 13. 未解决/需授权的问题

1. **TRE 是否允许**：用同一批 1600 源视频重编码 5s 片段，复用现有 caption/Qwen reasoning；不新增 Qwen 调用。需确认“暂不做新的 Qwen 训练数据预处理”是否包含视频重编码。
2. **400 vs 800 步**：需实测；400 步 1 epoch 可能不足以训练 ~700M 新参数。
3. **human/sports 重加权强度**：1.5× 还是 2.0×，需 600 分层结果决定。
4. **CSF transition head 的稳定性**：一步转移优先；多步只做消融。
5. **LIRE 窗口/站点**：3×3×3 还是 5×5×3；5 站点还是 4 站点；需 Gate 1/2。
6. **TSRM 站点数**：7 vs 5；SA 收益与显存/过拟合的权衡。
7. **ProPhy 细节**：目前只依据论文摘要/表 1（SEB/REB/MoPE/progressive/VLM distillation）；未读全文，具体注入权重/数据未确认。
8. **VLM PC 的泛化**：官方 PC 是通用“是否遵守物理规律”，不等于过程正确；必须人工过程审计。
9. **分辨率/细节上限**：832×480 + 高压缩 VAE 对细裂纹有上限；若 TRE + LIRE 仍不足，再评估更高分辨率/refiner（需授权）。

---

## 14. 结论

R21-PHYRE 的核心不是“再加一个物理模块”，而是把物理一致性拆成五层并分别给机制：

- **语义层**：RPE 有序相位 + scene/principle token；
- **文本层**：TSRM 让原生 text cross-attn 读 Qwen 推理；
- **局部层**：LIRE 3×3×3 局部时空细化；
- **状态层**：CSF 逐 token 状态 + 训练期一步转移；
- **执行层**：原生路径保真 + 尺度等变加法残差 + 数据驱动统计/能量损失；
- **过程层**：末帧状态/排序 + ±2 帧局部窗口 + 时长 token。

这套设计直接对应 ProPhy 的 SEB/REB/progressive，但不用 VLM 蒸馏，而是用真实视频 latent 动态监督；同时用非破坏执行保住 SA，用过程完成监督提高 Joint。它是否真的超过 ProPhy，由 600/HARD180 的六项门禁和 reasoning_swap/phase_shuffle/no_phys 归因控制决定；不通过就按决策树迭代，不宣称完成。
