# R20IT6/6.2 之后：物理、画质、形变/伪影、细节粒度的架构级分析（IT7 / PVE）

日期：2026-11-22
范围：基于 IT6（71124/73001）、IT6.2（71279/73156）的已有设计、40/60/16 分数、重点样本画面和训练日志。本文是分析与设计建议，不提交训练/评测。

---

## 0. 结论

IT6.2 修掉了 IT6 的两个局部问题（整块 conditioned−reference 双执行差分、V 直接写入），把 VP004/VP019 的彩色块崩坏恢复；参数从 1.724B 降到 1.170B。但它没有解决三个核心目标：

1. **物理上限**：40/60 没有超过 IT2/IT3；reasoning_swap 14/16 不变；过程损失秩受限；时间模块同格点；PC=5 的崩坏样本是评估器失真。当前物理增益主要是“条件扰动 + 局部 state 匹配”，不是“可复用的物理因果执行”。
2. **画质/形变/伪影**：语义补充是新的 value 流，10% text-null 臂把它训练成“补场景”，VP026 两人被带状物替代；执行仍在原生 FFN 输入加全宽 operand，改变整个生成状态；VP033 头颈/手臂不稳、异常跃起/蜷缩/跌落、额外肢体。
3. **细节粒度**：当前物理分支只能在原生特征上做条件修正，最好的结果是“不损伤”；没有任何机制主动提升细节。832×480 + 高压缩 VAE 的 latent 是 21×15×26，细纹理/裂纹本身受 latent 带宽限制。

**根本原因**：物理信息仍然以“改写原生特征/FFN 输入”的方式进入生成。只要物理支路和外观支路共享同一个特征流，就必然存在“物理增益 ↔ 画质/形体损伤”的交换；IT6.2 只是把交换的位置从整块差分挪到了 FFN 输入。

**架构级解法**：把物理执行从**特征层**移到**速度层**。

- 原生 Wan + LoRA 负责外观、细节、人体先验、背景；
- 一条独立的 **Physical Velocity Expert（PVE）** 读取当前 latent、原生最后层特征、逐词物理记忆和时间/时长条件，输出 **Δv**；
- `v = v_native + α·Δv`；原生特征/attention/V/FFN 不被物理模块改写；
- PVE 用真实视频的 FM/tail、局部过程、全秩状态、时间排序、末态监督训练；
- 语义走 **routing-only**（只重分配原生文本注意力，不注入新 value）；
- 细节由 **base LoRA + PVE 的 detail head + 逐词语义路由** 提升，而不是靠物理残差“顺带”改善。

这样，物理、画质、形变、细节第一次可以分别优化，而不是互相挤占。

---

## 1. 现有设计与结果的关键事实

### 1.1 分数

| 版本 | 40 SA | 40 PC | 40 Joint | 60 SA | 60 PC | 60 Joint |
|---|---:|---:|---:|---:|---:|---:|
| 原生 Wan | 3.025 | 3.625 | 9 | 2.917 | 3.683 | 13 |
| IT2 | 3.150 | 3.725 | 11 | 3.050 | 3.750 | 14 |
| IT3 | 3.075 | 3.800 | 9 | 2.983 | 3.833 | 12 |
| IT6 | 3.125 | 3.775 | 8 | 3.017 | 3.800 | 10 |
| IT6.2 | 3.025 | 3.725 | 7 | 2.983 | 3.717 | 12 |

IT6.2 的 40 退步、60 与 IT3 接近；没有 600/HARD180。**机制更干净，但没有转化为整体收益。**

### 1.2 配对 16

| 模式 | SA | PC | Joint |
|---|---:|---:|---:|
| IT6.2 normal | 3.125 | 3.9375 | 5 |
| off | 3.125 | 3.875 | 3 |
| reasoning_swapped | 3.0625 | 3.875 | 4 |
| semantic_off | 3.0625 | 4.0625 | 4 |
| temporal_off | 3.125 | 3.875 | 3 |
| local_off | 3.1875 | 3.875 | 5 |

- normal vs off：PC +0.0625、Joint +2；物理通路有弱正效应。
- reasoning_swapped：SA/PC 各 −0.0625，Joint −1；14/16 两个分数完全不变。
- semantic_off：SA +0.0625、PC +0.125、Joint −1；语义补充有收益也有损伤。
- temporal_off：SA 相同、PC +0.0625、Joint +2；关掉时间模块反而 Joint 更好。
- local_off：SA −0.0625、PC +0.0625、Joint 不变。

### 1.3 重点样本

| 样本 | IT6.2 | 实际画面 | 根因 |
|---|---|---|---|
| VP004 尺子弯折开裂 | SA2/PC4 | 尺子可辨，但直尺裂口，无弯折受力 | 过程未完成；PC≠过程 |
| VP019 标枪投掷 | SA2/PC5 | 颜色恢复，但背景近单色，无完整投掷/落地 | PC 评估器失真 |
| VP026 两人拉绳 | SA2/PC3 | 正常只有带状物，两人不完整；semantic_off 人物回来 SA3 | 语义 value 注入替代构图 |
| VP033 起跳拦网 | SA2/PC3 | 头颈/手臂不稳，异常跃起/蜷缩/跌落 | 时间模块同格点，不是部位关联 |

### 1.4 训练日志/梯度

- 85.25% joint / 10.875% text-null reasoning-only / 4.875% joint-null。
- `semantic_value.weight` 梯度：层 0/7/14 = **3.12/2.21/1.86**；reader ~2e-4；ffn_update ~2e-2。语义 value 比物理 reader 大约 4 个数量级。
- `physics_write` 组梯度 0.216，`physics_read` 0.005，`wan_video_lora` 0.005；物理写入远大于读取。
- process 加权 0.00226 vs generation 0.317（约 0.7%）；过程项有梯度，但不是主要驱动力。
- 参数 1.170B：enhancement 282M、physics_read 567M、physics_write 264M、LoRA 57M；1600 样本/400 步 = 1 epoch。

---

## 2. 三个目标分别被什么卡住

### 2.1 物理增强被什么卡住

| 卡点 | 证据 | 机制后果 |
|---|---|---|
| 无语义路由，只有 value 注入 | VP026；semantic_value 梯度 3.1 | 语义通路替代构图，而不是让物理过程更准 |
| 无跨位置/跨时间关联 | VP033；temporal 同格点 axial | 人物大幅移动后，模型不知道“同一身体部位”在哪 |
| 过程损失秩受限 | 9/45 key 中心化秩≤8/44 | 正交方向的结构/接触/结果误差不可见 |
| reasoning 非必要条件 | 14/16 换 reasoning 不变 | 模型可忽略物理条件；PC 增益不是来自推理 |
| 条件仅在特征层 | FFN operand | 物理只能“偏置”外观特征，不能直接改运动轨迹 |
| 时长未条件化 | 2.67s 训练 vs 3.375/5.06s 评测 | 运动速率/过程完成度不可控 |
| PC 评估器失真 | VP019 SA2/PC5 | 空/抽象/崩坏画面被当“遵守物理” |

### 2.2 画质/形变/伪影被什么卡住

| 卡点 | 证据 | 机制后果 |
|---|---|---|
| 语义 value 流 | VP026；梯度 3.1 | 替换原生文本值，主体/场景被带状物替代 |
| FFN 输入全宽 operand | IT6.2 执行仍改 FFN 输入 | 改变原生 FFN 非线性响应，改色彩/形体 |
| 原生特征被物理模块改写 | 历史 IT3/IT5/IT6.2 | 人体先验被破坏，额外肢体/过度形变 |
| 时间同格点 | VP033 | 移动部位跨位置失联，动作异常 |
| 无画质/统计约束 | 无 | 颜色/主体能量无数据驱动保护 |
| 1 epoch/1.17B | 训练日志 | 过拟合到训练集构图 |

### 2.3 细节粒度被什么卡住

| 卡点 | 证据 | 机制后果 |
|---|---|---|
| 物理分支只能“不损伤” | 40/60 细节无提升 | 没有主动细节机制 |
| latent 带宽 | 21×15×26，每 token 约 32×32 像素 | 细裂纹/纹理受 VAE 压缩限制 |
| 无高分辨率/refiner | 训练/评测 832×480 | 细节上限固定 |
| 语义路由缺失 | 原生文本只读原 caption | Qwen 的材质/纹理/细节描述没有进入文本路径 |
| 物理 operand 可能抹平细节 | 历史“平色/模糊” | 物理写入压低局部能量 |

---

## 3. 架构原则：外观与物理在速度层分离

当前所有版本都在同一个特征流里做“物理条件修正”。这导致：

```
原生特征 h → 物理模块改 h（或改 FFN 输入）→ 后续层 → 输出
```

物理和外观共享同一个 h，任何物理增益都可能改变外观；任何外观保护都可能压制物理。IT6.2 把差分换成 FFN operand，只是把冲突从“整块差分”挪到“FFN 输入”。

**IT7 的原则**：

```
原生特征 h_native → 冻结/ LoRA 的 Wan → v_native
x_t, h_native, C, time/duration → PVE → Δv
v = v_native + α·Δv
```

- 原生 h_native、attention、V、FFN、decoder 不被物理模块改写；外观/细节/人体先验保留。
- PVE 在速度空间（48 通道 latent）直接修正运动/接触/形变；它可以看到全视频特征和物理记忆。
- 物理与外观是**两个加法通道**，不是同一个特征流里的竞争。
- 没有 gate/clamp/fallback；α 可学习，PVE 输出零初始化，初始严格等价原生。

这不是“防御性设计”，而是**把物理从“改写外观”改成“修正速度”**，是信息流的分工。

---

## 4. IT7 架构：Physical Velocity Expert（PVE）

### 4.1 总览

```
Qwen reasoning + request words → 逐词 C（保留 IT6 的 SourceMemory）
                                      │
原生 Wan + LoRA（外观/细节/人体先验） → v_native, h_last
                                      │
x_t, h_last, C, t/PTS, duration → PVE → Δv
                                      │
v = v_native + α·Δv  → 采样
```

### 4.2 PVE 输入

- `x_t`：当前 noisy latent，48×21×15×26。
- `h_last`：原生 Wan 最后层（或 21/28 层）的 3072×8190 hidden features；可选，用于给 PVE 全局语义。
- `C`：IT6 的逐词物理记忆（长度=词数，3072），不再做 256 槽。
- `t`：源 PTS 秒数 / 参考时长（不是 0–1 相对索引）。
- `duration`：目标秒数 token（3.375s/5.0625s；训练用源时长）。
- `sigma`：扩散时间；PVE 用原生 time modulation 或自己的 sigma embedding。

### 4.3 PVE 结构

**低频全局分支**：
- 把 latent 下采样到约 11×8×13（1144 token），投影到 512/768 维；
- 2–3 层 full-video attention（或 flash attention），Q/K 由物理 read 条件化；
- 让任意 token 在任意时间/位置找到移动的身体部位/物体；无轨迹、无框、无掩码；
- 输出上采样回 21×15×26。

**高频局部分支**：
- 3D U-Net/conv 在 21×15×26 分辨率，48→128→256→128→48；
- 逐位置局部时空上下文，补接触/形变/纹理；
- 与全局分支相加，输出 Δv。

**物理条件**：
- 每个 latent token 用 `query = W_q h_token + p(t,duration)` 读 C；
- read 进入全局/局部两个分支的 modulation（FiLM 或 cross-attn），不替换视频 V；
- 语义路由在原生文本路径（见 4.5），不进入 PVE 的 value。

**参数**：PVE ~100–200M；base LoRA rank64 ~100M；总计 ~300M，远小于 IT6.2 的 1.17B。

**初始化**：Δv 输出层零初始化；α 初始 0.1；初始严格等价原生 v_native。

### 4.4 训练目标

```
L = 0.8 L_FM + 0.2 L_tail
  + 0.10 L_state_local       # 局部邻域 KL（IT6.2 的 2×2/4×4，±2/3×3）
  + 0.05 L_direct            # 全秩同索引状态匹配
  + 0.05 L_rank              # 时间排序，真实状态差决定 margin
  + 0.10 L_final             # 末态锚定
  + 0.02 L_recon             # read 重建 reasoning（训练期）
```

- `L_direct`：`mean_i ||z_i−r_i||²/(Var(r_i)+eps)`，补 KL 的正交补盲区。
- `L_rank`：`relu(||z_i−r_i||² − ||z_i−r_{i±k}||² + m||r_i−r_{i±k}||²)`；真实相同状态 margin=0。
- `L_final`：末帧局部状态匹配。
- `L_recon`：`||D(read)−Pool(reasoning)||²`；保证 read 携带 reasoning；不是蒸馏/对比。
- 没有 RGB、帧差分、轨迹、框/掩码、错误条件 margin、独立 future head。

### 4.5 语义：routing-only

删除 `semantic_value`/新 value 流。原生文本 attention 加偏置：

```
A = softmax(Q_video K_text^T/√d + B)
B_ij = (W_a read_i)·(W_b text_j)/√d
h_text = A V_native
```

- 只重分配原生 caption 值；不能合成新主体/场景；VP026 结构上不会重演。
- 语义信息进入原生文本路径；Qwen 的材质/纹理/细节描述可被更强地读到 → 细节/SA 杠杆。
- 训练臂改 85% joint / 10% text-only / 5% joint-null；删除 text-null 臂。
- 推理可选推理 CFG：`v_text + s_phys(v_joint − v_text_only)`；s_phys 扫描验证。

### 4.6 细节：三条杠杆

1. **base LoRA**：rank64，800 步/2 epoch；让原生 Wan 适配 1600 条高质量视频的外观/细节。
2. **PVE detail head**：高频局部分支 + tail loss；在 latent 空间补高频结构；VAE 解码后体现为纹理/边缘细节。
3. **routing-only 语义**：Qwen reasoning 的材质/纹理词进入原生文本路径；不替换主体。
4. 可选 **latent refiner**：2× 空间 latent 精修（42×30×52），用同一批源视频高分辨率 latent 训练；不改 benchmark 协议，作为额外质量层；需单独授权。

### 4.7 运动/时长

- 时间坐标用源 PTS 秒数/参考时长；duration token 给出目标时长。
- 可选 TRE：同一批 1600 源视频重编码 3.375s/5.06s 片段；78.4% 源视频 ≥5s；不新增 Qwen。
- PVE 在速度层学习运动；full-video attention 关联移动部位；duration 控制速率。

### 4.8 训练阶段

| 阶段 | 更新 | 模块 | 目的 |
|---|---:|---|---|
| A | 1–200 | PVE + 语义 routing | 先学物理速度修正，base 冻结 |
| B | 201–800 | + base LoRA rank64 | 外观/细节适配；联合 |

- 400 步协议可做 Gate 1；800 步做目标版本。
- 1600 数据 + human/sports 重加权；5% joint-null；10% text-only。
- 记录 `Δv RMS / v_native RMS`、read 梯度、各 role 梯度；如果 Δv 太小，PVE 没起作用；太大则检查 FM/tail。

### 4.9 推理

- 两路 CFG5 不变；PVE 每步运行。
- 可选 reasoning CFG（第三路）用于归因/增益；不改变官方协议。
- 无 verifier、无 best-of-N、无额外物理强度 gate。

---

## 5. 为什么 PVE 能同时解决三个目标

### 5.1 物理

- 速度层的 Δv 可以直接改变轨迹/接触/形变；不像特征 operand 只能“偏置”外观。
- full-video attention 在低分辨率全局分支关联移动部位；局部 3D 分支补接触/形变。
- 逐词 C + 绝对时间/时长让 reasoning 和过程顺序进入速度预测。
- 全秩/排序/末态监督直接约束结构、顺序、结果，而不只是分布相似。
- reasoning CFG/read 重建让正确 reasoning 的边际可测、可用。

### 5.2 画质/形变/伪影

- 原生 Wan 的 attention/V/FFN/decoder 不再被物理模块改写；人体先验、背景、细节保留。
- Δv 是加法修正；FM/tail 会惩罚导致画面错误的修正；没有 gate/clamp，但有数据驱动目标。
- 语义 routing-only 不会替换主体/场景；VP026 类构图替代在结构上被消除。
- 额外肢体/过度形变主要来自改写原生特征；PVE 不改特征，风险显著降低。

### 5.3 细节

- base LoRA + PVE detail head + routing-only 语义三管齐下；物理不再是细节的负担。
- tail loss 在 latent 高误差区域加权；detail head 学习补高频。
- 可选 latent refiner/高分辨率作为后续质量层。

---

## 6. 与 ProPhy 的对照

| 维度 | ProPhy | IT6.2 | IT7/PVE |
|---|---|---|---|
| 语义专家 | SEB，文本驱动视频级原则 | value 注入（替代构图） | routing-only 文本注意力偏置 |
| 局部细化 | REB，token-level 空间局部 | FFN operand + 局部 conv | PVE 高频 3D 分支 + 全视频低分全局分支 |
| 注入 | progressive anisotropic，特征层 | FFN 输入 operand | **速度层加法 Δv**；特征层不改写 |
| 监督 | VLM 蒸馏 + 生成 | 生成 + 秩受限过程 | 生成 + 全秩/排序/末态/read 重建；无蒸馏 |
| 画质风险 | 未强调 | 语义/operand 改特征 | base 保留；物理只改速度 |
| 细节 | 未强调 | 无主动细节 | base LoRA + detail head + 语义路由 |
| 过程 | 未强调 | 局部 KL | 局部 KL + 全秩 + 排序 + 末态 + 时长 |

**超越路径**：ProPhy 用蒸馏获得局部物理监督；IT7 用**速度层残差 + 真实视频状态监督**替代，且不牺牲原生外观。只要 PVE 的 Δv 在 600 上带来 PC/Joint 提升且 SA 不回退，就具备超过 ProPhy 的结构条件。

---

## 7. 苏格拉底复核（12 轮）

**R1：PVE 是不是又一个“物理分支”，会重复 IT5/IT6 的失败？**
不同：IT5/IT6 在**特征层**改写原生 attention/FFN/operand；PVE 在**速度层**加 Δv，原生特征/attention/V/FFN 全不动。物理和外观不再共享同一个特征流。

**R2：Δv 会不会改坏画质/产生色块？**
Δv 是 48 通道 latent 修正，FM/tail 直接惩罚错误；base 的 v_native 仍在。没有 gate/clamp；α 可学习。若 Δv 过大，FM 会把它拉回；如果仍坏，检查 PVE 容量/学习率，而不是加保护。

**R3：PVE 能从 1600 条视频学到物理吗？**
PVE 不是从零学视频模型，而是在强 base 上学习**残差**；1600 条足够学系统性修正（接触、落地、速度）。800 步/2 epoch；如果不够，TRE/重加权/更多步。

**R4：full-video attention 会不会太贵？**
低频分支下采样到 ~1144 token，2–3 层；高频分支是 3D conv。总成本约 base 的 10–20%，可接受。

**R5：routing-only 语义会不会太弱，SA 提不上去？**
routing 只能重分配原生 caption 值；SA 提升来自“让正确词被更强读到”+ Qwen 材质/细节进入文本路径。先验证 VP026 保主体；如果 SA 不够，把语义内容放进 PVE 的条件（不是原生文本 V）。

**R6：过程损失怎么保证不是又一个秩受限 KL？**
保留局部 KL，但加全秩直接项、时间排序、末态；排序 margin 由真实状态差决定，静止/周期不罚。每项消融，不盲目堆。

**R7：reasoning 怎么真正生效？**
text-only 臂 + 推理 CFG + read 重建 + 梯度平衡；16 例换 reasoning 必须出现可测差异，否则设计失败。

**R8：PC=5 的崩坏样本怎么办？**
官方 PC 不带 caption；加 PC_valid/Joint_valid（未崩坏）、过程检查表、SA/Joint；不拿 PC=5 当物理证据。

**R9：运动速率过快怎么办？**
绝对 PTS + duration token + TRE；PVE 在速度层学习正确速率；不要用调慢播放冒充。

**R10：额外肢体怎么解决？**
PVE 不改原生特征/attention，人体先验保留；full-video 低分全局分支关联部位；语义不注入 value。画质审计统计额外肢体。

**R11：1.17B/1 epoch 过拟合怎么办？**
PVE ~100–200M + base LoRA rank64 + 800 步/2 epoch + TRE/重加权；比 IT6.2 更小、更多数据暴露。

**R12：怎么保证不是只在 16/40 上好看？**
600/HARD180 主门禁 + 分层 category/action + 3 seeds + 过程检查 + quality-aware；16 只做归因。

---

## 8. 门禁与决策树

### Gate 1（400 步 + 40/16）

- normal vs off：PC ≥ +0.15；SA 不低于 off。
- reasoning_swapped：normal 至少一项 ≥ +0.10，≥60% 配对不降；否则 reasoning 未生效。
- VP026：人物必须保留；normal SA ≥ semantic_off SA。
- VP033：形体/动作改善；额外肢体计数下降。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；细节不差于原生。
- 记录 Δv RMS/v_native RMS；太小/太大都不是质量证据，只用于诊断。

### Gate 2（600/HARD180）

| 指标 | ProPhy-Wan | IT7 目标 |
|---|---:|---:|
| ALL600 SA | 32.0% | >32.0% |
| ALL600 PC | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时 PC_valid/Joint_valid、category/action、5 分制均值、配对 CI。

### Gate 3（归因/画质/细节）

- 消融：no_pve、routing_off、text_only_arm、reasoning CFG 0/0.5/1.0、global_off、local_off、direct_off、rank_off、final_off、400/800。
- 3 seeds；60 例过程检查表；VBench aesthetic/sharpness；额外肢体/主体消失/色块统计。

### 决策树

- PC 不涨：PVE Δv 太小/未用 reasoning；查 Δv RMS、reasoning CFG、read 重建。
- SA 回退：routing 偏置太强/语义内容错；查 VP026、semantic_routing_off；必要时把语义内容移到 PVE 条件。
- 形变/额外肢体：PVE 局部高频分支过强/时间关联错；查 global/local 分支、temporal window；不要回退到特征 operand。
- 细节不足：base LoRA/detail head/tail；再考虑 latent refiner/高分辨率。
- 速率不对：PTS/duration/TRE。
- 只在 40 好：600/分层/3 seeds。

---

## 9. 当前状态与建议

- IT6/IT6.2 已完整评测并保留；没有 600/HARD180；此前用户指示暂不提交新版本。
- 本文是设计建议，不提交训练/评测。
- 如果授权下一版，建议分两步：
  1. **IT6.3（最小改动）**：routing-only 语义 + text-only 臂 + reasoning CFG + 内容时间关联 + block 后 token-local 残差 + 全秩/排序/末态 + 绝对 PTS/时长 + quality-aware 评测。验证“不换架构能否止损/小幅提升”。
  2. **IT7/PVE（上限提升）**：速度层 PVE + base LoRA + detail head + TRE。若 IT6.3 的 600 仍达不到 ProPhy，直接走 PVE；不要继续在特征层加模块。
- 两条线都要保留 IT6/IT6.2 的逐词 C、官方-fresh、初始等价、全尺寸检查、两路 CFG、40/60/600 协议。

---

## 10. 未解决/需授权

1. TRE 是否允许（视频重编码，非新 Qwen 预处理）。
2. 推理 CFG 第三路是否允许（IT5.3 曾选择“无第三路”）。
3. PVE 的 full-video 低分全局分支显存/速度；需全尺寸 check。
4. base LoRA rank64/800 步是否授权（当前 400 步协议）。
5. latent refiner/高分辨率的协议与授权。
6. 600 matched native 协议统一（solver/negative）。
7. ProPhy 全文细节未读；目前依据摘要/表 1。

---

## 11. 一句话

IT6.2 修掉了颜色崩坏和整块差分，但物理仍在特征层改写原生生成：语义 value 替代构图（VP026）、时间同格点（VP033）、过程损失秩受限、reasoning 边际几乎为零、细节没有主动机制。IT7/PVE 把物理移到速度层：原生 Wan 保留外观/细节/人体先验，PVE 用全视频内容关联 + 逐词 C + 全秩过程监督输出 Δv；语义只做 routing，细节由 base LoRA + detail head + 语义路由提升。这样物理、画质、形变、细节不再互相挤占，才有可能在 600/HARD180 上全面超过 ProPhy。
