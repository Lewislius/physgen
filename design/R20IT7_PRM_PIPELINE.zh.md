# R20IT7 / PRM：Plan-Route-Memory 物理流水线（终版模块设计）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据；只改模块、损失、推理 Pipe。
基础：RIT2/3/6 的逐词 C、physical reader、local context、FFN/block 残差；不继承 IT6.3 的 detail head/σ 调度/全视频/第二 reader。
禁止：速度层、抽象“场”、object/contact slot、mask、轨迹、gate/clamp/verifier。

---

## 0. 一句话

**把 reasoning 先变成一份“物理计划”，再用计划去路由原生文本、驱动局部交互、跟踪过程进度；物理只做局部残差，不改原生 attention/V/FFN。** 模块流水线：

```
Reasoning → Plan Encoder → Process Memory → Route Module → Interaction Module → 原生 Wan
                                                    ↑                ↑
                                              Reasoning Guidance Pipe（text-only vs joint）
```

---

## 1. 为什么之前的模块不行

| 之前 | 问题 |
|---|---|
| IT2 PWCA Q/K | 只改 attention，收益弱；来源不特异 |
| IT3 整块差分 + V 写 | 全局写入；色块/形变/主体消失 |
| IT5 全局 write/读混合 | 黑帧/主体消失 |
| IT6 逐词 C + FFN operand | 表征更好，但 reasoning 仍可忽略；过程无结构 |
| IT6.2 语义 value | 替代构图（VP026） |
| IT6.3 detail/σ/全视频/第二 reader | 伪影、半透明混合、运动发急、PC 下降 |

**共同点**：要么在特征上做无结构的全局写入，要么把 reasoning 当额外 value，没有“计划/路由/过程”的模块分工。

---

## 2. 模块 1：Plan Encoder（PE）

### 输入
- 完整 Qwen reasoning words（N×4096）；
- Qwen relations（3–4 条）；
- request words（M×4096）。

### 结构
- 2 层 3072 transformer；
- K=8 个 learnable **event query**；每个 event query 通过 cross-attention 读 reasoning words + relations；
- 每个 event token 加一个可学习 **order embedding**；不硬绑“第 1 条=初态”，order 是软条件；
- 一个 scene token 读 request words，保主体/场景。

### 输出
- `E = {e_1..e_8}`（3072-d event tokens）；
- `scene`（3072-d）；
- `order`（8×3072 的 order embedding）。

### 作用
- 把无序逐词 C 变成**有过程结构的 8 个事件**；
- 事件不是 object slot，不是物体类别；是“动作/对象/结果的短语级事件”；
- reasoning 的完整内容进入事件，不用挑选句子。

### 参数
约 100M（2 层 3072 transformer + 8 个 query）。

---

## 3. 模块 2：Process Memory（PM）

### 输入
- event tokens `E`；
- 当前视频 token 特征 `h_i`（选定层）；
- 归一化时间 `t`。

### 结构
- 一个 **K-slot memory**（K=8），不是场、不是递推状态；
- 对每个视频 token，计算它对 8 个事件的 attention：
  ```python
  a_i = softmax( (W_q h_i)·(W_k E + order)^T / sqrt(d) )
  e_i = Σ_k a_{i,k} (E_k + order_k)
  ```
- `a_i` 是“当前位置/时刻属于哪个过程事件”的软分布；`e_i` 是该事件的 embedding。
- 没有 GRU、没有 recurrence、没有状态演化；每帧独立读 memory。

### 作用
- 让每个视频 token 知道“现在处于过程的哪一步”；
- 为 Route/Interaction 提供事件条件；
- 软分布，不硬分阶段；静止/周期视频不需要强制进度。

### 参数
约 20M（W_q/W_k 3072）。

---

## 4. 模块 3：Route Module（RM）

### 位置
层 0/7/14/21（不碰 28，避免末端细节）。

### 结构
- 用 `e_i` 与原请求文本 context 计算一个 **文本注意力偏置**：
  ```python
  B_ij = (W_a e_i)·(W_b context_j) / sqrt(d)
  B_ij = B_ij - mean_j B_ij          # 只重分配，不加常量
  A = softmax(QK^T/sqrt(d) + B)
  h_text = A @ V_native               # V 仍是原生 caption
  ```
- 删除 `semantic_value`/新 value 流；只改注意力权重。
- `W_a` 零初始化，`W_b` 复制对应 depth 的原生 text K（可训练），避免全零无梯度。

### 作用
- 让“当前事件”去强调 prompt 里对应的主体/动作/对象/结果词；
- 不是把 reasoning 当新 value，不会替代构图；
- 直接改善 reasoning 对生成的可见影响。

### 参数
4 层 × 2×9.4M ≈ 75M。

---

## 5. 模块 4：Interaction Module（IM）

### 位置
只放层 14/28（两层，不是五个；减少特征扰动）。

### 结构
- 局部 5×5×5 内容 attention，只在局部时空邻域：
  ```python
  q = W_q h_i + W_qe e_i
  k = W_k h_j + W_ke e_j      # j ∈ 5×5×5
  v = W_v h_j
  r_i = LocalAttn(q,k,v)
  ```
- `r_i` 与当前 state/local/event 融合，产生 **block 后 token-local 残差**：
  ```python
  native_out = semantic + native.ffn(features) * fg      # 原生 FFN 完整
  delta_i = scale_l * W_o( SiLU(W_c r_i) * W_v2([native_out_i; local_i; e_i]) )
  x = native_out + delta_i
  ```
- `W_o` 零初始化；`scale_l` 可学习，初始 0.1；无 gate/clamp。
- 不改原生 attention/V/FFN；不在 FFN 输入上加 operand；不做全视频；不做第二 reader；不做 detail head；不做 σ 调度。

### 作用
- 局部 5×5×5 覆盖手/工具/球/接触点/落地点；
- 事件条件让局部交互知道“该做什么”；
- block 后残差保留原生 FFN 的非线性响应，减少色块/瞬移/过度形变；
- 只在 14/28 两层，避免多站点叠加扰动。

### 参数
2 层 ×（4×9.4M attention + 9.4M W_c + 28.3M W_v2 + 9.4M W_o）≈ 113M。

---

## 6. 模块 5：Reasoning Guidance Pipe（RGP）

### 训练臂
- 85% joint：text + reasoning；
- 10% text-only：text 全，reasoning 空；
- 5% joint-null：都空。
- 删除 text-null/reasoning-only 臂（它训练语义通路补场景）。

### 推理 Pipe
- 同一 checkpoint 跑两次：
  - `v_joint`：text + reasoning + plan；
  - `v_text`：text 全，reasoning 空，plan 为空。
- 组合：
  ```python
  v = v_joint + s_phys * (v_joint - v_text)
  ```
- `s_phys` 在 16/40 扫描 0/0.25/0.5/1.0；不是 wrong-condition margin；放大的是“reasoning 的边际”。

### 作用
- 直接检验/放大 reasoning 对生成的影响；
- 如果 s_phys 有效，说明 Plan/Route/Interaction 真的用了 reasoning；如果无效，淘汰，不要加模块。

---

## 7. 损失

```
L = 0.8 FM + 0.2 tail
  + ramp32 * 0.05 * 4σ(1−σ) * L_state_local
```

- `L_state_local`：现有 4×4 cell、±2 帧、3×3 空间的真实状态分布 KL。
- 不加 final-state/order/endpoint（用户已删除）；过程结构由 Plan + Process Memory + 生成损失学习。
- 不加 detail head/σ 调度/第二 reader/text-only-alone。
- 可选：process attention 使用熵监控（不是损失），防止 8 个事件塌缩；如果塌缩，增加 K 或 order 多样性，不加对比损失。

---

## 8. 参数与训练

| 模块 | 参数 |
|---|---:|
| SourceMemory（逐词 C, IT6） | 282M |
| Plan Encoder（PE） | 100M |
| Process Memory（PM） | 20M |
| Route Module（RM） | 75M |
| Interaction Module（IM） | 113M |
| video LoRA rank32 | 57M |
| 合计 | ~647M |

- 1600 条、400 步、85/10/5；
- 阶段 A 1–200：PE/PM/RM/IM；base 冻结；
- 阶段 B 201–400：+ LoRA；
- 峰值预计 32–36 GiB；比 IT6.3 1.17B 少约 45%。

---

## 9. 为什么这条 Pipeline 能解决你的问题

| 问题 | 模块 |
|---|---|
| reasoning 无效（vs 无关 reasoning） | Plan Encoder 用完整 reasoning；Process Memory 给每 token 事件；Route 让事件影响 caption 注意力；Guidance Pipe 放大边际；reasoning_swap 必须改变事件/偏置/输出 |
| PC 上限 | 局部 Interaction 让接触/落地/形变有执行通路；事件/过程 memory 给顺序；不是全局写入 |
| 过程顺序/完成度 | 8 个事件 + 每帧事件分布；Route/Interaction 按事件执行；不硬绑阶段、不伪造进度 |
| 过度形变/瞬移/跳变 | 只在 14/28 两层加 block 后局部残差；不改原生 attention/V/FFN；无全视频/σ/detail |
| 伪影/破碎/半透明混合 | 无 detail head/全视频特征写入/第二 reader；局部 5×5×5 不会混背景 |
| 细节粒度 | base 路径完整；无输出卷积改 velocity；tail 保留；细节不因物理模块受损 |
| 运动发急 | 无 σ 调度；原生采样节奏不变；物理只做局部残差 |
| 画质 | 物理不写原生 FFN 输入；block 后残差 scale 小；无全局写入 |

---

## 10. 门禁

### Gate 1（400 步 + 40/16）
- reasoning_swap：Plan/Route/Interaction 的偏置/输出显著变化；正常 vs 无 reasoning 的 PC/过程有可测差异；否则失败。
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体计数不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
- ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；PC_valid/Joint_valid；category/action；3 seeds。

---

## 11. 苏格拉底复核

**R1：为什么不是又一个 IT6.3 堆模块？**
IT6.3 是 detail/σ/全视频/第二 reader/FFN operand 的全局叠加；PRM 是 Plan→Memory→Route→Interaction 的分工，只有两个局部交互层、block 后残差、无 detail/σ/全视频/第二 reader。

**R2：为什么 Plan/Process Memory 不是“场”？**
它是 8 个 event token 的 key-value memory，每帧做一次 attention 读取；没有递推、没有空间场、没有状态演化。一个普通模块。

**R3：为什么 Route 不会替代主体？**
它只加文本 attention 偏置，V 仍是原生 caption；没有新 value。B 对文本 token 去均值，只重分配。

**R4：为什么 Interaction 只在 14/28？**
减少特征扰动；14 层管中部过程，28 层管局部接触/结果；五个站点叠加是 IT6.3 画质变差的原因之一。

**R5：为什么 block 后残差不是速度层？**
它是特征空间的 token-local 残差，仍经过原生后续层和 decoder；不是速度预测，不是独立专家。

**R6：为什么 Guidance Pipe 不是 wrong-condition margin？**
text-only 是“无 reasoning”的边际，不是错误 reasoning；训练不用错误条件；CFG 只放大正确条件的差。

**R7：没有 order/final 损失，过程怎么保证？**
Plan 的 8 个事件 + Process Memory 的每帧事件分布 + 局部状态 KL；如果 Gate 1 仍不完成，再向你申请一个 plan-progress ranking（不是 final-state，不是帧差分），不偷偷加。

**R8：细节怎么保证？**
base 路径完整；无 detail head/输出卷积；tail 保留。400/1600 下“不损伤”可保证，“提升”需要数据/refiner，不能保证。

**R9：400 步能收敛吗？**
PE/PM/RM/IM 共 ~308M，但都是小模块；400 步 1 epoch 可学；如果 Gate 1 显示没学到，减 K/减层，而不是加步数。

**R10：600 能超过 ProPhy 吗？**
PRM 把上限从“全局特征适配”抬到“计划-路由-局部交互”；但 400/1600 下 600>65/32/26.5 没有保证。40 达标后跑 600；不够则需要数据/训练/更强先验。

---

## 12. 诚实边界

- 400/1600/不改数据：40 目标可打；600 全面超过 ProPhy 没有可信保证。
- 细节“提升”：PRM 保证不损伤；要提升需数据/步数/refiner。
- 基座自身的人体/快速运动伪影：PRM 不放大，但不能全修。
- PC 评估器失真：VP019 SA2/PC5；必须 quality-aware + 过程检查表。
- 如果 Gate 1 的 reasoning_swap 仍无差异，说明 Plan/Route/Interaction 没用到 reasoning；淘汰，不要加模块。

---

## 13. 结论

PRM 是模块/Pipeline 设计，不是速度层/场：
- **Plan Encoder** 把完整 reasoning 变成 8 个事件；
- **Process Memory** 让每个 token 知道当前事件；
- **Route Module** 用事件偏置原生 caption 注意力（不改 V）；
- **Interaction Module** 只在 14/28 两层加局部 5×5×5 的 block 后残差；
- **Reasoning Guidance Pipe** 用 text-only vs joint 放大 reasoning 边际。

这套结构直接对应你要求的 reasoning 有效、PC 提升、过程顺序、形变/伪影/细节保护，并且没有速度层、没有抽象场、没有 gate/clamp。400 步/1600 条下先打 40 目标；600 是后续门禁，不能保证。
