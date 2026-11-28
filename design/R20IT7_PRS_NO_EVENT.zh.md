# R20IT7 / PRS：Per-word + Relation-Summary 物理流水线（无 Event Token）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据。
基础：RIT2/3/6 的逐词 C、physical reader、local context、block 残差。
禁止：event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、掩码、蒸馏、RL、RGB 损失、帧差分、速度层、抽象场、gate/clamp。

---

## 0. 结论

**不需要 event token。** 过程结构直接用 Qwen 已有的 3–4 条 relation（`word_groups`）做 **relation summary**，每帧做一次 3–4 维 relation attention；不新增 token 类型、不新增可学习 query family、不做转移矩阵/演化。

流水线：

```
逐词 C（完整 reasoning）→ Relation Summary（3–4 条 relation 的词组池化）
        ↓
Relation Read（每 token 读 3–4 个 relation）
        ↓
Route Module（0/7/14/21）：relation read → 原生 caption 注意力偏置（V 原生）
        ↓
Interaction Module（14/21/28）：局部 5×5×5 + relation read
        → block 后 token-local 残差（scale 0.1，W_o 零初始化）
        ↓
原生 Wan；Reasoning Guidance Pipe：v_joint + s_phys(v_joint − v_text)
```

没有 event token、没有 transition matrix、没有速度层/场。

---

## 1. 为什么不用 event token

| 方案 | 问题 |
|---|---|
| 8 个 event query | 平均 7–10 词/事件，多阶段过程容量不够 |
| 14–26 个 event token | 需要 relation 分段、order 索引、使用熵监控；中间变量多；未证明比 relation summary 有效 |
| 256 槽 | IT3 已证明塌缩（execute 槽内能量 1.96%、c_pair_cosine 0.888） |
| Entity/Relation/Dynamics/Outcome/Uncertainty family | token 类型过多；每个类型都要证明；泛化/偏差风险 |

**Relation summary 的优势**：
- 直接来自 Qwen 已有 relation 分组，不是新标签；
- 只有 3–4 个向量，不是 14–26 个；
- 没有可学习 query family，不会出现 query 塌缩；
- 过程结构（relation 顺序）已经在数据里；
- 路由/交互只需要“当前属于哪条 relation”，不是“哪个 event token”。

---

## 2. 模块 1：逐词 C（沿用 IT6）

```
C_j = N_j + W_update LN( H_j + Attn(H_j, Q_enhanced) )
```

- 长度=完整 reasoning 词数；不做 256 槽；
- 每个词保留 native Wan 编码 + Qwen 增强；
- 物理 K/V 投影同一份 C；
- 不注入原生文本 V，不做 semantic_value。

参数：约 282M（IT6 SourceMemory）。

---

## 3. 模块 2：Relation Summary + Relation Read

### Relation Summary
- Qwen reasoning 已有 3–4 条 relation，每条 relation 对应一组词（`word_groups`）；
- 对每条 relation 的 C 词做 mean/attention pool：
  ```
  R_r = mean_{j∈relation r} C_j        # 或一个轻量 attention pool
  R_r ← R_r + order_r                  # relation index embedding
  ```
- 只有 3–4 个向量；不是 event token family；没有新的可学习 query；不新增标签。

### Relation Read
对每个视频 token：
```
a_i = softmax( (W_q h_i)·(W_k R)^T / sqrt(d) )
e_i = Σ_r a_i,r R_r
```
- `a_i` 是 3–4 维“当前属于哪条 relation”的软分布；
- `e_i` 是该 relation 的条件；
- 没有递推、没有 transition matrix、没有状态演化；
- 每帧独立读，软分布；静止/周期不强制进度。

参数：约 20M（W_q/W_k 3072）。

---

## 4. 模块 3：Route Module（0/7/14/21）

```
B_ij = (W_a e_i)·(W_b context_j) / sqrt(d)
B_ij = B_ij - mean_j B_ij
A = softmax(QK^T/sqrt(d) + B)
h_text = A @ V_native
```

- 只改原生 caption 注意力权重，V 仍是原生；
- `W_a` 零初始化；`W_b` 复制对应深度原生 text K（可训练）；
- 删除 semantic_value/新 value 流；
- 不替代主体/构图。

参数：4 层 × 2×9.4M ≈ 75M。

---

## 5. 模块 4：Interaction Module（14/21/28）

```
q = W_q h_i + W_qe e_i
k = W_k h_j + W_ke e_j        # j ∈ 5×5×5 局部邻域
v = W_v h_j
r_i = LocalAttn(q,k,v)

native_out = semantic + native.ffn(features) * fg      # 原生 FFN 完整
delta_i = scale_l * W_o( SiLU(W_c r_i) * W_v2([native_out_i; local_i; e_i]) )
x = native_out + delta_i
```

- 只在 14/21/28 三层；局部 5×5×5，不做全视频；
- 不改原生 attention/V/FFN；不在 FFN 输入上加 operand；
- `W_o` 零初始化；`scale_l` 可学习，初始 0.1；无 gate/clamp；
- 不做 detail head、不做 σ 调度、不做第二 reader。

参数：3 层 ×（4×9.4M + 9.4M + 28.3M + 9.4M）≈ 170M。

---

## 6. 模块 5：Reasoning Guidance Pipe

训练臂：
- 85% joint：text + reasoning；
- 10% text-only：text 全，reasoning 空；
- 5% joint-null：都空。

推理：
```
v = v_joint + s_phys * (v_joint - v_text)
```
- `s_phys` 在 16/40 扫描 0/0.25/0.5/1.0；
- 不是 wrong-condition margin；放大“有 reasoning vs 无 reasoning”的边际；
- 如果无效，说明 relation read/route/interaction 没用到 reasoning，淘汰。

---

## 7. 损失

```
L = 0.8 FM + 0.2 tail
  + ramp32 * 0.05 * 4σ(1−σ) * L_state_local
```

- `L_state_local`：现有 4×4 cell、±2 帧、3×3 空间真实状态 KL；
- 不加 final-state/order/endpoint；过程结构靠 relation summary/read + 生成损失；
- 不加 RGB/帧差分/轨迹/distillation/RL；
- 可选：relation attention 使用熵监控（不是损失），防止只读一条 relation；如果塌缩，增加 relation pool 的 attention 温度，不加对比损失。

---

## 8. 参数与训练

| 模块 | 参数 |
|---|---:|
| 逐词 C（SourceMemory） | 282M |
| Relation Summary/Read | 20M |
| Route Module（4 层） | 75M |
| Interaction Module（3 层） | 170M |
| video LoRA rank32 | 57M |
| 合计 | ~604M |

- 400 步、85/10/5；阶段 A 1–200（Relation/Route/Interaction），阶段 B 201–400（+LoRA）；
- 峰值预计 32–36 GiB；比 IT6.3 1.17B 少约 48%。

---

## 9. 解决哪些问题、不解决哪些

| 问题 | 机制 |
|---|---|
| reasoning vs 无关 reasoning 无差异 | 逐词 C + relation read + route 偏置 + Guidance Pipe；reasoning_swap 必须改变 relation read/偏置/输出 |
| PC 上限 | 14/21/28 局部 interaction 让接触/落地/形变有执行通路；不是全局写入 |
| 过程顺序/完成度 | 3–4 条 relation 的顺序 + 每 token relation read；软条件，不伪造进度 |
| 过度形变/瞬移/跳变 | 只在 14/21/28 加 block 后局部残差；不改原生 attention/V/FFN；无全视频/σ/detail |
| 伪影/破碎/半透明混合 | 无 detail head/全视频特征写入/第二 reader；局部 5×5×5 不混背景 |
| 细节粒度 | base 路径完整；无输出卷积改 velocity；tail 保留；细节不因物理模块受损 |
| 运动发急 | 无 σ 调度；原生采样节奏不变；物理只做局部残差 |

**不解决**：
- 没有 event token/transition matrix，过程因果是软 relation 条件，不是显式因果模型；如果 Gate 显示顺序仍错，需要你允许一个**单一 relation-progress bias**（不是 token family），我再加；不偷偷加。
- 600/HARD 全面超过 ProPhy：400/1600 下没有可信保证。
- 细节“提升”：base 路径保留，提升需要数据/步数/refiner。
- 基座自身人体/快速运动伪影：不放大，不能全修。

---

## 10. 门禁

### Gate 1（400 步 + 40/16）
- reasoning_swap：relation read/route 偏置/输出显著变化；正常 vs 无 reasoning 的 PC/过程有可测差异；否则失败。
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体计数不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
- ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；PC_valid/Joint_valid；category/action；3 seeds。

---

## 11. 苏格拉底复核

**R1：没有 event token，过程结构够吗？**
Qwen 的 3–4 条 relation 已经是过程结构；relation summary/read 只读这些现有分组，不新增 token 类型。它比 event token 少中间变量，比 256 槽不易塌缩。

**R2：3–4 个 relation 够不够多？**
reasoning 只有 3–4 条 relation；强行拆 14–26 个 event 会引入未证明的中间变量。如果 Gate 显示 relation 太粗，先增加 relation 内的 attention pooling 精度（不是新增 token family）。

**R3：没有 transition matrix，因果怎么保证？**
relation 顺序 + 每 token relation read + 局部状态 KL 是软过程条件；不是显式因果模型。如果 Gate 顺序仍错，向你申请一个单一 relation-progress bias，不偷偷加。

**R4：Interaction 为什么 14/21/28？**
14 管中部过程，21 管中后段，28 管接触/结果；局部 5×5×5 + block 后残差，不做全视频/FFN 输入；比 IT6.3 五站点/全视频/第二 reader 风险低。

**R5：运动稳定性靠什么？**
只在 14/21/28 加小残差；不改原生 attention/V/FFN；无 σ 调度/detail head/全视频；base motion prior 完整。

**R6：reasoning 怎么生效？**
逐词 C + relation read + route 偏置 + text-only vs joint guidance；reasoning_swap 是硬门禁。

**R7：400 步/1600 条能到 40 目标吗？**
Relation/Route/Interaction 共 ~265M，400 步可学；40 可逐例打。600 不保证。

---

## 12. 结论

**不需要 event token。** 过程结构用 Qwen 已有 3–4 条 relation 的 summary/read；物理执行只在 14/21/28 加局部 5×5×5 的 block 后残差；reasoning 用 text-only vs joint guidance 放大。没有 token family、没有 object/contact slot、没有轨迹/掩码/蒸馏/RL/RGB/帧差分、没有速度层/场/gate。400 步/1600 条下先打 40 目标；600 是后续门禁，不能保证。
