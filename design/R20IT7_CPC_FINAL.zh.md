# R20IT7 / CPC：因果物理控制（终版设计）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据；只改架构、损失、推理。
目标：40 例 PC≥3.85、SA≥3.25；实际生成无过度形变/瞬移/跳变/破碎；600/HARD 作为后续门禁。

---

## 0. 一句话

**不要再让物理模块写原生特征。** 原生 Wan 负责外观、细节、人体先验；物理分支只做两件事：
1. 从 reasoning/relations + 当前视频内容产生一个逐 token 的**因果物理状态**；
2. 用这个状态输出一个 **48 通道 velocity 修正 Δv**，加在 base velocity 上。

外加一条推理时 **reasoning-marginal CFG**，把“正确 reasoning vs 无 reasoning”的差放大。没有 detail head、没有 σ 调度、没有全视频特征写入、没有第二 reader、没有 FFN operand。

---

## 1. 本质问题与设计原则

| 本质问题 | 现有失败 | CPC 原则 |
|---|---|---|
| 物理与外观共用特征流 | IT3 V 写、IT5 全局、IT6/6.2/6.3 FFN operand → 色块/形变/瞬移 | 物理只在 velocity 层加 Δv；原生特征/attention/FFN/decoder 不改 |
| reasoning 冗余 | normal 不优于 off/wrong；14/16 不变 | state encoder 以 reasoning/relations 为主；reasoning-marginal CFG 放大 |
| 无因果状态 | 过程不完成、顺序错、结果缺失 | 逐 token state + 内容关联时间 + 真实状态排序 |
| 细节被物理写入损伤 | detail head 伪影/破碎；平色/模糊 | base 路径完整保留；tail/细节由原生承担；不在输出端卷积改 velocity |
| 运动发急/跳变 | σ 调度/全视频特征混合 | 无 σ 调度；state 空间全视频只影响 Δv，不影响外观特征 |

---

## 2. 架构总览

```
Qwen reasoning + relations + request
        ↓
   SourceMemory（逐词 C）+ relation tokens + scene
        ↓
当前 video features h（选定层）+ local 5×5×5 + PTS/duration
        ↓
Physical State Encoder (PSE)
  - 逐 token state s_i
  - 局部 5×5×5 内容 attention
  - 低分辨率全局 state attention（只用于 state，不写特征）
        ↓
Physical Control Head (PCH)
  Δv_i = W_out( SiLU(W_c [s_i; read_i; local_i]) )   # 3072→48
        ↓
v = v_native + α · Δv
        ↓
原生 Wan sampling（无特征写入）
```

- base：Wan2.2-TI2V-5B + video LoRA（外观/细节）。
- 物理分支不进入 `native.ffn`、不改 `V`、不改 `self_attn`、不改 `cross_attn`、不改 decoder。
- 唯一接口是 `v_native + α·Δv`。

---

## 3. 模块 1：SourceMemory + relation tokens（沿用 IT6/IT6.3）

- 逐词 C：`C_j = N_j + W_update LN(H_j + Attn(H_j, Q_enhanced))`；长度=词数，不做 256 槽。
- relation tokens：Qwen reasoning 的 3–4 条 relation，对每条做 attention pooling，得到 3–4 个 3072-d token；加 relation index + 软时间 embedding。
- scene token：原请求词 cross-attention 得到；保主体/场景。
- 这些 token 只进入 PSE，不注入原生文本 V；不做 semantic_value。

**为什么**：逐词 C 保留来源身份；relation tokens 给过程结构；scene 保主体。没有 256 槽塌缩，没有 value 注入替代构图。

---

## 4. 模块 2：Physical State Encoder（PSE）

### 4.1 逐 token state

对每个视频 token i：

```python
read_i = CrossAttn( W_q(LN(h_i)+p(t_i)), C )          # 读逐词 C
s_i    = LN( W_s [ read_i ; h_i ; local_i ; relation_gate_i ] )
```

- `local_i`：3×3×3 depthwise 局部上下文（现有 LocalContext）。
- `relation_gate_i`：relation tokens 对当前位置的 soft attention 输出（不是硬阶段）。
- `s_i` 全宽 3072；不是 object slot，不是 mask；每个 token 一个状态。

### 4.2 局部内容时间关联

在 PSE 内，对 state 做局部 5×5×5 内容 attention（不是原生特征 attention）：

```python
q = W_qs s_i + p(t_i)
k = W_ks s_j + p(t_j)      # j ∈ 5×5×5 邻域
v = W_vs s_j
s_i = s_i + LocalAttn(q,k,v)
```

- 与 IT6.3 的 `local_attention_3d` 相同，但作用在 state 上，不是原生 features；不写回外观。
- 覆盖手/工具/球/落地点；不做全视频特征混合。

### 4.3 低分辨率全局 state attention（解决大幅运动）

- 把 state 下采样到约 11×8×13（1144 token），做 1–2 层全视频 attention；再上采样回 21×15×26。
- **只在 state 空间做，只影响 Δv**；不改外观特征，因此不会产生 IT6.3 的“背景半透明/网纹混合”。
- 目的：人物大幅移动后，state 仍能在其他位置/时间找到同一身体部位；解决 VP033。
- 成本：1144 token 的 1–2 层 attention，远小于 8190 全视频；可接受。

### 4.4 为什么不是全帧池化 CSF

IT6.3 设计复核拒绝“整帧池化→causal attention→广播”，因为会混合对象/背景。CPC 的 state 是**逐 token**的，局部 5×5×5 + 低分辨率全局只在 state 空间聚合；不是把整帧均值广播回去。

---

## 5. 模块 3：Physical Control Head（PCH）

```python
u_i = SiLU( W_c s_i ) * W_v( [h_i ; local_i ; read_i] )
Δv_i = W_out( u_i )            # W_out: 3072 → 48
v = v_native + α * Δv
```

- `W_out` 零初始化；`α` 可学习，初始 0.1。
- 48 是 VAE latent 通道，是模型输出空间，不是 3072 路径的低维瓶颈。
- 没有 gate、没有 clamp、没有 per-token RMS 除法。
- base 的 v_native 完整保留；物理只改速度。

**为什么能解决形变/瞬移/跳变**：
- 形变/跳变的主因是物理模块改原生特征/FFN/attention；PCH 不改特征，只改速度，base 的 motion prior/人体先验不被破坏。
- 速度修正是逐 token 的，但仍然通过 base 的 attention/decoder；不会把外观特征混入背景。
- 如果 Δv 过大导致错误，FM/tail 直接惩罚；没有 gate 保护，靠数据驱动。

---

## 6. 因果状态监督（CSO）：真实状态排序，不是帧差分

### 6.1 局部状态 KL（沿用）

- 对预测 clean latent 的 4×4 cell，±2 帧、3×3 空间邻域，做真实状态分布 KL；权重 0.05–0.10。

### 6.2 状态排序（新增，不是 final-state/order loss）

```python
L_rank = relu(
    d(s_t, r_t) - d(s_t, r_{t±k}) + m * d(r_t, r_{t±k})
)
k = 2,4; m = 0.2
```

- `s_t` 是 PSE 的状态；`r_t` 是真实 latent 状态（patch/region 池化）。
- 真实状态相同 → margin=0，静止/周期不罚；
- 不是帧差分（比较预测状态与真实状态的相对距离），不是 final-state（不用末帧），不是 wrong-condition margin。
- 目的：让状态知道“当前处于过程的哪一段”，而不是只匹配局部分布。

### 6.3 可选：relation 顺序软监督

- 不硬绑“relation 1=初态”；用 relation token 的软 attention 与状态排序共同学习；
- 如果排序已经有效，不加额外损失。

---

## 7. 推理：reasoning-marginal CFG（让 reasoning 真正生效）

### 训练臂
- 85% joint：text + reasoning；
- 10% text-only：text 全，reasoning 空；
- 5% joint-null：都空。
- 删除 text-null/reasoning-only 臂（它训练语义通路补场景）。

### 推理
```
v = v_joint + s_phys * (v_joint - v_text_only)
```
- `v_text_only` 是同一 checkpoint、text 全、reasoning 空的前向；
- `s_phys` 在 16/40 扫描 0/0.25/0.5/1.0；
- 这是条件生成，不是 wrong-condition margin；放大的是“reasoning 的边际”。
- 如果 s_phys 有效，说明 PSE/PCH 真的用了 reasoning；如果无效，说明物理分支没用到 reasoning，设计失败。

**验收**：
- reasoning_swap：Δv 和输出应显著变化；
- 正常 vs 无 reasoning：PC/过程应有可测差异；
- 如果 14/16 仍不变，淘汰，不要加更多模块。

---

## 8. 训练

- 1600 条、400 步、85/10/5、batch4；
- 阶段 A 1–200：PSE + PCH + CSO；base 冻结；
- 阶段 B 201–400：+ video LoRA rank32；
- 损失：
  ```
  0.8 FM + 0.2 tail
  + ramp32 * 0.05 * 4σ(1−σ) * L_state_local
  + 0.05 * L_rank
  ```
- 不加 detail head、σ 调度、第二 reader、FFN operand、全视频特征写入；
- 参数约 450–550M：SourceMemory 282M + PSE 120–150M + PCH ~30M + LoRA 57M；
- 峰值预计 30–35 GiB；400 步 1 epoch；小模块可收敛。

---

## 9. 为什么 CPC 能触及本质

| 你的问题 | CPC 机制 |
|---|---|
| reasoning 无效（vs 无关 reasoning） | PSE 以 reasoning/relations 为主产生 state；PCH 用 state 改速度；reasoning CFG 放大边际；reasoning_swap 必须改变 Δv |
| PC 上限不够 | 速度层修正能改轨迹/接触/落地，不受原生特征非线性响应限制；状态排序约束过程 |
| 过程顺序/完成度 | 逐 token state + 局部/全局内容关联 + 状态排序；不是全局分布匹配 |
| 过度形变/瞬移/跳变 | 不改原生 attention/FFN/V；base motion prior 完整；物理只改速度 |
| 伪影/破碎/半透明混合 | 无 detail head/全视频特征写入/第二 reader；state 空间的全视频不碰外观 |
| 细节粒度 | base 路径完整保留；tail/decoder 不受物理写入；细节不因物理分支受损 |
| 画质 | 没有输出卷积改 velocity；没有 σ 调度；没有 FFN operand |

---

## 10. 参数/成本

| 模块 | 参数 |
|---|---:|
| SourceMemory（逐词 C） | 282M |
| PSE（state + local + low-res global） | 120–150M |
| PCH（3072→48） | ~30M |
| video LoRA rank32 | 57M |
| 合计 | ~490–520M |

- 比 IT6.3 1.17B 少一半以上；400 步可训练。
- 低分辨率全局 state attention 只在 1144 token 上，成本低。
- 推理额外开销：PSE/PCH 每步一次；预计 +15–25%。

---

## 11. 门禁

### Gate 1（400 步 + 40/16）
- reasoning_swap：Δv/输出显著变化；正常 vs 无 reasoning PC/过程有可测差异；否则失败。
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体计数不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；至少净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
| 指标 | ProPhy-Wan | CPC 目标 |
|---|---:|---:|
| ALL600 SA | 32.0% | >32.0% |
| ALL600 PC | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时 PC_valid/Joint_valid（未崩坏）、category/action、3 seeds。

### Gate 3
- 消融：no_PSE、no_global_state、no_local_state、no_rank、no_CFG、s_phys 0/0.5/1.0、PCH alpha 0.05/0.1/0.2。
- 不通过就按门禁迭代，不加 gate/clamp。

---

## 12. 苏格拉底复核（10 轮）

**R1：为什么不是 PVE？**
PVE 是大 U-Net/全视频专家，太重。CPC 只复用逐词 C/read/local，加一个小 state + 3072→48 控制头；没有新生成模型，没有全视频特征写入。

**R2：为什么速度层能改物理，而不是只改外观？**
Δv 直接改去噪轨迹，能改接触/落地/形变；base 的 appearance 不变。FM/tail/状态排序训练它。

**R3：为什么 state 不是 object slot？**
state 是逐 token 的；没有物体类别、没有 mask、没有轨迹；内容关联只是 attention。

**R4：为什么状态排序不是帧差分/final-state？**
比较预测状态与真实状态的相对距离，不预测帧差；不用末帧；真实相同状态 margin=0。

**R5：为什么 reasoning CFG 不是 wrong-condition margin？**
text-only 是同一输入的“无 reasoning”边际，不是错误 reasoning；CFG 放大的是正确条件的边际，训练不用错误条件。

**R6：为什么不会再有半透明/网纹混合？**
IT6.3 的全视频在原生特征上；CPC 的低分辨率全局只在 state 空间，最终只改 48 通道速度，不改外观特征。

**R7：为什么不会有过度的额外肢体？**
物理不改 attention/FFN/人体先验；base 的 motion prior 完整。额外肢体若来自 base 本身，需要数据/更强 backbone，架构不能全修，但不会放大。

**R8：细节怎么保证？**
base 路径完整；没有 detail head/输出卷积；tail 保留。400/1600 下“不损伤”可保证，“提升”需要数据/refiner，不能保证。

**R9：400 步能收敛吗？**
PSE/PCH/CSO 是小模块；400 步 1 epoch 可学；如果 Gate 1 显示没学到，减模块/减 state 层，而不是加步数（固定 400）。

**R10：600 能超过 ProPhy 吗？**
CPC 把上限从“特征适配”抬到“速度控制 + 因果状态 + reasoning 边际”；但 400/1600 下 600>65/32/26.5 没有保证。40 达标后跑 600；如果不够，需要数据/训练/更强先验。不要用 40 宣布 SOTA。

---

## 13. 诚实边界

- 400/1600/不改数据：40 目标可打；600 全面超过 ProPhy 没有可信保证。
- 细节“提升”：CPC 保证不损伤；要提升需 base LoRA 更多步/更多数据/refiner。
- 基座自身的人体/快速运动伪影：CPC 不放大，但不能全修。
- PC 评估器失真：VP019 SA2/PC5；必须 quality-aware + 过程检查表。
- 如果 Gate 1 的 reasoning_swap 仍无差异，说明 PSE/PCH 没用到 reasoning；淘汰，不要加更多模块。

---

## 14. 结论

**CPC 是终版设计**：外观/物理在速度层分离；物理有逐 token 因果状态；reasoning 通过 state + marginal CFG 进入执行；base 的 attention/FFN/V/decoder 完全不被物理写入。它直接针对形变/瞬移/跳变/伪影/细节损伤的根因（物理写特征），也直接针对 reasoning 无效（state 必须用 reasoning，CFG 放大边际）。400 步/1600 条下，40 目标可逐例打；600 是后续门禁，不能保证。
