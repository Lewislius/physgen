# R20IT6.3（简版）：在 IT6.2 上做五个最小增强

日期：2026-11-22
定位：不引入 PVE/速度专家，不重写架构；只改 IT6.2 的五个关键点，目标是 PC 继续提升、SA/Joint 不回退、形变/伪影下降、细节保持，并在 600/HARD180 上超过 ProPhy。本文只做设计建议，不提交训练/评测。

---

## 0. 一句话

IT6.2 的问题是：语义通路注入新 value（VP026）、时间同格点（VP033）、过程损失秩受限、reasoning 非必要、执行仍改原生 FFN 输入。IT6.3 用五个小改动分别解决，不新增大的物理模块。

---

## 1. 改动总表

| # | 改动 | 解决 | 代码位置 | 预期 |
|---|---|---|---|---|
| 1 | 语义 value 注入 → routing-only 注意力偏置 | VP026 主体/构图替代 | `PhysicalExecution.semantic_update` | 保主体/场景；SA 不再被语义通路破坏 |
| 2 | 时间同格点 axial → 内容驱动全视频/局部 attention | VP033 移动部位失联、额外肢体 | `TemporalPhysicalContext` | 跨位置/跨时间关联；动作/形体更稳 |
| 3 | FFN 输入 operand → block 后 token-local 残差；浅层只 routing | 形变/伪影/细节被 FFN operand 改变 | `PhysicalExecution.forward` | 原生 FFN 完整保留；物理只加残差 |
| 4 | 过程损失补全秩直接项 + 时间排序 + 末态 | 过程不完成/顺序错/结果缺失 | `process_supervision.py` | PC/Joint 提升；过程完成度可测 |
| 5 | text-null 臂 → text-only 臂 + read 重建 + 可选推理 CFG | reasoning 14/16 不变 | `train.py`/`objectives.py`/`sampling.py` | 正确 reasoning 产生可测边际 |
| 6 | 相对时间 0–1 → 绝对 PTS + duration token | 运动速率过快/过程不完成 | `time_coordinates`/data | 速率/时长可控 |

---

## 2. 改动 1：语义 routing-only

### 现状

```python
q = 原请求词的原生 K
k, v = C 的 K, V
associated = Attn(q, k, v)
values = W_sem(associated)                 # 新 value
result = native_text_attention(Q_video, K_text, values)
```

这是向原生文本 attention 注入一套新 value；新 value 可以覆盖原生 caption，VP026 的两人被带状物替代。`semantic_value` 梯度 3.12/2.21/1.86 vs reader ~2e-4，说明训练实际在把语义通路当主执行器。

### IT6.3

删除 `semantic_value`、`associated` 的新 value 流。改为在原生文本 attention 的 logits 上加偏置：

```python
# read: 物理读取 (N_video × d)
# context: 原生文本 context (N_text × d)
B = (W_a(read) @ W_b(context).T) / sqrt(d)       # (N_video, N_text)
q = attention.norm_q(attention.q(native.norm3(post_self)))
k = attention.norm_k(attention.k(context))
A = softmax(q @ k.T / sqrt(d) + B)
h_text = A @ attention.v(context)                # 原生 V
result = F.linear(h_text, attention.o.weight, None)
```

- `W_a/W_b` 零初始化 → 初始严格原生。
- 只重分配原生文本值的注意力，**不能合成新主体/新场景**；VP026 在结构上不会重演。
- 请求中的主体/工具/背景仍决定可用值；物理 read 决定哪些词被更强地读到。
- 删除 10% text-null/reasoning-only 臂（它训练语义通路补场景，是 VP026 的直接原因）。

---

## 3. 改动 2：内容驱动时间 attention

### 现状

```python
# TemporalPhysicalContext
q,k,v = native self-attn on state
axial reshape -> (spatial, heads, time, dim)
attention across time at the SAME spatial position
```

同格点跨时间；人物大幅移动后，同一格点可能是背景/另一部位。VP033 的头颈/手臂不稳、异常跃起/蜷缩/跌落。

### IT6.3

删除 axial reshape，改为内容驱动的 attention：

```python
q = a.norm_q(a.q(features) + W_qr(read))
k = a.norm_k(a.k(features) + W_kr(read))
v = a.v(features)
q,k = rope_apply(q, grid, freqs), rope_apply(k, grid, freqs)
# 14/21 层：全视频 flash attention；其余 3 层：局部 5×5×5 窗口
temporal = flash_attention(q, k, v, k_lens=lengths, window_size=window)
```

- 全视频 attention 让任意 token 在任意时间/位置找到移动的身体部位；局部窗口控成本。
- 无轨迹、无框、无掩码、无 object slot；只是内容相似度。
- Q/K 由物理 read 条件化，所以时间上下文是“物理相关”的，不是重复原生 self-attn。
- 成本：2 层全视频 + 3 层局部；约原生 self-attn 的 2/30 + 局部，可接受。

---

## 4. 改动 3：block 后 token-local 残差

### 现状

```python
features = norm2(semantic)*(1+fc)+fs
operand = ffn_update(SiLU(condition(read)) * visual([features, local, temporal]))
result = semantic + native.ffn(features + operand) * fg
```

operand 改原生 FFN 输入，改变 FFN 的非线性响应，仍可全局改色/形体。

### IT6.3

```python
native_out = semantic + native.ffn(features) * fg       # 原生 FFN 完整保留
delta = W_o( SiLU(W_c read) * W_v([native_out, local, temporal]) )
result = native_out + alpha_l * delta                   # W_o 零初始化；alpha 可学习
```

- `W_o` 零初始化；`alpha_l` 初始 0.1；没有 `delta/RMS(delta)`（避免 1/epsilon 初始化）。
- 浅层 0/7：只做 routing-only，不加 delta（保布局）；中层 14/21：局部残差；深层 28：细节残差。
- 这是 progressive：语义路由在浅层，物理残差在中深层；不是所有层同构。
- 原生 attention/V/FFN/decoder 不改写；物理只加 token-local 残差。

---

## 5. 改动 4：过程损失补全秩/排序/末态

保留 IT6.2 的局部邻域 KL（2×2/4×4，±2 时间、3×3 空间），权重 0.10；增加：

```python
# 1) 全秩直接项：补 KL 的正交补盲区
L_direct = mean_i ||z_i - r_i||² / (Var(r_i) + eps)          # 权重 0.05

# 2) 时间排序：真实状态差决定 margin
L_rank = mean_{i,k} relu(
    ||z_i - r_i||² - ||z_i - r_{i+k}||² + m * ||r_i - r_{i+k}||²
)                                                             # k=±2,±4; m=0.2; 权重 0.05

# 3) 末态锚定
L_final = mean_cells ||z_T - r_T||² / (Var(r_T) + eps)       # 权重 0.10
```

- 真实状态相同 → margin=0，不强制静止/周期视频产生假运动。
- 不做帧差分、RGB、轨迹；只做同索引/邻域 latent 状态距离。
- 区域权重 = 真实局部方差（变化大的区域权重高），不是定位 mask。
- 每项单独消融；不盲目堆 mean/energy。

---

## 6. 改动 5：reasoning 边际

### 现状

85% joint / 10% text-null reasoning-only / 5% joint-null。text-null 臂训练 `semantic_value` 补场景；正常时它替代构图。reasoning_swap 14/16 不变。

### IT6.3

训练臂改为：

- 85% joint：text + reasoning；
- 10% text-only：text 全，reasoning 空；
- 5% joint-null：text + reasoning 都空（原 CFG 无条件臂）。

text-only 臂训练“没有 reasoning 时的生成”，不要求任何模块补全场景；joint − text-only 的差就是 reasoning 的边际。

**read 重建**：

```python
L_recon = ||D(read) - Pool(reasoning_words)||²      # 权重 0.02，训练期
```

保证实际执行的 read 携带 reasoning；不是蒸馏/对比/错误条件 margin。

**可选推理 CFG**：

```python
v = v_text + s_text * (v_joint - v_text) + s_phys * (v_joint - v_text_only)
```

`s_phys` 在 16/40 上扫描；如果 reasoning 有效，s_phys>0 应提升 PC/过程；如果无效，s_phys 应接近 0。若不想加第三路，至少用 text-only 臂 + read 重建训练边际，推理仍用 joint。

---

## 7. 改动 6：绝对 PTS + duration

### 现状

`time_coordinates` 用 `linspace(0,1,t)`，不知道 2.67s/3.375s/5.06s。

### IT6.3

```python
# pts: 源 PTS 秒数，shape (t,)
phase = pts / 5.0                         # 参考 5s，或可学习参考
# 另加 duration token: 3.375s/5.0625s
```

- 训练用源 PTS；推理用目标时长（24fps 3.375s，16fps 5.0625s）。
- 可选 TRE：同一批 1600 源视频重编码 3.375s/5.06s 片段（78.4% ≥5s），不新增 Qwen；需授权。
- 这直接解决“运动速率过快/过程不完成”的条件原因。

---

## 8. 细节保持/提升

IT6.3 不新增 detail 大模块，先做三件事：

1. **不改原生 FFN/attention/V/decoder**：物理只在 block 后加残差；细节不再被 operand 改变。
2. **routing-only 语义**：Qwen 的材质/纹理/细节词可以更强地读原生 caption 值，而不是被新 value 覆盖。
3. **base LoRA 400 vs 800 对照**：如果 800 步在 40/60 上细节更好且不过拟合，目标版本用 800；否则保持 400。 
4. 如果仍不足，再评估 **latent detail head**（3D conv 在 48 通道 latent 上，tail loss 监督），作为单独消融，不混入主改动。

---

## 9. 为什么这版比 IT6.2 更可能提升 PC/Joint 且不伤画质

| 问题 | IT6.2 | IT6.3 |
|---|---|---|
| 语义替代构图 | 新 value 流 | routing-only，不能替换主体 |
| 时间同格点 | axial same position | 内容驱动全视频/局部，跨位置关联 |
| 形变/伪影 | FFN operand 改原生响应 | block 后残差；原生 FFN 完整 |
| 过程秩受限 | 局部 KL | KL + 全秩 + 排序 + 末态 |
| reasoning 无效 | text-null 臂 | text-only 边际 + read 重建 + 可选 CFG |
| 速率 | 相对 0–1 | 绝对 PTS + duration |
| 细节 | operand 可能抹平 | 原生路径保留 + routing 语义 |

PC 的提升来自：内容时间关联（接触/碰撞）、全秩/排序/末态（过程/结果）、reasoning 边际（正确物理）。SA/Joint 的提升来自：routing 保主体 + 过程完成 + reasoning。画质/细节的提升来自：不改原生 FFN/attention/V。

---

## 10. 苏格拉底复核（8 轮）

**R1：routing-only 语义会不会太弱，SA 提不上去？**
先验证 VP026 保主体；SA 的提升来自“正确 caption 词被更强读到”+ Qwen 材质词进入原生文本。若 SA 不够，把语义内容放进物理 read/残差，而不是原生文本 V。

**R2：内容时间 attention 会不会太贵？**
2 层全视频 + 3 层 5×5×5；全视频 flash attention 在 8190 token 上可行，成本约原生 self-attn 的 2/30。需全尺寸 check。

**R3：block 后残差会不会太弱，改不动运动？**
残差在中深层 14/21/28，且 PVE 不需要；它进入下一层 block 的输入，能逐步偏置轨迹。若太弱，增大 alpha/站点，不加 gate。

**R4：全秩/排序/末态会不会和 FM 重复？**
L_direct 与 FM 有重叠，但它在局部 cell、同索引、归一化方差上，补 KL 的正交补；用小权重并消融。L_rank/L_final 是 FM 没有的时间/结果约束。

**R5：text-only 臂会不会让模型忽略 reasoning？**
它训练“无 reasoning”的边际，不训练补场景；joint 仍需生成，read 重建迫使 read 携带 reasoning。若 reasoning_swap 仍无差异，再加推理 CFG。

**R6：绝对 PTS 会不会和训练/评测 fps 冲突？**
训练用源 PTS；推理用目标时长 token。24fps/16fps 的时长不同，duration 条件化；TRE 可选。

**R7：细节怎么保证不是被物理残差抹平？**
残差在 block 后、token-local；FM/tail 惩罚细节损失；routing 语义让 Qwen 材质词进入原生文本。若仍不足，再加 detail head。

**R8：怎么保证 600 超过 ProPhy？**
600/HARD180 主门禁 + 分层 category/action + 3 seeds + 过程检查 + quality-aware；40/60/16 只做归因。

---

## 11. 门禁

### Gate 1（400 步 + 40/16）

- normal vs off：PC ≥ +0.15；SA 不低于 off。
- reasoning_swapped：normal 至少一项 ≥ +0.10，≥60% 配对不降；否则 reasoning 未生效。
- VP026：人物保留；normal SA ≥ semantic_off SA。
- VP033：形体/动作改善；额外肢体计数下降。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；细节不差于原生。

### Gate 2（600/HARD180）

| 指标 | ProPhy-Wan | IT6.3 目标 |
|---|---:|---:|
| ALL600 SA | 32.0% | >32.0% |
| ALL600 PC | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时 PC_valid/Joint_valid、category/action、5 分制均值、配对 CI。

### Gate 3（归因/画质/细节）

- 消融：routing_off、temporal_full_off、temporal_local_off、residual_off、direct_off、rank_off、final_off、text_only_arm、reasoning CFG 0/0.5/1.0、400/800。
- 3 seeds；60 例过程检查表；VBench aesthetic/sharpness；额外肢体/主体消失/色块统计。

---

## 12. 当前状态

- IT6/IT6.2 已完成并保留；没有 600/HARD180；此前用户指示暂不提交新版本。
- 本文是简版设计建议，不提交训练/评测。
- 建议顺序：先做 1/3/5（语义 routing、block 后残差、text-only 臂）的小样本验证；再做 2（内容时间）；再做 4/6（过程/时长）；最后 600 门禁。不要一次改六个变量。

---

## 13. 一句话

不引入 PVE。IT6.3 在 IT6.2 上改五个点：**语义 routing-only、内容时间 attention、block 后 token-local 残差、全秩/排序/末态过程、text-only 边际 + read 重建**；再加绝对 PTS/duration。物理继续增强，画质/细节不再被物理写入牺牲，才有机会在 600/HARD180 上全面超过 ProPhy。
