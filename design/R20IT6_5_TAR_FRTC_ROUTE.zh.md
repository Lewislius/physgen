# R20IT6.5 / TAR-FRTC-Route：不写视频特征的 reasoning 物理路径（修正版）

日期：2026-11-23
范围：对 R20IT6.4 的失败做代码级归因，并给出修正设计。
约束：400 步、现有 1600 条、已有 Qwen reasoning 缓存、原生训练条件（不加 4 arm / caption-drop / FM margin）；不新增 Qwen 预处理。
禁止：event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB 损失、帧差分、速度层、场、gate/clamp、detail head、σ 调度、全视频特征、第二 reader。

---

## 0. 一句话结论

IT6.4 的失败不是“reasoning 不够强”，而是**物理分支把原始值直接加进视频 residual**：`x = x + reason + physical`，在 0/7/14/21/28 五个站点、没有 reference 相减、没有 read_norm/read_matching、没有零均值约束。红色偏色、SA 下降、normal 打不过 swapped/off/local_off 都是这个写入路径造成的。
更严重的是：**IT6 的 block-difference 在 16 例配对上同样被 off/swapped 打败**（normal 2.9375/3.8125/2，off 3.1875/3.875/4，swapped 3.0625/4.0/3）。所以“回到 IT6”也不够——只要物理分支还写视频特征，它就仍然是一个由 FM 目标自由忽略的扰动。
修正方向：**删除所有视频特征写入；把完整 reasoning 词序列放回原生 text context（FRTC），物理读取只产生一个零均值 text-attention route bias（TAR-Route），V 仍是原生 text V。** 这样物理路径只能通过原生文本注意力影响生成，不可能再造成全局偏色/主体消失；同时它仍能被 `normal vs swapped / route_off / reasoning_off / off` 四组消融检验。

---

## 1. IT6.4 的代码级归因

### 1.1 实际执行路径

`physical_content/architecture.py`：

```python
values = native_block_states(native, x, modulation, lengths, grid, freqs, context)
x, semantic, features = values
delta, norms = physical[depth](x, semantic, features, grid, freqs, memory, times, mode=mode)
x = x + delta
```

`physical_content/grounded_physics.py`：

```python
local = self.local(semantic, grid)
encoding = time_encoding(semantic, grid, times)
read = self.reader(semantic, local, memory, encoding, time_enabled=...)
reason = self.reasoning_output(read)          # 零初始化，但训练后非零
physical = self.output(F.silu(self.condition(read)) *
                       F.gelu(self.visual(torch.cat((native_out, context, local), -1))))
return reason + physical
```

`native_block_states` 已经完整执行了原生 self-attn → text cross-attn → FFN；`delta` 是在**整个 block 之后**直接加回 residual 的原始向量。它绕过了原生 FFN 的非线性、原生 cross-attn 的 V、以及后续 block 的归一化入口。

### 1.2 为什么会出现“整体偏红”

- `reason = Oreason(read)`，`Oreason` 虽然零初始化，但**零初始化只保证 step 0 为零，不保证训练后零均值**。
- `read` 是所有视频 token 对同一份 reasoning C 的 attention 输出；C 的公共分量会被 `Oreason` 映射成一个对所有 token 近似相同的常量。
- 该常量在 0/7 两个早期层直接加到 residual 上；早期层的全局常量经过 VAE decoder 就是全局色偏（偏红）。
- `physical` 同样是原始值相加，且 `visual` 的输入含 `native_out/context/local` 的均值，也会学出全局分量。
- 这不是“红色是数据问题”；`off`（完全不走物理分支）不产生这个常量，`reasoning_output_off` 把 `reason` 置零后 SA 立刻回升到 3.1875，说明 `reason` 是主要来源。

### 1.3 为什么 SA 掉得最多

- 0/7 是布局/主体/颜色形成层；在这些层直接加一个 3072-d 原始向量，等于在原生 block 输出上叠加一个未归一化的条件偏置。
- `reason` 和 `physical` 都没有 reference 相减；它们的尺度不受原生 block 输出尺度约束。
- `local` 在 14/21/28 又被 `physical` 作为原始残差加入；`local_execution_off` 的 PC 反而更高（3.9375 vs 3.875），说明局部残差也是净伤害。
- 结果：IT6.4 40 例 SA 2.975（IT6 3.125、IT3 3.075），60 例 SA 2.883（IT3 2.983）；SA 的下降与“早期直接写入 + 局部原始残差”一致。

### 1.4 为什么 normal 打不过 swapped

这是最关键、也最不能被接受的消融：

| 40 例 16 例配对 | SA | PC | Joint |
|---|---:|---:|---:|
| IT6.4 normal | 3.125 | 3.875 | 3 |
| IT6.4 reasoning_swapped | 3.1875 | 3.9375 | 5 |
| IT6.4 local_execution_off | 3.125 | 3.9375 | 3 |
| IT6.4 reasoning_output_off | 3.1875 | 3.875 | 4 |
| IT6.4 off | 3.125 | 3.75 | 4 |

- 正确 reasoning 是**全表最差**：SA/PC/Joint 都低于 swapped，Joint 低于 off。
- 原因不是“正确 reasoning 有害”，而是 **reader 没有语义选择性**：`ReasoningAttention` 直接 `o(attended)`，没有 `read_norm`，没有 IT6 的 `read_matching`；`reason` 是 read 的线性映射。模型没有学会“正确 C → 更好物理”，只学会了“read 的统计量 → 一个 delta”。
- swapped reasoning 来自另一条样本，其 C 的均值/能量/词数统计与训练分布更接近平均，产生的 delta 反而更小、更无害；正确 C 的统计量更“偏”，delta 更伤。这就是 swapped 更好的直接解释。
- 同一个问题在 IT6 就存在：IT6 normal16 2.9375/3.8125/2，off 3.1875/3.875/4，swapped 3.0625/4.0/3。IT6 的 block-difference 只是把伤害从“红色/大崩坏”降到“轻微负收益”，没有解决“分支可被忽略”。

### 1.5 为什么 local_execution_off / reasoning_output_off / off 更好

- `local_execution_off`：去掉 14/21/28 的原始局部残差，PC 从 3.875 → 3.9375；局部残差在接触区域引入未归一化扰动。
- `reasoning_output_off`：去掉 `reason`，SA 从 3.125 → 3.1875、Joint 3 → 4；`reason` 是 SA/Joint 的主要伤害源。
- `off`：完全不走物理分支，SA 3.125（与 normal 相同）、PC 3.75（低于 normal）、Joint 4（高于 normal）。物理分支对 PC 有 +0.125 的表面收益，但对 SA/Joint 是负收益；而 swapped 把 PC 也做到 3.9375，说明这点 PC 收益不是“正确 reasoning”带来的。
- 这组消融的结论只能是一个：**当前物理分支是一个泛化的扰动，不是物理条件。**

### 1.6 其他因素

- `process_weight=0.1` + ordered-pair KL + Gram relation loss：比 IT6 的 0.03 local state KL 重得多；Gram 是对称关系，ordered-pair 是顺序约束，二者都不是“让 reasoning 被使用”的机制，反而在 60 例上把 SA/PC/Joint 拉低（2.883/3.767/10，低于 IT3 2.983/3.833/12）。删除。
- 2400 unique / 600 steps：与 IT3/IT6 的 1600/400 不同协议；60 例下降不能全归因于数据，但也没有带来任何收益。回到 1600/400。
- 95% joint / 5% text-only：用户已明确不要 4 arm；这个 text-only 臂也没有提供 guidance 收益，删除。
- VP019 SA2/PC5：PC 评估器用通用 “Does this video adhere to the physical laws?”、不带 caption；塌缩/抽象视频也能拿 5。PC5 不代表“标枪落地”发生。必须用 SA + 过程检查表联合判断，不能只看 PC。

---

## 2. 结构结论（必须先承认）

1. **任何“物理分支写视频特征”的设计，在当前约束下都无法通过你自己的消融。** IT3 的 V 写、IT5 的全局写、IT6 的 block-difference、IT6.4 的 direct write，全部出现 normal ≤ off/swapped 或画质损伤。
2. 原因是训练信号：只有 FM/tail 时，base+caption 已经能解释数据；一个零初始化/低秩的旁路分支没有压力必须被使用。FM 梯度会把它学成一个小的泛化扰动；正确 reasoning 与 swapped reasoning 的差别不会被选择。要强制使用，只有三条路：FM 差值 margin（你已否决，且 FM 方差大）、4 arm/caption-drop（你已否决）、或把 reasoning 变成**原生条件本身**（不是旁路）。
3. 因此修正不能是“再换一个写视频特征的模块”；必须是**把 reasoning 放回原生 text 条件**，让物理路径只作用于 text attention，不写视频特征。这样：
   - 不可能再出现全局偏色/主体消失/局部残差；
   - 原生 V/FFN/decoder 完整，SA/细节不被物理模块损伤；
   - reasoning 词在原生 cross-attn 的 V 里，不是零初始化旁路，模型不能在结构上“把它乘零”；
   - 仍可用 swapped/route_off/reasoning_off/off 做严格消融。

---

## 3. 修正设计：TAR-FRTC-Route

### 3.1 总体结构

```
caption T5 ─┐
            ├─ type_emb ─→ 原生 text context（caption + 完整 reasoning 词）
reasoning T5┘                         │
                                      ▼
video tokens ─→ 原生 self-attn ─→ 原生 cross-attn（V = 原生 text V）
                                      ▲
                    TAR read（C 全词 + local + time）→ 零均值 route bias
                                      │
                                      └─ 只改 cross-attn logits，不写视频特征
```

- **没有** `x = x + delta`；
- **没有** `reason` 直接写视频；
- **没有** local interaction / block 后残差；
- **没有** 新 process loss / Gram / ordered pair；
- 只有原生 block 内部的 text cross-attn 被 route bias 调制。

### 3.2 FRTC：完整 reasoning 词进入原生 text context

```python
caption_ctx   = native_text_context(wan, caption)        # (1, L_c, 3072)
reasoning_ctx = cached_native_reasoning_words            # (1, L_r, 3072)，已有缓存
type_emb      = nn.Embedding(2, 3072)                    # caption / reasoning
context = cat([caption_ctx + type_emb(0),
               reasoning_ctx + type_emb(1)], dim=1)
```

- 完整 reasoning 的 Wan 原生 T5 词序列；不池化、不 summary、不 event token、不 4/N。
- caption token 全部保留；reasoning 是追加的 keys/values，不是替换、不是新 value 流。
- `type_emb` 只有 2 类，不是 token family；初始化 0。
- 长度：训练 caption 中位 145 词 + reasoning 中位 58 词 ≈ 203；`wan.text_len=512` 足够。超长时只截断 reasoning 尾部，不改 caption、不新增 Qwen 预处理。
- 这是原生训练条件：所有样本都是 caption+reasoning，没有 4 arm、没有 caption-drop、没有 text-only 训练臂。

### 3.3 TAR read：全词 C + 局部 + 时间

沿用 IT6 的逐词 C（源词增强，不是 256 槽）：

```python
# C: (1, L_r, 3072)，每个 reasoning 词一个向量；无 summary / 无 slot
local   = LocalContext(semantic)                 # 3×3×3 depthwise conv
enc     = time_encoding(semantic, grid, times)   # 实际 PTS，非 diffusion sigma
q       = W_q(norm3(semantic)) + W_ql(local) + W_qt(norm3(semantic) * enc)
read    = read_norm(W_o(attention(q, W_k(C), W_v(C))))
```

- `W_ql`、`W_qt` 零初始化；`read_norm` 是 LayerNorm（IT6 有，IT6.4 删掉了）。
- `read` 只用于 route bias，不进入视频 residual。
- 时间编码来自真实视频 PTS（`video_times`），不是 diffusion σ；这是软时间对齐，不硬绑阶段、不伪造进度。

### 3.4 Route bias：只改原生 text attention 的 logits

在 0/7/14/21 四层（不碰 28，保护末端细节）：

```python
# 原生 cross-attn 的 Q/K/V 不变；V 仍是原生 caption+reasoning 的 V
B = (W_a(read) @ (W_b(context)).T) / sqrt(head_dim)
B = B - B.mean(dim=-1, keepdim=True)             # 零均值：只重分配，不加全局常量
attn = softmax(QK^T / sqrt(head_dim) + B)
h_text = attn @ V_native
```

- `W_a` 零初始化；`W_b` 复制对应层原生 text K（可训练）；`W_a/W_b` 都是普通线性层，不是 gate/clamp。
- `B` 在 context 维度去均值：这是**去掉一个退化方向（全局常量）**，不是防御性 gate；它保证 route 不能通过“给所有 context token 加同一个 bias”改变整体强度，只能重分配注意力。
- `V_native` 是原生 text V（caption + reasoning 词的 T5 投影）；没有 semantic_value、没有新 value 流、没有 V 写视频。
- reasoning 的物理/过程信息在 V 里；route 只决定“当前视频 token/时刻该更关注哪些 reasoning/caption 词”。不是替代主体，不是注入新内容。
- 0/7/14/21 四层；28 层不加 route，减少对细节/纹理的扰动。

### 3.5 原生 block 的其他部分完全不动

- self-attn、FFN、modulation、V、decoder、head：原样；
- 只在 4 层的 cross-attn logits 上加 B；
- 没有 `x = x + delta`；
- 没有 local interaction、detail head、σ 调度、全视频特征、第二 reader。

---

## 4. 训练与损失

```
L = 0.8 FM + 0.2 tail + 0.03 * L_state_local（可选，沿用 IT6）
```

- `L_state_local`：IT6 的 4×4 cell、±2 帧、3×3 空间真实状态 KL；是局部物理分布监督，不是新模块。
- 不加 Gram、ordered-pair、final-state、endpoint、FM margin、DMPM、event/order token。
- 不加 read_matching（IT6 的 0.0005 cosine 项也去掉；route 由 FM 直接训练；若后续证据表明 read 不稳定，再加回作为消融，不作为核心）。
- 400 步；阶段 A 1–128（type_emb + C/read + route）；阶段 B 129–400（+LoRA）；与 IT6 的 interface 128 对齐。
- 1600 条；无 condition probabilities；所有样本 joint；`physical_present` 仅在数据缺 relation 时自然为 false。
- 推理：单次前向，normal；无 reasoning guidance、无 text-only 负条件、无 s_phys 扫描。

### 参数

| 模块 | 参数 |
|---|---:|
| type_emb (2×3072) | <1M |
| 逐词 C（源词增强，IT6.4 版） | ~282M |
| TAR reader（4 层） | ~40M |
| Route bias W_a/W_b（4 层） | ~88M |
| video LoRA rank32 | 57M |
| 合计 | ~470M |

单卡 RTX6000 可跑；远小于 IT6.3 的 1.17B，也小于 IT6.4 的 980M。

---

## 5. 消融与门禁（这是设计的一部分，不是事后解释）

### 5.1 必须同时跑的 5 个条件（40 例，同 checkpoint、同 prompt/noise、CFG5）

| 条件 | 含义 | 预期 |
|---|---|---|
| normal | caption + reasoning context + route | 基准 |
| reasoning_swapped | 换成另一条样本的 reasoning 词 | normal 在 SA/PC/Joint 上 ≥ swapped；否则 reasoning 没被语义使用 |
| route_off | context 不变，B=0 | normal ≥ route_off；否则 route 无效，删掉 |
| reasoning_off | 只 caption context，route 关闭 | normal ≥ reasoning_off；否则 FRTC 无效 |
| off | base，原生气道，无 reasoning/route | normal ≥ off；否则 text 路径本身有害 |

### 5.2 画质/过程硬门禁

- 60 例抽帧：0 灾难、0 主体消失、0 大色块、0 半透明/网纹混合、额外肢体不增加；整体偏色检查（与 off 对照，色相直方图 + 人眼）。
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善；VP019 必须同时看 SA 与是否真的完成投掷，不能只看 PC。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。
- 60：SA≥3.05、PC≥3.83、Joint≥13（先恢复 IT3 水平，再谈超越）。
- 如果 normal 在 16 例上 ≤ swapped 或 ≤ off：设计失败，不再加模块；问题在训练信号/数据，必须改约束。

### 5.3 600/HARD180

- 只在 40/60 门禁通过后跑；目标 ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2。
- 400/1600/原生条件下**不保证**；这是诚实边界，不是设计失败。

---

## 6. 苏格拉底复核

**R1：为什么彻底删掉视频特征写入？**
因为 IT6/IT6.4 的配对消融都证明：只要物理分支写视频特征，normal 就打不过 off/swapped。删掉不是“放弃物理”，而是把物理路径换到唯一不损伤原生气道的通道：原生 text V + route bias。V 里有完整 reasoning，物理信息没有丢。

**R2：FRTC 会不会又被忽略？**
会有可能。FRTC 把 reasoning 放进原生 cross-attn 的 K/V，模型不能在结构上乘零；但如果 caption 已足够，FM 仍可能不依赖 reasoning。`reasoning_swapped` 与 `reasoning_off` 就是检验。如果 normal = swapped，说明数据里的 reasoning 对当前 caption 冗余；这不是再加一个视频写入模块能解决的。

**R3：Route 是不是 gate/clamp？**
不是。Gate 是乘在特征/输出上的可学习门；clamp 是截断。Route 是 attention logits 上的加性 bias，V 仍是原生；`W_a` 零初始化、`B` 对 context 去均值只是去掉全局常量方向，不限制幅度、不截断、不乘门。它的作用是“让当前 token/时刻更关注哪些文本词”，与 PRS 的 route 同构。

**R4：没有 local interaction，接触/落地够吗？**
不够保证。IT6.4 的 local interaction 在配对上 PC 更低（local_off 3.9375 > normal 3.875），说明原始局部残差是伤害。接触/落地只能通过 text V 里的 reasoning 词 + route 强调（例如 “hand contacts ball”“ball lands”）让原生 self-attn/FFN 去执行；如果这不够，也不能回到写视频特征，只能承认基座/数据上限。不会偷偷加局部残差。

**R5：为什么还用逐词 C？**
C 是 route 的 read 来源，是完整 reasoning 词的表示；不是 256 槽、不是 summary、不是 object slot。它不进入视频 V，不替代主体。源词增强版没有 256 查询，符合你对“不要 4/N/summary”的要求。

**R6：时间/过程/因果怎么保证？**
完整 reasoning 词序列本身有序；TAR 的 time query 用真实 PTS 给每个视频 token 一个时间条件；route 让对应时刻更关注相关词。没有 event token、没有转移矩阵、没有硬绑阶段。它是软条件；如果 Gate 显示顺序仍错，只能改数据/reasoning，不再加 token family。

**R7：400 步/1600 条能到 40 目标吗？**
不能保证。IT6 40 是 3.125/3.775/8；本设计先保证不再低于 IT6/off，并给 reasoning 一条不被忽略的通道。PC 3.85/SA 3.25/Joint 13 是目标，不是承诺；600 超过 ProPhy 在 400/1600/原生下没有可信保证。

**R8：如果 normal 还是打不过 swapped，怎么办？**
停止加模块。那说明在“无训练信号、原生条件、400/1600”下，reasoning 对 FM 是冗余的；唯一剩下的杠杆是数据/reasoning 质量/更强基座，或你重新允许一个训练信号（FM margin / 4 arm / caption-drop），三者你目前都排除了。这是约束的必然结果，不是架构还能再修的地方。

---

## 7. 与 IT6.4 的逐项对应

| IT6.4 问题 | 本设计 |
|---|---|
| `x = x + reason + physical` 原始写入 | 删除；无视频特征写入 |
| 0/7 早期层偏色/SA 损伤 | 0/7 只加 text-attention bias；V 原生；无 residual 常量 |
| local interaction 原始残差 | 删除；local 只进 read query |
| reader 无 read_norm / read_matching | 恢复 read_norm；route 由 FM 训练；read_matching 作为可选消融 |
| normal < swapped | 关键门禁；若仍成立，判定失败，不再加模块 |
| Gram/ordered-pair 过程损失 | 删除；只保留 0.03 state KL（可选） |
| 2400/600、95/5 | 回到 1600/400、全 joint、无 4 arm |
| VP019 PC5 无落地 | 过程检查表 + SA 联合判断；不把 PC 当唯一目标 |
| 偏红/细节差 | 原生 V/FFN/decoder 完整；无 detail head/σ/全视频；画质由 base 保留 |

---

## 8. 诚实边界

- 本设计保证的是：**不再有物理写入损伤**；reasoning 有一条原生 text 通道；消融可解释。
- 本设计不保证：reasoning 一定被模型使用；40 目标 3.85/3.25/13 一定达到；600/HARD 一定超过 ProPhy。
- 如果 `normal ≤ swapped` 或 `normal ≤ off`，说明在现有约束下物理/reasoning 分支无法被证明有效；继续换模块只会重复 IT6.4 的失败。此时必须改数据/reasoning 质量/基座，或重新考虑被否决的训练信号。
- 没有 event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB 损失、帧差分、速度层、场、gate/clamp、detail head、σ 调度、全视频特征、第二 reader、4 arm、caption-drop、FM margin。

---

## 9. 一句话

把完整 reasoning 词放进原生 text V（FRTC），用逐词 C + 局部 + 真实时间的 TAR read 产生一个零均值 text-attention route bias；V/FFN/decoder 全原生，物理路径不写视频特征。400/1600、无 4 arm、无新损失；用 normal/swapped/route_off/reasoning_off/off 五组消融决定它是否有效——有效就继续打 40/60/600，无效就承认约束下的上限，不再用新的视频写入模块掩盖。
