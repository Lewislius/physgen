# IT6.3-PHY-S：在 IT6.2 上落地的五个模块（可执行设计）

日期：2026-11-22
基线：`experiments/physical_content_r20i6_2`（IT6.2，1.170B，VP004/VP019 颜色恢复；VP026 主体替代、VP033 形体异常、reasoning 14/16 不变）。本文给出具体模块、张量、初始化、损失、代码入口和验收，不是候选清单。

---

## 0. 设计目标与对应失败

| 失败 | 直接模块 | 验收 |
|---|---|---|
| VP026：语义补充让两人变带状物 | `SemanticRouter`（routing-only） | semantic_off 对比；人物保留；SA 2→≥3 |
| VP033：大幅运动头颈/手臂失联、额外肢体 | `ContentTemporal` + `CausalStateField` | VP033 抽帧；额外肢体计数下降 |
| VP004/VP003：不弯折、不落地、过程不完成 | `CausalStateField` + 全秩/排序/末态损失 | 过程检查表；PC/Joint |
| reasoning 14/16 不变 | text-only 臂 + `ReadRecon` + 可选 reasoning CFG | reasoning_swap 差异 |
| 形变/伪影/细节被 FFN operand 改坏 | `PhysicalResidual`（block 后）+ `DetailHead` | 60 例画质审计；VBench sharpness |
| 运动速率过快/时长错配 | 绝对 PTS + duration token | 40/60/600 速率/完成度 |

---

## 1. 代码入口总览

`physical_content/grounded_physics.py` 的 `PhysicalExecution` 改为：

```python
class PhysicalExecution(nn.Module):
    def __init__(self, native_block, semantic_enabled):
        self.local = LocalContext(d)
        self.reader = PhysicalReader(native_block)           # 保留
        self.temporal = ContentTemporal(native_block)        # 新：替换 axial
        self.semantic = SemanticRouter(d) if semantic_enabled else None  # 新
        self.residual = PhysicalResidual(d)                  # 新：block 后
        self.csf = CausalStateField(d)                       # 新
        # 删除 semantic_value / ffn_update / 旧 operand
```

`physical_content/architecture.py` 的 `forward`：

```python
# 原生 self-attn + text attn + FFN 完整执行
native_out = semantic + native.ffn(features) * fg
# 物理只在 block 后加 token-local 残差
delta = self.residual(native_out, read, local, temporal)
x = native_out + delta
```

`detail head` 在 `wan.head` 之后、`unpatchify` 之前：

```python
velocity = wan.head(x, embedding)          # 现有 head
velocity = velocity + beta * detail_head(velocity_3d, csf_state)
prediction = wan.unpatchify(velocity, grid)[0][None]
```

---

## 2. 模块 1：SemanticRouter（替换 semantic_value）

### 目的
VP026：当前 `semantic_update` 注入新的 value 流，覆盖原生 caption，导致两人变带状物。routing-only 只能重分配原生文本值，不能合成新主体。

### 实现

```python
class SemanticRouter(nn.Module):
    def __init__(self, d):
        self.w_read = nn.Linear(d, d, bias=False)   # 从物理 read
        self.w_text = nn.Linear(d, d, bias=False)   # 从原生 text context
        nn.init.zeros_(self.w_read.weight)          # 或 w_text；初始严格原生

    def forward(self, read, context, text_len):
        # read:    (1, N_video, d)
        # context: (1, N_text, d)
        a = self.w_read(read)                       # (1, N_video, d)
        b = self.w_text(context)                    # (1, N_text, d)
        bias = a @ b.transpose(1, 2) / sqrt(d)      # (1, N_video, N_text)
        bias = bias - bias.mean(-1, keepdim=True)   # 只重分配，不加常量
        return bias[:, :, :text_len]
```

原生文本 attention 改为：

```python
q = attention.norm_q(attention.q(native.norm3(post_self)))
k = attention.norm_k(attention.k(context))
logits = q @ k.transpose(1, 2) / sqrt(d) + bias
h_text = softmax(logits, -1) @ attention.v(context)
result = F.linear(h_text.flatten(2), attention.o.weight, None)
```

- 删除 `semantic_value`、`associated`、`F.pad(values)` 整条 value 注入。
- `bias` 零初始化；只改注意力权重，V 仍是原生 caption 值。
- 作用层 0/7/14；每层独立 `w_read/w_text`（2×9.4M；3 层 56M）。

### 验收
- VP026：normal 中两人完整；semantic_routing_off 不应更好。
- 16 例：routing vs value 版本；SA 不低于 value 版本，PC 不低。
- 如果 routing 让 SA 反而下降，说明物理 read 的偏置把注意力从主体移走；检查 bias 是否压低主体词；不要加 gate，改为减小 bias 幅度/调整层。

---

## 3. 模块 2：ContentTemporal（替换同格点 axial）

### 目的
VP033：当前 `TemporalPhysicalContext` 沿同一空间格点跨时间；人物移动后同格点是背景。改为内容驱动，让任意 token 在任意位置/时间找到移动部位。

### 实现

```python
class ContentTemporal(nn.Module):
    def __init__(self, block, full=False, window=(5,5,5)):
        self.attention = copy.deepcopy(block.self_attn)
        self.norm = copy.deepcopy(block.norm1)
        self.q_cond = nn.Linear(d, d, bias=False)
        self.k_cond = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.q_cond.weight); nn.init.zeros_(self.k_cond.weight)
        self.full = full; self.window = window

    def forward(self, state, read, grid, freqs, lengths, shift, scale):
        features = self.norm(state).float() * (1 + scale) + shift
        q = self.attention.norm_q(self.attention.q(features) + self.q_cond(read)).reshape(1, N, heads, dim)
        k = self.attention.norm_k(self.attention.k(features) + self.k_cond(read)).reshape(1, N, heads, dim)
        v = self.attention.v(features).reshape(1, N, heads, dim)
        q, k = rope_apply(q, grid, freqs), rope_apply(k, grid, freqs)
        out = flash_attention(q=q, k=k, v=v, k_lens=lengths,
                              window_size=(-1,-1,-1) if self.full else self.window)
        return self.attention.o(out.flatten(2))
```

- 层 14/21：`full=True`；层 0/7/28：`window=(5,5,5)`。
- Q/K 由物理 read 条件化；V 来自当前视频特征；不写 V。
- 无轨迹/框/掩码；只是内容 attention。

### 验收
- VP033：抽帧看头/手/躯干是否连续；额外肢体计数下降。
- temporal_full_off / temporal_local_off 消融：normal 应优于 off。
- 如果 full 反而更差，检查是否把背景/其他人物拉进来；缩小窗口或减少 full 层。

---

## 4. 模块 3：PhysicalResidual（block 后 token-local 残差）

### 目的
IT6.2 把 operand 加到原生 FFN 输入，改变 FFN 非线性响应，仍可全局改色/形体。改为原生 FFN 完整执行后只加残差。

### 实现

```python
class PhysicalResidual(nn.Module):
    def __init__(self, d):
        self.condition = nn.Linear(d, d, bias=False)
        self.visual = nn.Linear(3*d, d, bias=False)     # [native_out; local; temporal]
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, native_out, read, local, temporal):
        u = F.silu(self.condition(read)) * self.visual(torch.cat([native_out, local, temporal], -1))
        return self.alpha * self.out(u)
```

- 层 0/7：不加残差（routing-only，保布局）；
- 层 14/21/28：加残差；
- 没有 `ffn_update` 改 FFN 输入；原生 FFN 完整。
- `out` 零初始化；`alpha` 可学习；无 clamp。

### 验收
- 60 例画质：色块/偏色/额外肢体/过度形变不高于 IT6.2；细节不低。
- 如果残差太小没有物理效果，增大 alpha/站点；不要回到 FFN operand。

---

## 5. 模块 4：CausalStateField（CSF）

### 目的
过程顺序、完成度、交互：当前过程损失是局部 KL，秩受限；需要一个按时间演化的可学习状态，并用排序/末态监督。

### 实现

```python
class CausalStateField(nn.Module):
    def __init__(self, d, frames=21, layers=2, heads=8):
        self.in_proj = nn.Linear(2*d, d, bias=False)   # [read_frame; h_frame]
        self.time_emb = nn.Parameter(torch.randn(1, frames, d) * 0.02)
        self.layers = nn.ModuleList([StateLayer(d, heads) for _ in range(layers)])
        self.out_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, read, h, duration):
        # read: (1, T*H*W, d) -> per-frame mean: (1,T,d)
        # h:    (1, T*H*W, d) -> per-frame mean
        s = self.in_proj(torch.cat([read_frame, h_frame], -1)) + self.time_emb[:, :T]
        for layer in self.layers:
            s = layer(s)          # causal mask over T
        return self.out_proj(s)   # (1,T,d)
```

`StateLayer`：causal self-attention over T + FFN，全宽 d，无低维瓶颈。
`csf_state` 用于：
- 加到 `read`（每帧广播），影响 SemanticRouter/PhysicalResidual；
- 作为 `detail_head` 的条件。

### 损失（在 `objectives.py`）

```python
# s_t: predicted state at frame t; r_t: real latent state pooled per frame
L_rank = relu(d(s_t, r_t) - d(s_t, r_{t±k}) + m * d(r_t, r_{t±k}))   # k=2,4; m=0.2
L_final = d(s_T, r_T) / (Var(r_T)+eps)
L_direct = d(s_t, r_t) / (Var(r_t)+eps)                               # 全秩同索引
```

- 不强制“末帧必须不同于初帧”；真实相同状态 margin=0。
- 不做帧差分/RGB/轨迹；只做 latent 状态距离。
- 总过程损失：现有局部 KL 0.10 + L_direct 0.05 + L_rank 0.05 + L_final 0.10。

### 验收
- VP003/VP004：过程检查表（初态/作用/结果/顺序）改善。
- reasoning_swap：CSF 状态应变化；如果不变，CSF 没用到推理。
- 长程：21 帧内 state 排序稳定；如果只在短窗有效，缩小 claim。

---

## 6. 模块 5：DetailHead（同分辨率 latent 细节）

### 目的
物理分支目前最多“不损伤”细节；增加主动高频通路。

### 实现

```python
class DetailHead(nn.Module):
    def __init__(self, channels=48, hidden=128):
        self.conv1 = nn.Conv3d(channels, hidden, 3, padding=1)
        self.conv2 = nn.Conv3d(hidden, hidden, 3, padding=1)
        self.conv3 = nn.Conv3d(hidden, channels, 3, padding=1)
        nn.init.zeros_(self.conv3.weight)
    def forward(self, velocity, state):
        # velocity: (1,48,T,H,W); state: (1,T,d) broadcast to spatial
        x = velocity + state_proj(state)
        return self.conv3(F.silu(self.conv2(F.silu(self.conv1(x)))))
```

- `prediction = unpatchify(wan.head(x,e) + beta * detail, grid)`；`beta` 可学习，初始 0.1。
- 训练：现有 FM + tail；detail 直接参与速度，tail 权重已 0.2。
- 不做 RGB/帧差分。

### 验收
- 16/40：detail on/off；VBench sharpness/aesthetic；人工看纹理/边缘。
- 如果出现高频噪声/振铃，减小 beta/卷积深度；不要用 clamp。

---

## 7. 推理边际：text-only 臂 + ReadRecon + 可选 CFG

### 训练臂
- 85% joint：text + reasoning；
- 10% text-only：text 全，reasoning 空；
- 5% joint-null：text + reasoning 都空。
- 删除 text-null/reasoning-only 臂（它训练 semantic_value 补场景，VP026 根因）。

### ReadRecon
```python
L_recon = ||D(read) - Pool(reasoning_words)||²      # 权重 0.02
```
`D` 是一个全宽线性/1 层 cross-attn；训练期用，推理不用。梯度进入实际执行的 read。

### 可选推理 CFG
```python
v = v_text + s_text * (v_joint - v_text) + s_phys * (v_joint - v_text_only)
```
`s_phys` 在 16/40 扫描；如果 reasoning 真有效，s_phys>0 提升 PC/过程；否则接近 0。若不允许第三路，至少用 text-only 臂 + ReadRecon 训练边际，推理仍用 joint。

### 验收
- reasoning_swap：normal 至少一项 ≥ +0.10，≥60% 配对不降；否则 reasoning 仍未生效。
- read 差异：换 reasoning 后 read 的 pairwise 距离应显著；否则 ReadRecon 失败。

---

## 8. 绝对 PTS + duration

### 实现
```python
# data.py / sample: times = pts (秒)
phase = times / 5.0                         # 参考 5s
# duration token: 3.375 / 5.0625 / 源时长
```
- `time_coordinates` 用 `phase`，不再 `linspace(0,1,t)`；
- CSF/reader 的 query 加 duration embedding；
- 训练用源 PTS；推理用目标时长。
- 可选 TRE：同一批 1600 源视频重编码 3.375s/5.06s；78.4% ≥5s；需授权。

### 验收
- 40/60 的速度/完成度；600 的 16fps 时长；VP003 落地/VP004 裂纹。

---

## 9. 参数与训练

### 参数
| 模块 | 参数 |
|---|---:|
| SemanticRouter 3 层 ×2×9.4M | 56M |
| ContentTemporal 5 层 ×4×9.4M | 188M |
| PhysicalResidual 3 层 ×(9.4+28.3+9.4)M | 141M |
| CSF 2 层 | ~160M |
| DetailHead | ~0.5M |
| 逐词 C enhancement | 282M |
| LoRA rank32/64 | 57/114M |
| 合计 | ~884M–941M |

低于 IT6.2 的 1.17B；全尺寸预计 35–40 GiB。

### 阶段
| 阶段 | 更新 | 模块 |
|---|---:|---|
| A | 1–200 | Router + Temporal + Residual + CSF + Detail；base 冻结 |
| B | 201–800 | + base LoRA rank64 |

- Gate 1 可用 400 步（A 1–160，B 161–400）；目标 800 步。
- 85/10/5 条件臂；5% joint-null。
- human/sports 重加权 ×1.5–2.0；可选 1600 vs WISA20k 对照。

---

## 10. 验收矩阵

### Gate 1（400 步 + 40/16）
- VP026：normal 两人完整；semantic_routing_off 不应更好；SA ≥3。
- VP033：头/手/躯干连续；额外肢体计数下降；temporal_full_off 更差。
- VP004/VP003：过程检查表至少一项改善；不要求全过。
- reasoning_swap：normal 至少一项 ≥+0.10，≥60% 配对不降。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；细节不差于 IT6.2。
- detail on/off：VBench sharpness 不降；有提升更好。

### Gate 2（600/HARD180）
| 指标 | ProPhy-Wan | 目标 |
|---|---:|---:|
| ALL600 SA | 32.0% | >32.0% |
| ALL600 PC | 65.0% | >65.0% |
| ALL600 Joint | 26.5% | >26.5% |
| HARD180 SA | 12.2% | >12.2% |
| HARD180 PC | 48.9% | >48.9% |
| HARD180 Joint | 7.2% | >7.2% |

同时 PC_valid/Joint_valid（未崩坏）、category/action、5 分制均值、配对 CI。

### Gate 3
- 消融：routing_off、temporal_full/local_off、residual_off、csf_off、rank_off、final_off、detail_off、text_only_arm、reasoning CFG 0/0.5/1.0、400/800、1600/20k。
- 3 seeds；60 例过程检查表；VBench aesthetic/sharpness；额外肢体/主体消失/色块统计。

---

## 11. 每个设计对应哪个问题（不再含糊）

| 问题 | 模块 | 为什么这次是实际处理，而不是“考虑” |
|---|---|---|
| VP026 主体替代 | SemanticRouter | 删除 value 注入，只加 attention bias；V 仍是原生 caption；结构上不能合成新主体 |
| VP033 跨位置失联 | ContentTemporal | 替换同格点 axial，改为内容 flash attention；任意位置/时间可关联 |
| 过程/顺序/结果 | CSF + L_rank/L_final/L_direct | 显式状态场 + 排序/末态/全秩；不是只匹配分布 |
| reasoning 不生效 | text-only 臂 + ReadRecon + CFG | 训练边际、read 必须携带 reasoning、推理可放大；有 reasoning_swap 验收 |
| 形变/伪影 | PhysicalResidual + 原生 FFN 完整 | 物理只在 block 后加残差；不改 FFN 输入/V/attention |
| 细节 | DetailHead + base LoRA + routing 语义 | 主动高频 latent 通路；不是“指望物理残差顺带提升” |
| 速率/时长 | 绝对 PTS + duration | 条件化真实秒数；不是调播放速度 |

---

## 12. 仍需明确的外部约束（不是设计缺口）

1. TRE 是否允许（视频重编码，非新 Qwen 预处理）。
2. reasoning CFG 第三路是否允许（IT5.3 曾选择无第三路）。
3. 400 vs 800、1600 vs WISA20k 是否允许；如果固定 1600/400，全面超过 ProPhy 的概率会下降，需如实报告。
4. 600 matched native 协议（solver/negative）需统一。
5. 全尺寸 35–40 GiB/速度 check；ContentTemporal full 2 层的显存。

---

## 13. 一句话

这版不是“建议”：在 IT6.2 上删除 semantic_value/FFN operand，换成 **SemanticRouter（routing-only）+ ContentTemporal（内容时间）+ PhysicalResidual（block 后残差）+ CausalStateField（状态场/排序/末态）+ DetailHead（高频细节）**，训练臂改 85/10/5 + ReadRecon，时间改绝对 PTS/duration。每个模块都对应 VP026/VP033/过程/reasoning/形变/细节的具体失败，并有 16/40/600 的门禁。先做 16/40 小样本证伪，再进 600；不用 gate/clamp/verifier 防御。
