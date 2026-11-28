# R20IT7 / RCI-FRTC：让 reasoning 真正降低预测误差（终版）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据。
禁止：event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB 损失、帧差分、速度层、场、gate/clamp。

---

## 0. 核心：Reasoning-Conditional Improvement（RCI）

只把 reasoning 拼进 text context，模型可以忽略。必须加一个训练目标：**同一噪声/同一真实视频下，有 reasoning 的 FM 损失必须比没有 reasoning 的 FM 损失更低。**

```python
L_joint = FM( model(x, caption + reasoning), target )
L_cap   = FM( model(x, caption), target ).detach()      # 同模型、无 reasoning，stop-grad
L_RCI   = relu( L_cap - L_joint + m )                    # m = 0.01
L       = L_joint + 0.2 * L_RCI
```

- 这不是 wrong-reasoning margin：`L_cap` 是**合法 caption-only 条件**，不是损坏条件。
- 这不是蒸馏：`L_cap` 来自同一模型，不是教师；stop-grad 只是基线。
- 这不是低余弦：直接用 FM 预测误差，不用余弦。
- 它迫使模型只有在 reasoning 真的提供额外物理/过程信息时，才能降低 `L_joint`；否则 `L_RCI` 无法降低。
- `L_cap` 的 forward 可以 no-grad；只多一次前向，显存不翻倍，时间约 2×。

**这是整个设计里唯一“逼模型用 reasoning”的机制。** 没有它，FRTC/任何 context 都可能被忽略。

---

## 1. FRTC：完整 reasoning 词序列进入原生 text context

```python
caption_ctx   = native_text_context(wan, caption)       # (1, L_c, 4096)
reasoning_ctx = native_reasoning_words                  # (1, L_r, 4096)，缓存已有
type_emb      = nn.Embedding(2, 4096)                   # caption / reasoning
context = cat([caption_ctx + type_emb(0),
               reasoning_ctx + type_emb(1)], dim=1)
h = block.cross_attn(block.norm3(state), context, None)
```

- 用完整 reasoning 的 Wan 原生 T5 词序列；不池化、不 summary、不 event token、不 4/N。
- caption token 仍在；reasoning 是追加 keys/values，不是替换、不是新 value。
- `type_emb` 2 类，不是 token family。
- 每层同一 context；原生 text cross-attn 的 K/V 冻结，视频 Q 可 attend。

---

## 2. 训练条件（4 个 arm）

| arm | caption | reasoning | 比例 | 用途 |
|---|---|---:|---:|---|
| joint | 有 | 有 | 80% | 正常生成 / L_joint |
| caption-only | 有 | 无 | 10% | L_cap 基线 + 推理 guidance 负条件 |
| reasoning-only | 无 | 有 | 5% | 训练 text cross-attn 在只有 reasoning 时也能生成 |
| joint-null | 无 | 无 | 5% | 原 CFG 无条件臂 |

- caption-only 不是 text-null 补场景：没有 semantic_value/新 value；只是去掉 reasoning context。
- reasoning-only 训练模型用 reasoning 生成；不是旁路补画面。
- RCI 的 `L_cap` 用 caption-only；它必须在训练分布里，不能只用没训过的条件。

---

## 3. 物理执行：默认不写视频特征

RCI-FRTC 的主路径是 text 条件；视频 features 不被物理模块改写。

- 默认：**不加** local interaction、FFN operand、detail head、σ 调度、全视频、第二 reader。
- 这样画质/运动/细节完全由 base 保留；物理/过程由 reasoning text + RCI 驱动。
- 如果 Gate 1 显示接触/落地仍不足，再**只加一个可选模块**：层 28 的局部 5×5×5 block 后 token-local 残差，scale 0.05，W_o 零初始化；不做其他层/全视频/detail/σ。
- 这不是防御性设计；是“先用最小写入，证据不足再加一层”。

---

## 4. 推理

- 正常：`v_joint = model(caption + reasoning)`。
- 可选 reasoning guidance：
  ```python
  v = v_joint + s_phys * (v_joint - v_caption)
  ```
  `v_caption` 是 caption-only arm；s_phys 在 16/40 扫描 0/0.25/0.5/1.0。
- 如果 s_phys 无效果，说明 text cross-attn 没读 reasoning；淘汰。

---

## 5. 训练与参数

```
L = 0.8 FM + 0.2 tail + 0.2 * L_RCI
```

- 400 步；阶段 A 1–200（type_emb + 可选 local），阶段 B 201–400（+LoRA）。
- 不加 local state KL？保留现有 0.03–0.05 的局部状态 KL 可选；它不是新模块。
- 参数：base + LoRA 57M + type_emb <1M +（可选 local 28 层 ~56M）；约 60–120M 新增，远小于 IT6.3。
- 两次前向：`L_joint` 有 grad，`L_cap` no-grad；峰值预计 32–36 GiB；时间约 2×。

---

## 6. 为什么这能解决你说的问题

| 问题 | 机制 |
|---|---|
| reasoning vs 无关 reasoning 无差异 | RCI 强制 joint FM < caption-only FM；否则 loss 降不下去；reasoning_swap 是 eval |
| PC 上限 | base 必须用 reasoning 降低预测误差；物理信息来自真实视频监督，不是旁路写特征 |
| 过程/因果 | 完整 reasoning 词序列有顺序；RCI 迫使模型用它降低 FM；没有 event token/transition 的任意抽象 |
| 过度形变/瞬移/跳变 | 默认不写视频特征；base attention/FFN/V/decoder 完整；物理分支不放大 |
| 伪影/破碎/半透明 | 无 detail head/全视频/第二 reader/σ；没有特征写入 |
| 细节粒度 | base 路径完整；reasoning 材质词进入 text context；无输出卷积改 velocity |
| 运动发急 | 无 σ 调度；原生采样节奏不变；没有特征写入 |

---

## 7. 门禁

### RCI 归因（训练中/后）
- `L_cap - L_joint` 必须显著 > 0；否则 reasoning 没有降低预测误差，设计失败。
- reasoning_swap：输出/PC/过程显著变化；否则失败。
- joint vs caption-only 生成：joint 的 PC/过程应更好；如果一样，RCI 没转化。

### Gate 1（400 步 + 40/16）
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
- ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；PC_valid/Joint_valid；3 seeds。

---

## 8. 苏格拉底复核

**R1：RCI 是不是 correct-vs-wrong margin？**
不是。`L_cap` 是 caption-only 合法条件，不是 wrong reasoning；RCI 只要求“有 reasoning 比没有更好”。如果你连 caption-only 基线都不接受，就无法强制模型用 reasoning；这是物理约束，不是设计偏好。

**R2：L_cap 用 no-grad，会不会游戏化？**
同一模型参数；L_cap 不更新，只是基线。L_joint 必须低于它；如果模型把 caption-only 变差，joint 也变差，不能只降基线。1600 条上可能记忆，但 600 eval 会暴露。

**R3：为什么不用 event/summary/4 个 latent？**
它们不改变训练目标；RCI 直接改预测误差。完整 reasoning T5 词序列已经有序；不需要任意中间变量。

**R4：默认不写视频特征，物理够吗？**
base 5B 的文本条件可以承载物理/过程；RCI 强制它用 reasoning。接触/落地不足时，只加 28 层局部 5×5×5 小残差；不先堆模块。

**R5：画质/运动为什么不会崩？**
默认没有特征写入；base attention/FFN/V/decoder 完整；没有 detail/σ/全视频/第二 reader。需要时只加一个 28 层局部残差。

**R6：400 步/1600 条能到 40 吗？**
RCI 是训练目标，不增加大模块；type_emb + 可选 local；400 步可学。40 可逐例打；600 不保证。

---

## 9. 诚实边界

- RCI 是 conditional improvement margin；如果你禁止任何 margin（即使是 caption-only 合法基线），就没有机制强制 reasoning 有效，只能靠 context 被自然使用，证据显示不够。
- 600/HARD 全面超过 ProPhy：400/1600 下没有可信保证。
- 细节“提升”：默认保留；提升需数据/步数/refiner。
- 基座自身人体/快速运动伪影：不放大，不能全修。
- 无 event token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB、帧差分、速度层、场、gate/clamp。

---

## 10. 一句话

FRTC 把完整 reasoning 原生 T5 词序列放进原生 text cross-attn；RCI 用 caption-only 基线强制 joint 预测误差更低；默认不写视频特征，物理/画质/运动由 base 保留；接触不足时只加 28 层局部 5×5×5 小残差。没有 summary/event/4 个 latent/速度层/场/gate。
