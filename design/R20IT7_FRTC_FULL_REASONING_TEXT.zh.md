# R20IT7 / FRTC：Full Reasoning Text Context（技术设计）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据。
基础：RIT2/3/6；不引入 event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB 损失、帧差分、速度层、场、gate/clamp。

---

## 1. 文本 context 构造

Wan 原生 text cross-attention 每层都读 `context`。当前 context 只有 caption 的 T5 特征。改成：

```python
caption_ctx  = native_text_context(wan, caption)        # (1, L_c, 4096)
reasoning_ctx = native_reasoning_words                 # (1, L_r, 4096)，缓存已有
type_emb = nn.Embedding(2, 4096)                       # caption / reasoning，两种
context = cat([caption_ctx + type_emb(0),
               reasoning_ctx + type_emb(1)], dim=1)    # (1, L_c+L_r, 4096)
h = block.cross_attn(block.norm3(state), context, None)
```

- 用完整 reasoning 的 **Wan 原生 T5 词序列**（`native_words_cache`），不池化、不 summary、不 event token、不 4/N。
- caption 的 token 仍在 context 里；reasoning 是追加的 keys/values，不是替换、不是新 value 注入。
- `type_emb` 只有 2 类，不是 token family；初始化为 0，训练中学习区分。
- 每层用同一个 context；原生 text cross-attn 的 K/V 投影冻结，视频 Q 可以 attend 到 reasoning 词。
- L_c+L_r：训练 caption 中位 145 词、reasoning 58 词，T5 长度通常 <512；eval prompt 更短。

---

## 2. 训练条件（4 个 arm）

| arm | caption | reasoning | 比例 | 目的 |
|---|---|---:|---:|---|
| joint | 有 | 有 | 80% | 正常生成 |
| caption-only | 有 | 无 | 10% | 给 guidance pipe 一个 in-distribution 的 `v_caption` |
| reasoning-only | 无 | 有 | 5% | 训练 text cross-attn 在只有 reasoning 时也能生成 |
| joint-null | 无 | 无 | 5% | 原 CFG 无条件臂 |

- caption-only 不是 text-null 补场景：没有 semantic_value/新 value；它只是去掉 reasoning context，native text cross-attn 仍读 caption。
- reasoning-only 训练模型用 reasoning 生成；不是让旁路补全画面。
- 如果 4 arm 太碎，最低版本：80% joint / 10% caption-only / 5% reasoning-only / 5% null；缺一不可，否则 guidance 的负条件不在分布内。

---

## 3. 物理执行：局部 Interaction（14/21/28）

FRTC 负责文本条件；物理接触/形变仍用逐词 C + 局部 attention：

```python
# 逐词 C（IT6）：C_j = N_j + W_update LN(H_j + Attn(...))
read_i = CrossAttn(W_q h_i, C)
q = W_q h_i + W_qr read_i
k = W_k h_j + W_kr read_j          # j ∈ 5×5×5
v = W_v h_j
r_i = LocalAttn(q,k,v)

native_out = semantic + native.ffn(features) * fg
delta_i = scale_l * W_o( SiLU(W_c r_i) * W_v2([native_out_i; local_i]) )
x = native_out + delta_i
```

- 只在 14/21/28；局部 5×5×5；不改原生 attention/V/FFN；不在 FFN 输入加 operand。
- `W_o` 零初始化；`scale_l` 可学习，初始 0.1。
- 不做全视频、第二 reader、detail head、σ 调度。
- 没有 relation summary/event token/4 个 latent。

---

## 4. 推理：reasoning guidance

```python
v_joint   = model(caption + reasoning)
v_caption = model(caption only)       # caption-only arm 训练过
v = v_joint + s_phys * (v_joint - v_caption)
```

- `s_phys` 在 16/40 扫描 0/0.25/0.5/1.0。
- 这是条件 guidance，不是 wrong-condition margin；`v_caption` 是合法条件，不是损坏条件。
- 如果 s_phys 无效果，说明 text cross-attn 没读 reasoning；淘汰。

---

## 5. 损失与训练

```
L = 0.8 FM + 0.2 tail
  + ramp32 * 0.05 * 4σ(1−σ) * L_state_local
```

- 不加 DMPM、4/N 顺序任务、final-state/order/endpoint、RGB/帧差分/轨迹/蒸馏/RL。
- 400 步；阶段 A 1–200（Interaction），阶段 B 201–400（+LoRA）。
- 参数：逐词 C 282M + Interaction 170M + type_emb <1M + LoRA 57M ≈ 510M。
- 峰值预计 30–34 GiB。

---

## 6. 可能失败的点

1. **frozen text cross-attn 忽略 reasoning 词**：K/V 冻结，只有视频 Q 和 type_emb 可学；400 步可能学不会。Gate 1 先看 joint vs caption-only 的差异；如果无差异，fallback 是每层加一个**独立 reasoning cross-attn**，K/V 来自完整 reasoning T5 词序列（初始化自原生 text cross-attn），输出加到文本更新上；仍是全词序列，不是 summary。这个 fallback 会增加 ~188M 参数。
2. **reasoning 词压过 caption**：type_emb + caption token 仍在；如果 VP026 主体被替代，先查 joint vs caption-only；不要加 gate，改为减小 reasoning context 的 type embedding 初始化/学习率，或把 reasoning 放到独立 cross-attn 做残差。
3. **reasoning-only 臂让画面丢场景**：reasoning 有主体/关系，但可能缺背景；5% 比例、FM 监督；如果 SA 掉，降到 2–3% 或去掉 reasoning-only，只保留 caption-only + guidance。
4. **guidance 放大伪影**：低 s_phys 先扫；如果 0.25 就伤画质，说明 reasoning 边际不稳，淘汰。
5. **细节**：FRTC 不写视频特征；细节由 base 保留；如果 detail 仍差，不是这个模块能解决的，需要数据/步数/refiner。

---

## 7. 门禁

### Gate 1（400 步 + 40/16）
- joint vs caption-only：reasoning 必须有可测差异；否则失败。
- reasoning_swap：输出/PC/过程显著变化；否则失败。
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
- ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；PC_valid/Joint_valid；3 seeds。

---

## 8. 一句话

完整 reasoning 的原生 T5 词序列直接追加到原生 text cross-attn context；caption 仍在；4 个条件 arm 训练/提供 guidance 的负条件；物理只在 14/21/28 加局部 5×5×5 block 后残差。没有 summary/event token/4 个 latent/速度层/场/gate。
