# R20IT7 / CDRT：Caption Dropout Reasoning Training（替代 RCI）

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据。
禁止：event/entity/relation/dynamics/outcome/uncertainty token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB 损失、帧差分、速度层、场、gate/clamp。

---

## 0. 为什么不用 RCI

- FM 是 flow-matching 速度回归，对 σ/噪声采样方差大，单步 loss 曲线不单调；
- 用 `L_cap - L_joint` 做 margin，模型可以在容易区域/噪声上降低 joint，而不真正用 reasoning；
- 它把 FM 当质量信号，不可靠。

**替代：Caption Dropout Reasoning Training（CDRT）**——不改 loss 差值，改输入条件，让 reasoning 成为补全 caption 的必要信息。

---

## 1. FRTC：完整 reasoning 进入原生 text context

```python
caption_ctx   = native_text_context(wan, caption)       # (1, L_c, 4096)
reasoning_ctx = native_reasoning_words                  # (1, L_r, 4096)，缓存已有
type_emb      = nn.Embedding(2, 4096)                   # caption / reasoning
context = cat([caption_ctx + type_emb(0),
               reasoning_ctx + type_emb(1)], dim=1)
h = block.cross_attn(block.norm3(state), context, None)
```

- 完整 reasoning 的 Wan 原生 T5 词序列；不池化、不 summary、不 event token、不 4/N。
- caption token 仍在；reasoning 是追加 keys/values，不是替换、不是新 value。
- type_emb 2 类，不是 token family。

---

## 2. 训练条件（CDRT）

| arm | caption | reasoning | 比例 | 说明 |
|---|---|---:|---:|---|
| joint full | 有 | 有 | 60% | 正常 |
| **joint caption-drop** | **随机丢 20–40% caption token** | 有 | 20% | **核心：reasoning 必须补全缺失的 caption 语义/过程** |
| caption-only | 有 | 无 | 10% | guidance 负条件 |
| reasoning-only | 无 | 有 | 5% | 训练只有 reasoning 时也能生成 |
| joint-null | 无 | 无 | 5% | 原 CFG 无条件臂 |

- caption-drop 是 **token 级随机丢弃**，不是 object/bbox/定位 mask；没有标签；不是损坏 reasoning，reasoning 始终完整正确。
- 不是 FM 差值 margin；loss 仍是普通 FM/tail，只是输入 caption 不完整。
- 模型要在 caption 缺失时预测真实视频，reasoning 是唯一完整的文本信息；它必须学会用 reasoning，否则 caption-drop 样本的 FM 会更高、训练压力更大。
- 20% 的 caption-drop 样本 + 5% reasoning-only 是训练压力；不需要 `L_cap - L_joint` margin。

---

## 3. 推理

- 正常：`v_joint = model(caption + reasoning)`。
- 可选 reasoning guidance：
  ```python
  v = v_joint + s_phys * (v_joint - v_caption)
  ```
  `v_caption` 是 caption-only arm；s_phys 在 16/40 扫描。
- 如果 s_phys 无效果，说明 text cross-attn 没读 reasoning；淘汰。

---

## 4. 物理执行：默认不写视频特征

- 默认不加 local interaction/FFN operand/detail head/σ/全视频/第二 reader；
- 视频 features 不被物理模块改写；base attention/FFN/V/decoder 完整；
- 物理/过程由完整 reasoning text + CDRT 训练压力驱动；
- 如果 Gate 1 接触/落地仍不足，只加一个可选模块：层 28 局部 5×5×5 block 后残差，scale 0.05，W_o 零初始化。

---

## 5. 训练

```
L = 0.8 FM + 0.2 tail
  +（可选）0.03–0.05 * L_state_local
```

- 不加 RCI/FM 差值/order/final/endpoint/DMPM/event token。
- 400 步；阶段 A 1–200（type_emb + 可选 local），阶段 B 201–400（+LoRA）。
- 参数：LoRA 57M + type_emb <1M +（可选 28 层 local ~56M）；约 60–120M 新增。
- 单次前向（caption-drop 只是输入变化，不是双前向）；显存/时间接近 IT6。

---

## 6. 为什么 CDRT 比 RCI 稳

| RCI | CDRT |
|---|---|
| 依赖 per-sample FM 差值 | 不依赖差值；FM 仍是普通训练目标 |
| FM 方差大、易游戏 | 输入条件缺失，模型必须补；压力来自数据条件 |
| 需要双前向 | 单前向（caption-drop 样本） |
| 可能降低容易区域 loss | reasoning 是缺失 caption 的唯一完整文本来源 |

---

## 7. 归因/门禁

### CDRT 归因
- 推理时对同一 16/40 例，随机丢 20–40% caption token：
  - 有 reasoning vs 无 reasoning 的 PC/过程差异必须显著；否则模型没学会用 reasoning；
  - 全 caption 下 reasoning_swap 也应改变输出/PC/过程。
- 如果 caption-drop 下 reasoning 无收益，说明 20% 压力不够或 text cross-attn 读不进去；下一步只加 dropout 比例/独立 reasoning cross-attn，不加 FM margin。

### Gate 1（400 步 + 40/16）
- VP003 落地、VP004 裂纹、VP025 入杯、VP033 拦网：过程检查表至少一项改善。
- 60 例抽帧：0 灾难、0 主体消失、0 大色块；无半透明/网纹混合；额外肢体不增加；运动稳定性不差于 IT6。
- 40：PC≥3.85、SA≥3.25、Joint≥13；净翻 3 个 PC=3、3 个 SA=3，回退≤2。

### Gate 2（600/HARD180）
- ALL600 SA>32.0、PC>65.0、Joint>26.5；HARD180 12.2/48.9/7.2；PC_valid/Joint_valid；3 seeds。

---

## 8. 诚实边界

- CDRT 不保证模型一定用 reasoning；它只提供训练压力。caption-drop 下 reasoning 无收益，就失败；届时只剩“独立 reasoning cross-attn 或更强条件瓶颈”，不是 FM margin。
- 600/HARD 全面超过 ProPhy：400/1600 下没有可信保证。
- 细节“提升”：默认保留；提升需数据/步数/refiner。
- 基座自身人体/快速运动伪影：不放大，不能全修。
- 无 event token family、object/contact slot、轨迹、bbox/定位 mask、蒸馏、RL、RGB、帧差分、速度层、场、gate/clamp。

---

## 9. 一句话

不用 FM 差值 margin；把完整 reasoning 的原生 T5 词序列放进原生 text cross-attn，并用 20% caption-drop + 5% reasoning-only 训练，让 reasoning 成为补全 caption 的必要信息；默认不写视频特征，接触不足时才加 28 层局部 5×5×5 小残差。没有 summary/event/4 个 latent/速度层/场/gate。
