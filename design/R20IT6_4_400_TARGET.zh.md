# IT6.4-400：400 步/现有数据下的 40 例目标设计

日期：2026-11-22
约束：400 步、现有 1600 条、不改 caption/采样/数据；只改架构、损失、推理结构。
目标：40 例 PC≥3.85（总分≥154）、SA≥3.25（总分≥130）。
基线：IT6 40 SA 125/PC 151；IT6.3 40 SA 127/PC 142。

---

## 0. 算术：只差 3+3

| 版本 | SA 总分 | PC 总分 | 距 154/130 |
|---|---:|---:|---|
| IT6 | 125 | 151 | SA +5，PC +3 |
| IT6.3 | 127 | 142 | SA +3，PC +12 |
| IT2 | 126 | 149 | SA +4，PC +5 |
| IT3 | 123 | 152 | SA +7，PC +2 |

**IT6 的 PC + IT6.3 的 SA = 151/127，只差 PC +3、SA +3。** 这不是换架构的目标，是逐例翻 3 个 PC=3、3 个 SA=3 的目标。

### 近阈值样本（设计靶点）

PC=3、SA≥3（IT6，15 例；净翻 3 例）：
- 工具/接触/结果：VP005、VP012、VP013、VP032、VP035、VP039
- 人体/落地：VP003、VP033、VP036、VP037
- 多物体/材质：VP025、VP026、VP028、VP029
- 流体：VP010

SA=3、PC≥4（IT6.3，11 例；净翻 3 例）：
- 工具/物体：VP009、VP015、VP018、VP028、VP031
- 人体/平衡：VP011、VP017
- 碰撞/形变：VP024
- 材质/流体：VP014、VP034
- 物体过程：VP004

---

## 1. IT6.4-400 架构：稳定执行 + 两个定向模块

### 1.1 基线：回到 IT6，而不是 IT6.3

保留 IT6：
- 逐词 C（SourceMemory）；
- post-text query + 3×3×3 local；
- FFN 输入 operand，单次原生 FFN；
- 无 V 写、无整块差分；
- 95% joint / 5% joint-null；
- 400 步、1600 条、base LoRA rank32。

保留 IT6.3 的 0/7 routing-only：
- `route_query` 零初始化，`route_key` 复制原生 K；
- 只改 caption 注意力偏置，V 仍是原生；
- 证据：VP026 两人重现、SA 升；routing_off SA 3.1875 vs normal 3.3125。

删除 IT6.3 的有害项：
- LatentDetailHead；
- NoiseSchedule（γ=1）；
- 14/21 全视频 ContentVideoContext；
- 第二次 context_reader；
- 10% text-only 臂。

### 1.2 定向模块 A：14/21/28 的局部 5×5×5 content attention

不是全视频，不是第二 reader；只在 execution 层用局部三维邻域：

```python
q = norm_q(q(h) + q_cond(read))
k = norm_k(k(h) + k_cond(read))
v = v(h)
q,k = rope3d(q), rope3d(k)
temporal = local_attention_3d(q,k,v,grid,size=5,query_batch=128)
# 进入 IT6 的 FFN operand：visual([features, local, temporal])
```

- 5 帧 ×5×5 空间，覆盖手/工具/球/落地点；不会把整幅背景拉进来。
- 三个 execution 层共享同一份局部 attention 结构，但参数独立。
- 这是 IT6.3 已验证的 `local_attention_3d`，不是全视频；避免 VP033 的半透明/网纹混合。

**靶点**：PC 工具/接触/人体；SA 工具/人体。预期 +2 PC、+1–2 SA。

### 1.3 定向模块 B：final-state latent matching（需确认）

IT6.3 删除了 order/endpoint FM；这里不是 order，也不是 endpoint FM，而是末帧真实 latent 状态匹配：

```python
L_final = d(z_T, r_T) / (Var(r_T)+eps)      # 权重 0.05
```

- 只约束“末帧接近真实末帧”，不强制“末帧不同于初帧”；
- 静止/周期视频的真实末态就是初态，不罚；
- 不是帧差分/RGB/轨迹。

**靶点**：VP003 落地、VP025 蛋滚到杯、VP035 树倒、VP039 木头劈开、VP004 裂纹结果。预期 +2 PC。

如果你不允许任何末段项，跳过 B；40 目标会紧一点，需要 A 多翻 1–2 例。

### 1.4 可选：14 层 routing

0/7 routing 已有 SA 证据；14 层 routing 可能再翻 VP004/015/031/034，但可能伤 PC。作为 Gate 1 后的单项消融，不混入首版。

---

## 2. 预计分数

| 项 | SA | PC |
|---|---:|---:|
| IT6.4 基线（IT6 执行 + 0/7 routing） | 127 | 151 |
| 局部 5×5×5（14/21/28） | +1 | +2 |
| final-state 0.05 | 0 | +2 |
| 合计 | **128** | **155** |
| 目标 | 130 | 154 |

SA 还差 1–2 分：靠 14 层 routing 或局部 attention 多翻 1 例（VP004/009/011/017）。如果 A 能翻 2 个 SA，就到 129–130。

**这是估算，不是保证；Gate 1 用逐例表验证。**

---

## 3. 为什么这版能翻样本，而不是又堆模块

| 靶点 | 机制 | 不做什么 |
|---|---|---|
| PC 工具/接触（VP005/012/013/032/035/039） | 局部 5×5×5 关联手/工具/物体/接触点 | 不做全视频、不写 V、不改 attention |
| PC 人体/落地（VP003/033/036/037） | 局部 5×5×5 + final-state；IT6 稳定 FFN | 不改原生 attention/V；不加 detail head |
| PC 多物体/材质（VP025/026/028/029） | routing 0/7 + 局部 5×5×5 | 不注入新 value（避免 VP026 替代） |
| SA 工具/人体（VP009/011/015/017/018/031） | routing 0/7 + 局部 5×5×5 | 不堆 14/21 全视频 |
| SA 过程（VP004/024/034） | final-state + routing | 不加 order/endpoint 假进度 |
| 画质/运动 | 回到 IT6 稳定执行；删 detail/σ/全视频/第二 reader | 不用输出卷积改 velocity |

---

## 4. 400 步训练配置

- 1600 条、400 步、95/5、batch4、rank32；
- 阶段 128 + 272；
- 损失：0.8 FM + 0.2 tail + ramp32 × 0.05 × 4σ(1−σ) × L_state + 0.05 L_final（若允许）；
- 不加 detail/schedule/second reader/text-only；
- 参数约 1.0–1.1B；峰值预计 36–38 GiB。

**注意**：400 步/1 epoch 下，新增模块只有 128 步（阶段 1）或 272 步（联合）；局部 attention 和 final-state 都是小模块，能收敛；不要加更多新模块。

---

## 5. 逐例 Gate 1（40 例）

### PC
- 起始 15 个 PC=3；要求净翻 ≥3（翻 4、回退 ≤1）。
- 优先：VP005/012/013/032/035/039（工具）、VP003/033/036/037（人体）、VP025/026/028/029（多物体）、VP010（流体）。
- PC≥4 的样本净回退 >2 → 失败。

### SA
- 起始 11 个 SA=3；要求净翻 ≥3。
- 优先：VP009/015/018/028/031（工具）、VP011/017（人体）、VP024（碰撞）、VP014/034（材质）、VP004（过程）。
- SA≥4 的样本净回退 >2 → 失败。

### 画质/运动
- 60 例抽帧：无新伪影/破碎/半透明混合；运动稳定性不差于 IT6；
- 额外肢体/主体消失/色块计数不增加；
- 如果 detail 比 IT6 差，先查 tail/FFN，不要加 detail head。

---

## 6. 400/1600 约束下解决不了什么（必须如实列）

1. **600/HARD 全面超过 ProPhy**：40 目标可以靠逐例修复；600 需要更多数据/更长训练/更强物理先验。400 步/1600 条下，PC 600>65、SA>32、Joint>26.5 没有可信保证。
2. **细节大幅提升**：latent 21×15×26、VAE 高压缩；不加数据/refiner，架构只能在 latent 内补细节。IT6.3 的 detail head 已证明有伪影风险；400 步下不建议再加。
3. **基座自身的人体/快速运动伪影**：原生 Wan 在 VP002/004/009/013/015/016 也有几何/过程失败；物理分支只能不放大，不能全修。不改数据/LoRA 步数，额外肢体不能保证消失。
4. **PC 评估器失真**：VP019 SA2/PC5；必须 quality-aware PC/Joint + 过程检查表；不能拿 PC=5 当物理证据。
5. **reasoning 稳定收益**：400 步 + 现有数据 + 95/5 下，reasoning 的边际可能仍弱；如果 Gate 1 后 reasoning_swap 仍无差异，需要训练臂/数据设计，不是再加 token。

---

## 7. 苏格拉底复核（8 轮）

**R1：为什么不直接用 IT6.3？**
IT6.3 PC 142，距 154 差 12；detail/σ/全视频/第二 reader/text-only 是 PC 下降和画质变差的原因。40 目标需要 IT6 的 PC + IT6.3 的 SA。

**R2：局部 5×5×5 够翻工具/接触吗？**
它覆盖 5 帧 ×5×5 邻域，能手/工具/球/落地点关联；全视频 14/21 会混背景，局部不会。不能保证，但比全视频定向、安全。

**R3：final-state 会不会变成末段 FM？**
不是。它是真实 latent 末态匹配，不是对末段加 FM 权重；静止/周期不罚。你之前删除的是 order/endpoint；这个需要你确认。

**R4：不调数据，detail 怎么保证？**
400/1600 约束下不能保证“提升”细节，只能先“不损伤”：IT6 稳定执行 + tail；不加 detail head。要真正提升，需 base LoRA 更多步/更多数据/refiner，那是另一个约束。

**R5：400 步够新增模块收敛吗？**
局部 attention 和 final-state 是小模块；128/272 步能学。不要再加 detail/schedule/第二 reader。若 Gate 1 显示模块没学到，减少模块，而不是加步数（你固定 400）。

**R6：40 达标会不会过拟合 40？**
40 是固定评测；我们不按 40 prompt 训练，只用架构/损失；逐例表是诊断，不是调参目标。最终还要 600。

**R7：如果 Gate 1 只到 PC 153/SA 129？**
差 1 分：先查哪 3 个靶点没翻；用 14 层 routing 或局部 attention 14 层多翻 1 例；不要加 gate/clamp。

**R8：600 怎么办？**
40 达标后跑 600；如果 PC<65，说明 400/1600 是硬上限，需要数据/步数/更强先验。不要用 40 宣布超过 ProPhy。

---

## 8. 执行顺序

1. **先跑 IT6.3 已有控制**：detail_off、schedule_off、execution_off、content_context_off、context_read_off、routing_off、local_features_off；确认画质/运动问题来源。
2. **IT6.4-400-A**：IT6 执行 + 0/7 routing + 局部 5×5×5（14/21/28），无 final-state；400 步。
   - Gate：画质不差于 IT6，SA≥127，PC≥151。
3. **IT6.4-400-B**：加 final-state 0.05（若允许）；400 步。
   - Gate：PC≥154，SA≥130，净翻 3+3，回退≤2。
4. 如果 SA 差 1：加 14 层 routing 单项消融。
5. 40 达标后 600/HARD；不提前宣布 SOTA。

---

## 9. 一句话

在 400 步/1600 条、不改数据的前提下，40 例目标的设计不是“再加物理模块”，而是 **IT6 稳定执行 + 0/7 routing-only + 14/21/28 局部 5×5×5 content attention +（可选）final-state**；删除 IT6.3 的 detail head/σ 调度/全视频/第二 reader/text-only。起点 151/127，只差 3+3；逐例翻 3 个 PC、3 个 SA，并限制回退，就能到 154/130。600/HARD 全面超过 ProPhy 在这个约束下没有可信保证，需要数据/训练/更强先验，不能靠 400 步架构保证。
