# 物理块与 Wan 块差分（conditioned − reference）是否可能有效：全面分析

日期：2026-11-23
问题：物理块和 Wan 块之间做差分处理（`conditioned - reference`）这个操作，是否可能有效？
证据：IT2 / IT3 / IT6 / IT6.3 / IT6.4 的 40/60/16/600 评测与消融；代码实现。

---

## 0. 结论（先给判断）

**可能有效，但现有证据没有证明它已经有效。**

- 差分操作本身有正确的理论机制：它是物理 read 对 block 输出的**条件差分/方向导数**，在 read 为零时严格为零，能抵消 read 无关的公共路径，比“直接加原始值”稳定。IT6 比 IT6.4 的 direct write 好，IT2 的 600 PC=65 摸到 ProPhy 的 PC，都是这个机制的正面证据。
- 但现有实现不是“物理块 vs 冻结 Wan 块”的干净差分：IT6 的 reference 是**可训练副本** `self.native`（`requires_grad_(True)`），不是冻结 Wan；`write_gain=1.5` 又把差分做成**外推** `1.5·conditioned − 0.5·base`，不是纯残差。所以现有结果不能回答“真正的 Wan 差分是否有用”。
- 更关键：IT6 的配对消融 normal16 2.9375/3.8125/2 < off 3.1875/3.875/4、< swapped 3.0625/4.0/3；IT6.4 的 normal 也全面输给 swapped/off/local_off/reasoning_output_off。差分把“红色/大崩坏”降成“轻微负收益”，但没有解决“read 被 FM 忽略”。
- 因此：**差分是“写视频特征”里最有理论依据、最值得做干净 A/B 的一种；但它不是充分条件。** 如果干净版本（frozen Wan reference + g=1.0 + 零初始化小 read update）仍然 normal ≤ off/swapped，问题不在差分算子，在 read 语义/训练信号；继续换差分形式没有意义。

---

## 1. 这个操作到底是什么

设 Wan 原生 block 为 `F(x, c)`，物理条件执行 block 为 `F_r(x, c)`（同一份 Wan 权重 + read 引起的 Q/K/FFN 更新），则：

```python
reference   = F(x, c)                 # 原生 Wan block
conditioned = F_r(x, c)               # Wan + read 更新
delta       = conditioned - reference
x_out       = reference + g * delta   # g = write_gain
```

- `delta` 是 read 对 block 输出的**精确变化量**；read 更新为零时 `F_r = F`，`delta=0`。
- 它不是“物理分支自己的原始输出”，而是“物理条件相对原生条件的差”。
- 它不是速度层/场：仍是 block 特征空间的残差，经过后续原生层和 decoder。

### 三个实现变体（必须区分）

| 变体 | reference | 最终输出 | 问题 |
|---|---|---|---|
| A. 直接值（IT6.4） | 无 | `F + reason + local` | 原始值，无公共路径相减；偏红/SA 崩 |
| B. 可训练副本差分（IT6） | `self.native` 可训练副本 | `F_θ + 1.5(F_θ,r − F_θ)` | reference 会漂移；不是冻结 Wan；1.5 外推 |
| C. 冻结 Wan 差分（尚未干净测试） | 冻结 Wan `F` | `F + g(F_r − F)`，`g=1.0` | 最干净；仍需 read 语义/训练信号 |

IT2/IT3/IT6 的“block conditioned−reference”基本是 B；IT6.4 是 A；C 是本文建议的干净版本。

---

## 2. 理论分析：为什么它可能有效，又为什么不够

### 2.1 可能有效的部分

1. **公共路径相消**：`F_r` 和 `F` 共享同一份 Wan 权重、同一输入、同一噪声。任何与 read 无关的分量（包括全局色偏、base 的纹理/运动先验）在 `delta` 里被减掉。direct write 没有这个相消，所以 IT6.4 的 `Oreason(read)` 能把一个全局常量直接加到 0/7 层，造成偏红；差分在结构上不会把“base 自己的颜色”当成物理增量。
2. **零 read → 零 delta**：read 的 Q/K/FFN 更新零初始化时，`F_r=F`，`delta=0`，物理分支从“恒等”开始。这比 direct 的 `Oreason` 更干净：direct 的 `read` 本身非零，`Oreason` 零初始化只保证 step 0 为零，训练后可以学出常量；差分的 zero 是结构性的（只要 read 更新为零）。
3. **方差更低**：同一噪声/输入下做两次 block，差分把输入相关的公共噪声减掉；单步 FM 的方差比 direct 小。IT6 比 IT6.4 稳，部分来自这里。
4. **可归因**：`delta` 只由 read 引起；`off`/`read=0` 时严格回到 base；`swapped` 只改 read；消融比 direct 干净。

### 2.2 为什么现有差分不够

1. **reference 不是冻结 Wan**：IT6 的 `self.native = copy.deepcopy(native_block).float().requires_grad_(True)`；reference 和 conditioned 都用这个可训练副本。`delta = F_θ,r − F_θ` 是“read 对可训练副本的影响”，不是“read 对 Wan 的影响”。副本可以漂移，base 的冻结颜色/质量不再是 reference；`F_θ + 1.5 delta` 仍然是副本的输出，不是 Wan 的输出。
2. **`write_gain=1.5` 是外推，不是残差**：
   ```
   x_out = F + 1.5(F_r − F) = 1.5 F_r − 0.5 F
   ```
   最终输出不是 conditioned，也不是 base，而是**外推到 conditioned 之外**。base 的颜色被减掉 0.5，conditioned 的颜色被放大 1.5；如果 conditioned 有偏色/偏置，它被放大。差分的“公共路径相消”只在 `delta` 内部成立；`g=1.5` 让最终输出不再享受这个相消。IT2/IT3/IT6 都是 1.5，SA/偏色问题与这个外推一致。
3. **read 仍然可被 FM 忽略**：差分不提供“必须使用 read”的压力。零初始化更新 + FM 目标下，base+caption 已能解释数据，read 更新可以停在很小的值；`delta≈0`，物理分支等于不存在。IT6 的 `read_matching=0.0005` 只让 read 对齐 semantic，不保证它对生成有用；IT6 的 normal16 < off 就是证据。
4. **read 语义没有选择性**：IT6.4 的 reader 没有 `read_norm`、没有 `read_matching`，`read` 的统计量（均值/能量）可以直接决定 `delta`；正确 reasoning 与 swapped reasoning 的 C 统计不同，swapped 反而更接近训练平均、delta 更无害。差分本身不修复这个；IT6 有 read_norm/read_matching，但 normal16 仍然输。
5. **成本**：B 变体每个物理层要做两次完整 block（reference + conditioned），5 层 + 可训练副本；IT6 1.724B；单卡 RTX6000 可跑但重。C 变体可以复用冻结 Wan 的 reference，只多一次带 read 更新的 conditioned，参数/显存更低。

### 2.3 一个容易被忽略的点：`g=1.0` 时最终输出就是 conditioned

如果 `reference=F`（冻结 Wan）、`g=1.0`、`output=identity`，则：

```
x_out = F + (F_r − F) = F_r
```

也就是说，差分只是把“conditioned block 输出”重参数化；它不会自动让结果更接近 base。**差分的价值在于“conditioned 是相对 base 的小更新”**：read 更新零初始化、幅度小，`F_r ≈ F`，所以 `x_out ≈ F`，base 的颜色/质量保留；物理效果来自小的 `F_r−F`。如果 read 更新很大，`F_r` 远离 `F`，`g=1.0` 也会伤画质；`g=1.5` 更甚。因此“差分有效”的前提是**小 read 更新 + 冻结 reference + g=1.0**，而不是任意差分。

---

## 3. 现有证据：差分是“写视频特征”里最好的，但不够

| 模型 | 40 例 SA/PC/Joint | 60 例 SA/PC/Joint | 600 SA/PC/Joint | 关键消融 |
|---|---|---|---|---|
| IT2（差分 + 256 C + PWCA） | 3.150 / 3.725 / **11** | 3.050 / 3.750 / **14** | 27.5 / **65.0** / **23.3** | PWCA off: 3.200/3.600；60 Joint 15 > 14 |
| IT3（差分 + V 写） | 3.075 / 3.800 / 9 | 2.983 / **3.833** / 12 | 26.17 / 61.83 / 22.17 | C 塌缩；600 PC 低于 IT2 |
| IT6（差分 + 逐词 C） | 3.125 / 3.775 / 8 | 3.017 / 3.800 / 10 | — | normal16 2.9375/3.8125/2 < off 3.1875/3.875/4 < swapped 3.0625/4.0/3 |
| IT6.3（routing/full-video/detail） | 3.175 / 3.550 / 9 | 3.083 / 3.617 / 12 | — | normal16 3.3125/3.8125/5 > off 3.25/3.75/4；但 swapped 3.3125/3.875/5 ≥ normal；40/60 PC 低 |
| IT6.4（direct，无差分） | 2.975 / 3.800 / 7 | 2.883 / 3.767 / 10 | — | normal 全输 swapped/local_off/reasoning_output_off/off |
| ProPhy | — | — | 32.0 / 65.0 / 26.5 | — |

读法：

1. **差分 > direct**：IT6 的 40 SA 3.125 / PC 3.775 / Joint 8 vs IT6.4 2.975/3.800/7；IT6 的 60 也更高。IT6.4 的偏红/SA 崩是 direct 的结构问题；差分至少没有把它变成大崩坏。
2. **差分能摸到 ProPhy 的 PC**：IT2 600 PC=65.0，与 ProPhy 持平；但 SA 27.5 vs 32.0、Joint 23.3 vs 26.5，没有“全面超过”。
3. **差分没有解决 Joint/SA 的 40/60 目标**：IT2 的 40 Joint 11 < 13、60 PC 3.750 < 3.85、SA 3.050 < 3.25；IT3 的 60 PC 3.833 最高，但 600 PC 61.83 < 65；没有任何模型达到 40 的 3.85/3.25/13。
4. **差分不是充分条件**：IT6 的 normal16 输给 off/swapped；IT2 的 PWCA off 在 60 Joint 15 > normal 14，说明“条件分支”并不稳定地带来收益；IT6.3 的 normal16 > off 是唯一正面配对，但 swapped ≥ normal，且 40/60 PC 低、画质问题多。
5. **现有比较不是干净 A/B**：IT2/IT3/IT6/IT6.4 的 C（256 槽/逐词/源词）、PWCA、V 写、TAR、损失、数据（1600/2400）、步数（400/600）都不同；不能把差异全部归因于差分算子。IT6 vs IT6.4 是间接证据（direct 更差），但不排除 C/TAR/损失/数据的混淆。

---

## 4. 什么条件下差分“可能有效”

把现有失败拆成必要条件，差分要有效至少需要：

1. **冻结 Wan reference**：`reference` 是原生 Wan block（共享 base 权重/LoRA），不是 `self.native` 可训练副本；`conditioned` 是同一份 Wan + 零初始化 read 更新（Q/K/FFN 小更新）。这样 `delta` 才是“物理 read 相对 Wan 的变化”，base 的颜色/质量在 `delta` 内相消。
2. **`g=1.0` 或可学习 scale 初始 1.0**：不要 1.5 外推；最终输出 = conditioned = base + 小 read 效果。若担心物理强度不够，让 scale 自己学，而不是固定 1.5。
3. **小 read 更新**：`query_update/key_update/ffn_update` 零初始化；`read_norm`；read 的幅度受控（不是靠 clamp/gate，而是零初始化 + 小学习率 + read 结构）。`F_r ≈ F` 是“不伤画质”的前提。
4. **read 有语义对齐**：逐词 C（不是 256 槽塌缩）、`read_matching` 或等价的 read 对齐、`swapped` 必须变差；否则差分只会学成“read 统计量 → 扰动”，normal 打不过 swapped。
5. **训练信号/条件压力**：FM/tail 本身不强迫使用 read。若不加 FM margin/4 arm/caption-drop（你已否决），read 仍可能被忽略；差分只能保证“不被使用时回到 base”，不能保证“被使用”。这是差分算子的上限，不是实现 bug。
6. **消融可归因**：`off`（base）、`read=0`（delta=0）、`swapped`（错 reasoning）、`local_off`、`ffn_condition_off` 必须同 checkpoint、同 prompt/noise、配对报告；normal 必须 ≥ 这些控制，否则差分无效。

---

## 5. 建议的干净 A/B（如果还要保留物理块）

同一份 C/read、同一 1600 条、400 步、同一控制集，只改“写入方式”：

| 变体 | 写入 | 预期 |
|---|---|---|
| A | `x + reason`（IT6.4 direct） | 偏红/SA 最差 |
| B | 可训练副本差分 + `g=1.5`（IT6） | 比 A 稳；normal 仍可能 ≤ off/swapped |
| C | 冻结 Wan reference 差分 + `g=1.0` + 零初始化小 read 更新 | 偏色/SA 最稳；若 normal > off/swapped，差分有效 |
| D | text-side route（不写视频，FRTC-Route） | 最安全的对照；若 C ≈ D，没必要写视频 |

- 关键比较：C vs B（reference 是否冻结/1.0 vs 1.5）；C vs A（差分 vs direct）；C vs off/swapped（是否被使用）；C vs D（写视频是否值得）。
- 如果 C 在 SA/偏色上 ≥ B ≥ A，但在 PC/Joint 上仍 ≤ off/swapped：差分本身有效（不伤画质），但 read/训练无效；问题不在差分。
- 如果 C ≈ off/swapped 且 C ≈ D：写视频的差分没有额外收益；直接选 D（text-side route），不要再堆物理块。
- 如果 C > off/swapped 且 C > D：差分值得保留；再打 40/60/600。

成本：A/B/C 三次 400 步（B 最重 1.724B；C 可复用冻结 Wan reference，参数更低；A 最轻）；单卡 RTX6000 可跑，但要排期。若只能跑一次，优先 C + D 两个对照，而不是再跑一个 B 的变体。

---

## 6. 最终判断

- **“物理块与 Wan 块差分”这个操作本身是合理的，且是现有写视频特征方案里最有理论依据的**：它是条件差分，read 为零时为零，能抵消公共路径，方差低，可归因。
- **但现有证据不能证明它已经有效**：IT6 的 normal16 输给 off/swapped；IT2 的 40/60 目标未达、600 只是 PC 追平 ProPhy；IT6.4 的 direct 更差；现有差分还是“可训练副本 + 1.5 外推”，不是干净的 Wan 差分。
- **它可能有效的形式是 C：冻结 Wan reference + g=1.0 + 零初始化小 read 更新 + 逐词 C/read_norm/read_matching**；这还没被干净测试。
- **它的上限由 read 语义/训练信号决定**：差分只能保证“read 不被使用时回到 base”，不能保证“read 被使用”。在你不允许 FM margin/4 arm/caption-drop 的前提下，如果 C 仍然 normal ≤ off/swapped，继续换差分形式没有意义；应转向 text-side route（FRTC-Route）或承认数据/基座上限。
- 40 的 3.85/3.25/13、600 全面超过 ProPhy：差分不保证；现有最好 IT2 是 40 3.150/3.725/11、60 3.050/3.750/14、600 27.5/65.0/23.3。差分能把 PC 摸到 ProPhy，但 SA/Joint 的差距不是差分算子能补的。

---

## 7. 一句话

差分（conditioned − reference）是“写视频特征”里最合理的一种：它把物理 read 变成相对 Wan 的条件残差，read 为零时为零，能消掉公共色偏/噪声；但现有 IT2/IT3/IT6 用的是“可训练副本 + 1.5 外推”，不是真正的 Wan 差分，且 normal 仍打不过 off/swapped。**它可能有效，但需要 C 版本（冻结 Wan + g=1.0 + 小 read 更新）的干净 A/B 才能证明；如果 C 仍无效，瓶颈在 read/训练，不在差分。**
