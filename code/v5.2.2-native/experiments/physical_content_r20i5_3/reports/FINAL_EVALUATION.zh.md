# R20IT5.3 与 IT5.2 评测结论

IT5.3 的 400 步训练、固定 40 例及三组 16 例配对评测已完成（71038／72915）。相较原生 Wan 三项分数都有小幅提高，固定 40 例仍差 PC 0.150、SA 0.125 和 Joint 3 例。抽帧对照确认仍有主体消失、动作未完成和预期状态变化缺失，实际画面与物理过程没有共同达标。完整 60 例及全量 600／困难 180 例仍缺实测结果。

| 固定 40 例，T2V seed42 | SA | PC | Joint |
| --- | ---: | ---: | ---: |
| 原生 Wan | 3.025 | 3.625 | 9/40 |
| IT3 | 3.075 | 3.800 | 9/40 |
| IT5 修订版 | 3.125 | 3.525 | 10/40 |
| IT5.2 | 3.075 | 3.575 | 8/40 |
| IT5.3 | 3.125 | 3.700 | 10/40 |
| 本轮目标 | ≥3.250 | ≥3.850 | ≥13/40 |

IT5.3 相对原生 PC 提高、持平、下降各 8、24、8 例。净增 3 个 PC 分中，VP014、VP030、VP040 三例各加 2 分。抽帧中仍未清楚看到水球同步爆裂、雪球空中破碎和软表面受撞击，其余 37 例的 PC 合计减少 3 分。VP015 划桨抬起与滴水更清楚，SA、PC 均从 3 升到 4，是相较原生新增的唯一 Joint 通过例。[逐例评分比较](./matched40_score_review.json) · [抽帧与视频路径](./early_visual_review/matched_visual_findings.json)

| 固定 16 例 | SA | PC | Joint |
| --- | ---: | ---: | ---: |
| IT5.3 正常 | 3.2500 | 3.9375 | 6/16 |
| IT5.3 关闭物理 | 3.1875 | 3.7500 | 4/16 |
| IT5.3 无关 reasoning | 3.3750 | 4.0000 | 6/16 |
| IT5.3 关闭 C 的视频上下文回读 | 3.3125 | 3.9375 | 7/16 |
| IT5.2 正常 | 3.1250 | 3.8750 | 4/16 |
| IT5.2 关闭物理 | 3.1875 | 3.8125 | 3/16 |
| IT5.2 无关 reasoning | 3.1875 | 3.8125 | 4/16 |
| IT5.2 两路联合 CFG＝5 | 3.1875 | 3.6250 | 4/16 |

IT5.3 正常对关闭物理的 PC 平均提高 0.1875，5 例改善、9 例持平、2 例下降。VP015 的抬桨滴水相较关闭物理也更清楚。VP004 关闭物理时能辨认手和尺子，开启后尺子逐渐消失，两种设置的 SA 都是 2，PC 都是 4。VP034 的新增 Joint 来自 SA 3→4，PC 仍是 5，抽帧很难判断气球是否因充气明显扩张。共有原生视觉值可以使物理分支无法直接替换这些值，但改变读取关联仍会改变后续生成内容。已观察到的主体丢失说明此设计没有解决物理写入损伤。[VP004 配对](./early_visual_review/VP004_no_c_vs_it53.jpg) · [VP015 配对](./early_visual_review/VP015_no_c_vs_it53.jpg) · [VP034 配对](./early_visual_review/VP034_no_c_vs_it53.jpg)

IT5.3 的无关 reasoning 没有拉低 PC 或 Joint，关闭 C 的上下文回读也没有损失 PC。这组结果支持物理通路影响生成，尚未验证正确 reasoning 带来可重复的额外收益，也没有观察到这组样本中开启回读的综合优势。IT5.3 相比 IT5.2 同时改了执行结构、训练 dropout 和推理引导，版本之间的分差无法拆到单一变量。IT5.2 的同权重配对显示，在 IT5.2 上直接切成两路联合 CFG＝5，PC 从 3.875 降到 3.625。IT5.2 主评测中前 19 条来自原 RTX6000，后 21 条在 ada-48g 续生成。沿用同一检查点、噪声和推理配置，配对分差需考虑设备差异。

本轮抽帧用于核对具体物理过程和主体损伤，覆盖已举出的案例，对全 40 例的完整运动、材质纹理和崩坏率没有做逐视频认证。固定 40 例评分采用同一历史子集口径。与 ProPhy 同协议的全量 600 与困难 180 通过率仍缺证据。

补充抽查比较了同一检查点、提示和噪声下的四种条件。VP004 的尺子在正常、无关 reasoning 和关闭上下文回读时都在后段淡出，关闭整个物理通路时仍然可辨认。无关 reasoning 来自乒乓球拍击球的 VP005，这一组的 PC 还从 4 升到 5。替换 reasoning 或单独关闭回读都无法解除这例主体损伤。[VP004 四条件抽帧](./early_visual_review/VP004_four_conditions.jpg)

VP015 的抬桨和滴水在正常条件、换用 VP016 的探针触碰昆虫 reasoning，以及关闭上下文回读时均可见。三组都是 SA 4、PC 4，关闭整个物理通路时均为 3。两例一好一坏的生成变化都在替换 reasoning 后保留，因此只能把观察到的影响归到开启物理通路这一干预。单凭这两例无法定位到具体注入层，也无法判断全样本对 reasoning 的敏感度。[VP015 四条件抽帧](./early_visual_review/VP015_four_conditions.jpg)

逐条查看两例 `planned.json` 中实际传入的分析后，VP004 原分析包含受力、起裂和扩展，也额外断言尺子会分离并永久变形，这超出了原提示。替换后的 VP005 分析只描述球拍、球和碰撞，尺子仍按近似时序淡出，因此无法用原分析独有的“分离”描述解释该缺陷。VP015 原分析保留了桨叶带水、抬升和回滴的顺序，但把划手手臂抬升归因于水阻力，这一因果缺少依据。这里的配对比较的是与请求匹配的缓存分析和别例分析，两者都未经过物理真值认证。以后引用结果时，应把“未观察到匹配缓存带来额外收益”与“已验证准确的推理没有收益”区分开。

- [IT5.3 固定 40 例评分](/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i5_3/inference_outputs/r20it5_3_visual_read400/step0400_seed42/videophy40/scores.json) · [IT5.3 配对结果](/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i5_3/inference_outputs/r20it5_3_visual_read400/step0400_seed42/paired_summary.json)
- [IT5.2 固定 40 例评分](/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i5_2/inference_outputs/r20it5_2_threeway400/step0400_seed42/videophy40/scores.json) · [IT5.2 配对结果](/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i5_2/inference_outputs/r20it5_2_threeway400/step0400_seed42/paired_summary.json)
