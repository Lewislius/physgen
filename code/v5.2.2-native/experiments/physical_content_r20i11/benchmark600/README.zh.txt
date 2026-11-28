IT11 原提示词600/HARD180评测接口

当前状态：仅完成接口与CPU输入核查，尚未提交或生成。是否开展大评测仍依据正常400步的40/60和真实画面决定；本入口不由现有训练、100步预览或40/60辅助任务自动启动。

模型和输入
--source必须是实际冻结的IT11源目录；生成直接调用其中的factory、checkpoint_config和sample，不另写生成公式，不改变模型配置、权重或两路CFG。仅接受真实400步、1600个训练样本的完整checkpoint。
沿用现有600题的原提示词、完整reasoning、原生语言值、T5文字条件、空条件及42+index的已保存噪声，不生成新reasoning、不加载旧Qwen特征值、不使用图像、真实未来视频或phys_law。
600题按1—4张实际48GB及以上的非H100卡分配完整视频，每题只生成一次。GPU身份在模型加载前检查。训练仍在原BLK单卡，不受本接口影响。

时间和题号
81帧以16fps导出；物理时间为RGB帧号0、4、…、80除以16，最后一帧为5秒，文件总时长81/16秒。旧缓存times约3.33秒仍保留在磁盘，新接口根据实际帧率计算，不覆盖旧缓存，也不改变正在运行的MQ/GT。
原CSV含3397条模型视频记录，按原caption精确文本的首次出现保留600题及其is_hard。新接口逐题核对现有600题与该名单，HARD严格取其中180题，额外生成量为0。
不裁剪提示词末尾空白。PV0271与PV0599的caption只差末尾空格，旧source_id恰好同为PV0368，但它们是两个不同原始条目，is_hard分别为0和1。生成、评分与汇总以独立的PV题号为主键，不用source_id去重。

评分与恢复
使用现有VideoPhy2 AutoEval、32帧、同一prompt/生成参数及官方零分解析回退，保留原始逐题输出；统计SA≥4、PC≥4及同时满足两项的Joint。零分回退数量单独列出，不过滤失败评分。
generate与score分别由既有runtime/评分环境执行。评分不导入Qwen/Wan，也不重复加载训练checkpoint。完整生成与评分会按相同身份复用；所有600题完成后才写总scores.json，HARD180从同一批分数提取。
主入口--stage run在一次最多四卡的分配中依次执行分片生成、分片评分和完整汇总；generate/score/summarize也可分阶段使用。默认stage是preflight，不会默认启动生成。

准备命令示例（不提交GPU任务）
bash tools/runtime_python.sh experiments/physical_content_r20i11/benchmark600/run.py --stage preflight --source <冻结源目录> --checkpoint <真实step0400.pt或其预期路径> --output <独立600评测目录> --count 4 --report <CPU准备报告>

可比性
新接口修正了旧600缓存的时间条件；与旧MQ/GT结果比较时应明确这一差异。旧native600还存在采样器、负提示词等差异，ProPhy论文使用另一底座，均不能作为同一训练模型的逐题因果对照。正式报告同时列清原提示词、分辨率、帧数、帧率、采样器、CFG、种子、底座、解析器和真实画质，不从固定40或准备检查推断大评测达标。

证据
tests/check_benchmark600.py：真实名单、HARD180、空白字符、实际缓存与保存噪声、16fps时间、分片无遗漏、旧完整600/180评分的汇总复算、官方解析器及提交目录复制。
reports/benchmark600_input_checks.json：CPU检查结果。
reports/benchmark600_protocol_preflight.json：冻结生产代码导入与已有3000个缓存文件的准备结果；不是全尺寸推理、生成或质量验证。
