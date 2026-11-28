"""Refresh a concise Chinese analysis from existing reviewed results only."""
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    fixed = read("original1600_400_fixed40_results.json")["summary"]
    full = read("original1600_400_fixed60_results.json")["summary"]
    main_visual = read("paired_visual_review.json")["modes"]
    original_visual = read("original1600_400_paired_visual_review.json")["modes"]
    all_controls_complete = all(
        (HERE / f"{prefix}paired_{mode}_results.json").exists()
        and len(coverage.get(mode, {})) == 16
        for prefix, coverage in [("", main_visual), ("original1600_400_", original_visual)]
        for mode in ("off", "reasoning_swapped", "source_mean_values")
    )
    pipeline_status = (
        "两项授权任务的40/60评分、三组配对16评分及抽帧分析均已完成；等待用户指示。"
        if all_controls_complete else
        "600步任务的40/60及三组配对16评分和抽帧分析已完成；原1600条400步任务剩执行值均值控制正在继续。"
    )
    next_action = (
        "已完成授权训练评测与本轮中文分析，保留全部权重、缓存、日志、视频和原始分数；按用户要求等待指示。"
        if all_controls_complete else
        "继续完成已经授权的配对16与中文分析，保留全部权重、缓存、日志、视频和原始分数；完成后等待指示。"
    )
    rows = ["版本                         40例 SA / PC / Joint       60例 SA / PC / Joint"]
    for key, label in [("native", "同协议原生"), ("IT3", "IT3"), ("IT6", "IT6"),
                       ("IT6.4", "IT6.4"), ("IT7_600", "IT7 600步/2400条"),
                       ("IT7_400_original1600", "IT7 400步/原1600条")]:
        a, b = fixed[key], full[key]
        rows.append(f"{label:<24} {a['sa_mean']:.3f} / {a['pc_mean']:.3f} / {a['joint_count']:2}       {b['sa_mean']:.3f} / {b['pc_mean']:.3f} / {b['joint_count']:2}")
    controls = []
    for title, prefix, coverage in [("主600步/2400条", "", main_visual),
                                     ("追加400步/原1600条", "original1600_400_", original_visual)]:
        controls.append(title + "，均与自己的normal固定16例比较：")
        for mode in ("off", "reasoning_swapped", "source_mean_values"):
            path = HERE / f"{prefix}paired_{mode}_results.json"
            viewed = len(coverage.get(mode, {}))
            if not path.exists():
                controls.append(f"  {mode}: 完整评分未汇总，已抽帧审阅{viewed}/16组。")
                continue
            data = read(path.name)
            normal = data.get("normal16_summary", data.get("normal"))
            control = data.get("control_summary", data.get(mode))
            controls.append(f"  {mode}: SA{control['sa_mean']:.4f} / PC{control['pc_mean']:.4f} / Joint{control['joint_count']}，"
                            f"相对normal ΔSA{control['sa_mean']-normal['sa_mean']:+.4f} / ΔPC{control['pc_mean']-normal['pc_mean']:+.4f} / ΔJoint{control['joint_count']-normal['joint_count']:+d}；已审阅{viewed}/16组。")
    report = f"""R20IT7 当前结果与问题分析
更新：{datetime.now(timezone.utc).isoformat()}
状态：整体目标未达成；{pipeline_status}此文件按已有结果更新，不是新版本设计或训练提交。

一、先看结论
两版IT7都超过40例PC数值门槛，但SA、Joint和真实画面没有共同改善。主体消失、近空画面、网格/条纹、人体与工具结构错误、过程缺少初态或结果仍严重。当前证据不支持据PC高分定稿，更没有ALL600/HARD180超过ProPhy的证据；全量评测按要求暂缓。
追加任务严格为原1600条、有效batch4、200+200步，Search71994/Run73871；原ID/顺序与400次更新已核实。另一个Search71948/Run73825是此前授权的2400条、200+400步。二者不能混算，也不能将差异直接归因为某一个数据或训练因素。

二、同协议评分
{chr(10).join(rows)}
固定40目标PC≥3.85、争取3.9，SA≥3.25、Joint≥13。原1600条版本SA差0.575、Joint差7例；600步版本SA差0.450、Joint差7例。
完整60里，原1600条有37例PC通过而SA不通过，600步版本有39例。两个任务前40分数在完整60中均未改变。历史版本训练预算、数据与架构不同，以上是结果比较，不是单因素消融。
采样口径：81帧、480×832、24fps、50步shifted Euler、shift5、IT6两路CFG5、seed42、每例固定噪声且不挑样；Joint为SA与PC均≥4的例数。

三、条件有效性：有影响，尚未证明正确内容的稳定收益
{chr(10).join(controls)}
主600步正常固定16为SA3.0000/PC4.2500/Joint3。换无关reasoning后PC均值不变，但有3例升、3例降、10例相同；视频也会变化，因此不能写成“reasoning完全没被使用”。同时Joint由3变5，正确条件没有得到稳定的整组收益。
正确条件存在部分可见好处：主600步025有上滚回落、无关条件近乎静止；017保留较多单轮车线索；015有更多出水线索。但主体、接触、结果与材质仍常不正确，不能把这几处收益扩大为整体因果能力。
原1600条正常固定16为SA2.6875/PC4.1250/Joint2；无关reasoning为SA3.1250/PC3.9375/Joint1。正确条件在这组PC高0.1875、Joint多1，却使SA低0.4375。逐例SA有9例无关条件更高、2例更低、5例相同；PC有3例无关条件更高、5例更低、8例相同。这是部分PC收益与语义损伤并存，不能写成“同分、完全没用”，也没有解决正确推理带来共同改善的目标。026换无关内容反而恢复两人及拉绳；027正确内容外观较自然；025两个条件都有运动，但上滚起点、外力和材料仍不完全符合。
off保留本checkpoint训练后的LoRA，不能当成官方原生。swapped替换整份来源特征，也带着供体request的编码语境；它不是固定原request后只改一条因果句的实验。
source_mean_values给每层广播本条reasoning的平均执行值。所有词V相同时，sum(a_ij*mean(V))=mean(V)，K虽仍计算，选择作用已从read中抵消；最终FFN响应仍随当前画面变化。因此它比较逐位置内容选择与均值广播，不等于完全删除reasoning，也不能独立证明正确因果语义优于无关语义。
均值操作还会改变执行值的分布与幅值，属于训练时未必见过的干预；不能只用这个对照的严重崩坏证明正常条件按字面理解了因果内容。需要把它与正常条件本身的过程质量、无关reasoning对照分别解释。
600步的均值控制SA2.5000/PC4.3750/Joint2，相对正常SA低0.5000、PC反高0.1250、Joint少1。16例中8例SA下降、其余相同，抽帧可见002/004/025/027/034/038等的主体、材质或动作退化。逐词读取对外观有实际作用，但均值控制画面更差仍能得到更高PC，再次说明PC高分不能单独证明物理执行有效。
原1600条均值控制SA2.6250/PC4.1875/Joint3，相对正常SA低0.0625、PC高0.0625、Joint多1。009/013/024出现明显紫红色块和结构损伤，PC仍分别4→5、3→4、3→5；另一方面010恢复初始水洼、015恢复桨叶和提桨线索、025仍有上升回落。因此它既不是逐例相同，也不是逐词读取全面胜出的证据。实际内容质量、物理过程与评分必须分别判断。

四、画面证据与评分盲点
两项任务的正常60例均已按时间顺序抽帧查看，部分短动作加密；这是逐例记录，不是逐帧无缺陷认证。
原1600条004/006/014/019/030/034/040/042/054/056/058等出现主体缺失、近空画面或目标动作不可辨；003/036/037人体异常；020动作起初已近完成；024没有清楚先撞后损；026缺两人；035纹理噪声严重；039缺完整作用对象；059细杆交叉而无清楚投掷；060缺均匀涂覆结果。不能仅归咎于扩充2400条，因为原1600条也出现这些问题。
保留真实局部收益：原1600条008弹跳、021滑板与腿、025上滚回落、027圆面团、028手与硬币、038涂漆、041双泳者、046工具靠近螺栓、050砸下收回等有部分改善。048本来要求静止，不能因不运动判失败。部分画面局部改进与整体目标失败可以同时成立。
原1600条off已查看的多例恢复手、尺子、工人、瓶子或昆虫细节；但002仍不弯、004裂纹线位置错误、009工具不对、010水未吸干、013盖钳混合、015船板代替桨。017关闭后又变双轮车，说明关闭不是统一解决方案。完整配对结论须以全16评分与画面共同判断。
官方本地评分代码对SA传入caption，对PC没有传入caption，只询问视频是否符合物理规律。因而PC不直接验证指定动作是否完成。原1600条60例中18例PC5且SA≤2；036即使SA4/PC4，人体也有明显分叉结构。这不是已发现聚合改分，而是评分无法替代内容/过程/解剖质量核验。

五、实现与设计之间真正需要面对的问题
1. 同层FFN相减不是对视觉损伤的保证。实际物理响应为gW2[GELU(b+W1*read)-GELU(b)]；加回原生响应后，整体等价于对同层FFN输入施加read（忽略精度舍入）。FFN权重来自原生、不另造自由外观MLP，不等于它不会改颜色、主体或结构。这符合本次已接受的调制设计，不能包装成新发现的接线bug。
2. 来源隔离、bias去除、零初始化和第一步梯度接通，仅证明路径成立。共享内容仍能经F(h+common)-F(h)产生随画面变化的修正；“不同位置修正不同”本身不是使用具体因果内容的证据。
3. 回读监督接在FFN之前的实际attention读出，不是作用后的物理结果。末20次更新中，600步任务回读误差约0.9928，原1600条约1.0029；相对全零参照改善约1.76%和0.21%，且均高于利用目标词均值的oracle参照。它没有提供强的逐词内容恢复证据；oracle不是可部署模型，也不证明实际读出必然是常量。
4. 目前off/swapped说明物理分支与视觉、语义、动作之间尚未形成稳定正向配合。不能再用“单FFN有预训练基础”“Qwen进入V”“保持原生主干”或小残差比例代替生成证据，也不能把增加损失名称算作解决了过程。

六、仍未解决或未验证
正确reasoning对整组SA/PC/Joint和完整动作的稳定净收益；高运动人体/工具结构；自然颜色与细粒度材质；主体持续存在；初态—作用—结果连贯性；同协议40/60所有目标联合达标；ALL600/HARD180超过ProPhy。
{next_action}当前结果不支持将目标标记完成，也不授权自动增加训练版本。
调度观察限制：两项运行的父流程均已写出requested_pipeline_complete_visual_review_pending，全部授权分数文件及逐例分析现已齐全；Determined CLI登录失效，尚不能从调度端重新确认终态和显卡已释放。已请求用户在本机恢复登录，未因观察失败重启或重复提交任务。

证据入口
original1600_400_fixed40_results.json / original1600_400_fixed60_results.json及对应逐例CSV
full60_results.json / case_notes_zh.json / original1600_400_review.json
paired_*_results.json / original1600_400_paired_*_results.json（只有完成的控制才有结果）
paired_visual_review.json / original1600_400_paired_visual_review.json
source_cycle_reference.json；冻结提交physical_content/source_response.py与sampling.py
INTERIM_RESULTS.zh.txt为分时记录；本文件为当前综合口径。
"""
    (HERE / "RESULTS.zh.txt").write_text(report)
    print(json.dumps({"report": str(HERE / "RESULTS.zh.txt"),
                      "main_control_visual_coverage": {k: len(v) for k, v in main_visual.items()},
                      "original_control_visual_coverage": {k: len(v) for k, v in original_visual.items()},
                      "overall_target_achieved": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
