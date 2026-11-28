"""Launch the fixed WMB70 T2V suite on all GPUs of one Determined trial.

The parent process does not load a video model.  It starts one worker per
allocated CUDA device, waits for all 70 videos, then runs the unchanged
official WorldModelBench judge and writes a summary.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

PHYSICAL_KEYS = ("newton", "mass", "fluid", "penetration", "gravity")
COMMON_KEYS = ("framewise_quality", "temporal_consistency")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("r20it9b", "native"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=common.CHECKPOINT)
    parser.add_argument("--world", type=int, default=None)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def visible_devices(world: int | None) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    devices = [part.strip() for part in visible.split(",") if part.strip()]
    if not devices:
        devices = [str(index) for index in range(torch.cuda.device_count())]
    if not devices:
        raise RuntimeError("No CUDA device is visible to the WMB70-T2V launcher")
    if world is None:
        world = len(devices)
    if world < 1 or len(devices) < world:
        raise RuntimeError(f"Requested {world} workers but only {len(devices)} devices are visible")
    return devices[:world]


def run_workers(args, devices: list[str], output: Path) -> None:
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    processes = []
    for rank, device in enumerate(devices):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = device
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["OMP_NUM_THREADS"] = "4"
        env["TOKENIZERS_PARALLELISM"] = "false"
        command = [sys.executable, "-u", str(HERE / "worker.py"),
                   "--model", args.model, "--rank", str(rank), "--world", str(len(devices)),
                   "--output", str(output), "--checkpoint", str(args.checkpoint)]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        log_path = logs / f"worker_{rank}.log"
        stream = log_path.open("a")
        print(json.dumps(dict(stage="spawn_worker", rank=rank, device=device,
                              log=str(log_path))), flush=True)
        processes.append((rank, subprocess.Popen(command, env=env, cwd=str(HERE),
                                                 stdout=stream, stderr=subprocess.STDOUT), stream))
    failures = []
    for rank, process, stream in processes:
        code = process.wait()
        stream.close()
        print(json.dumps(dict(stage="worker_exit", rank=rank, code=code)), flush=True)
        if code != 0:
            failures.append(rank)
    if failures:
        for rank in failures:
            log_path = logs / f"worker_{rank}.log"
            print(f"----- worker {rank} tail -----", flush=True)
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-80:]), flush=True)
        raise RuntimeError(f"WMB70-T2V worker(s) failed: {failures}")


def write_judge_context(cases: list[dict], output: Path) -> Path:
    context = output / "judge_context"
    context.mkdir(parents=True, exist_ok=True)
    records = [case["official_record"] for case in cases]
    (context / "worldmodelbench.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    return context


def run_judge(args, cases: list[dict], output: Path, device: str) -> Path:
    videos = output / "videos"
    expected = {case["output_filename"] for case in cases}
    actual = {path.name for path in videos.glob("*.mp4")}
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(f"missing {len(missing)} generated videos: {missing[:5]}")
    context = write_judge_context(cases, output)
    result = output / "worldmodelbench_results"
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONPATH"] = str(common.BENCH / "WorldModelBench/VILA")
    command = [str(common.VILA_PY), str(common.OFFICIAL_EVAL),
               "--judge", str(common.JUDGE), "--video_dir", str(videos),
               "--model_name", args.model, "--save_name", str(result)]
    print(json.dumps(dict(stage="judge_start", command=command)), flush=True)
    with (logs / "judge.log").open("a") as stream:
        subprocess.run(command, cwd=str(context), env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    return result.with_suffix(".json")


def summarize(raw_path: Path, cases: list[dict], args) -> dict:
    raw = json.loads(raw_path.read_text())
    preds, accs = raw["preds"], raw["accs"]
    if len(preds) != len(cases):
        raise ValueError(f"judge returned {len(preds)} predictions for {len(cases)} videos")
    if [len(accs[k]) for k in ("instruction", "physical_laws", "common_sense")] != [70, 350, 140]:
        raise ValueError("judge answer counts differ from 70/350/140")
    rows = []
    for index, case in enumerate(cases):
        rows.append(dict(
            id=case["id"], domain=case["domain"], subdomain=case["subdomain"],
            instruction=accs["instruction"][index],
            physical_laws=accs["physical_laws"][index * 5:(index + 1) * 5],
            common_sense=accs["common_sense"][index * 2:(index + 1) * 2]))

    def summary(values):
        count = len(values)
        instruction = sum(v["instruction"] for v in values) / count
        physical = [sum(v["physical_laws"][i] for v in values) / count for i in range(5)]
        common = [sum(v["common_sense"][i] for v in values) / count for i in range(2)]
        return dict(
            count=count, instruction_mean=instruction,
            physical_sum=sum(physical), common_sense_sum=sum(common),
            total_score=instruction + sum(physical) + sum(common),
            physical=dict(zip(PHYSICAL_KEYS, physical)),
            common_sense=dict(zip(COMMON_KEYS, common)))

    domains = sorted({case["domain"] for case in cases})
    out = dict(
        model=args.model,
        subset="wmb70_t2v_81f_24fps",
        source_cases=str(common.WMB_PROTOCOL),
        judge=str(common.JUDGE),
        official_source=str(common.OFFICIAL_EVAL),
        cot=False,
        prompt_rule='official WMB: text_first_frame + " " + text_instruction',
        scoring="Official default prompts/parsing; instruction0..3 + physical0..5 + commonsense0..2 = total0..10",
        full_benchmark_score=False,
        overall=summary(rows),
        domains={domain: summary([row for row in rows if row["domain"] == domain])
                 for domain in domains},
        cases=rows)
    return out


def main():
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    devices = visible_devices(args.world)
    cases = common.load_wmb_cases()
    started = time.time()
    try:
        run_workers(args, devices, output)
        if args.skip_judge:
            status = dict(status="generation_complete_judge_skipped", model=args.model,
                          devices=devices, cases=len(cases),
                          elapsed_seconds=time.time() - started)
        else:
            raw_path = run_judge(args, cases, output, devices[0])
            summary = summarize(raw_path, cases, args)
            (output / "worldmodelbench_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
            status = dict(status="completed", model=args.model, devices=devices,
                          cases=len(cases), judge_result=str(raw_path),
                          summary=str(output / "worldmodelbench_summary.json"),
                          elapsed_seconds=time.time() - started)
    except Exception as error:
        status = dict(status="failed", model=args.model, devices=devices,
                      error=repr(error), elapsed_seconds=time.time() - started)
        (output / "pipeline_status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        raise
    (output / "pipeline_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
