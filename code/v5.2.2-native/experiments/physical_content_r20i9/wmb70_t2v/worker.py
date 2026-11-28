"""Generate one shard of the fixed WMB70 T2V suite.

Run under ``tools/runtime_python.sh`` with exactly one visible GPU.  The
launcher starts one worker per Determined slot; each worker handles
``index % world == rank``.  R20IT9-B generates its physical reasoning online
with the frozen local Qwen at the start of this worker, then uses the exact
checkpointed Wan2.2-TI2V-5B runtime.  The native branch is the same official
Wan2.2-TI2V-5B model with no project weights or physics.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("r20it9b", "native"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=common.CHECKPOINT)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"each WMB70-T2V worker requires exactly one visible GPU, "
                           f"found {torch.cuda.device_count()}")
    if args.model == "native":
        name = torch.cuda.get_device_name(0)
        normalized = "".join(c for c in name.upper() if c.isalnum())
        capacity = torch.cuda.get_device_properties(0).total_memory
        allowed = ("RTXA6000", "RTX6000ADA", "L40S", "RTX4090", "A100")
        if (torch.cuda.device_count() != 1 or capacity < 22 * 2 ** 30
                or not any(token in normalized for token in allowed)):
            raise RuntimeError(f"native WMB70-T2V requires one authorized 40/48GB GPU, found {name}")
        device_name = name
    else:
        from experiments.physical_content_r20i7.runtime import gpu_guard
        device_name = gpu_guard()
    torch.set_num_threads(4)
    torch.manual_seed(common.NOISE_SEED)
    torch.cuda.manual_seed_all(common.NOISE_SEED)

    cases = common.load_wmb_cases()
    if args.limit is not None:
        cases = cases[:args.limit]
    shard = [case for case in cases if case["index"] % args.world == args.rank]
    output = args.output.resolve()
    videos = output / "videos"
    metadata = output / "meta"
    videos.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(stage="shard_start", model=args.model, rank=args.rank,
                          world=args.world, cases=len(shard), gpu=device_name)), flush=True)

    # The checkpoint's runtime configuration is the single source of truth for
    # both the evaluator and the native baseline paths.
    from experiments.physical_content_r20i9.infer import checkpoint_config
    record = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    del record
    if cfg["task"] != "t2v" or Path(cfg["paths"]["wan_checkpoint"]).name != "Wan2.2-TI2V-5B":
        raise ValueError("WMB70-T2V requires the declared Wan2.2-TI2V-5B T2V recipe")

    started = time.time()
    prepared = common.prepare_inputs(
        shard, cfg, want_reasoning=(args.model == "r20it9b"))

    from physgen_native.decoder import VideoDecoder
    from experiments.physical_content_r20i7.infer import write_video
    from experiments.physical_content_r20i9.sampling import sample

    if args.model == "r20it9b":
        from experiments.physical_content_r20i9.physical_content.factory import build_runtime
        record = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model, tokenizer = build_runtime(cfg)
        model.load_learned_checkpoint(record["model"])
        del record
        mode = "normal"
    else:
        from experiments.physical_content_r20i9.physical_content.factory import _load_wan
        from experiments.physical_content_r20i9.physical_content.native_reference import NativeWanReference
        model = NativeWanReference(_load_wan(cfg, "cuda"))
        tokenizer = None
        mode = "off"
    model.eval().requires_grad_(False)
    decoder = VideoDecoder(cfg).eval()
    policy = common.sampling_policy()

    for position, case in enumerate(shard, 1):
        path = videos / case["output_filename"]
        meta_path = metadata / f"{case['id']}.json"
        if path.is_file() and meta_path.is_file():
            print(f"[skip] {position}/{len(shard)} {case['id']}", flush=True)
            continue
        case_started = time.monotonic()
        prepared_case = prepared[case["id"]]
        text = prepared_case["text"].cuda()
        null_text = prepared_case["null_text"].cuda()
        noise = common.make_noise(case).cuda()
        times = common.video_times()

        if args.model == "r20it9b":
            evidence = common.build_evidence(prepared_case)
            evidence = {k: (v.cuda() if torch.is_tensor(v) else v)
                        for k, v in evidence.items()}
        else:
            evidence = {"relations": [""]}
        null_evidence = {"relations": [""]}

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, noise, evidence, null_evidence, text, null_text,
                            policy, video_times=times, target_request=case["prompt"],
                            tokenizer=tokenizer, mode=mode)
        if args.model == "native":
            # 24GB fallback: release the 5B denoiser before the VAE decode.
            model.to("cpu")
            torch.cuda.empty_cache()
        with torch.no_grad():
            frames = decoder(latent)
        if args.model == "native":
            model.to("cuda")
        if tuple(frames.shape) != (common.NUM_FRAMES, 3, common.HEIGHT, common.WIDTH):
            raise ValueError(f"unexpected decoded shape {tuple(frames.shape)}")
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        write_video(rgb, path, common.FPS)
        seconds = time.monotonic() - case_started
        meta = dict(
            model=args.model, rank=args.rank, world=args.world, case=case["id"],
            domain=case["domain"], subdomain=case["subdomain"],
            prompt=case["prompt"], reasoning=prepared_case["relations"],
            seed=(common.NOISE_SEED + case["index"]) % (2 ** 63 - 1),
            frames=common.NUM_FRAMES, fps=common.FPS, width=common.WIDTH,
            height=common.HEIGHT, seconds=seconds,
            checkpoint=str(args.checkpoint) if args.model == "r20it9b" else None,
            online_qwen_reasoning=bool(args.model == "r20it9b"))
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(dict(stage="video_complete", **meta)), flush=True)
        del prepared_case, text, null_text, noise, times, evidence, null_evidence
        del latent, frames, rgb
        gc.collect()
        torch.cuda.empty_cache()

    status = dict(status="completed", model=args.model, rank=args.rank, world=args.world,
                  cases=len(shard), elapsed_seconds=time.time() - started, gpu=device_name)
    (output / f"worker_{args.rank}_status.json").write_text(
        json.dumps(status, indent=2) + "\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
