"""Compare completed official paired16 scores; never generate or rescore."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from compare_original1600 import HERE, ROOT, read, summarize


JOBS = {
    "main600": (71948, 73825, 600, "fresh600_blk96_20261124T113245Z", "", "paired_visual_review.json"),
    "original400": (71994, 73871, 400, "fresh400_1600_blk96_20261124T114241Z", "original1600_400_", "original1600_400_paired_visual_review.json"),
}
IDS = [f"VP{i:03}" for i in (2, 4, 5, 9, 10, 13, 15, 16, 17, 18, 24, 25, 26, 27, 34, 38)]
LIMITS = {
    "off": "Off retains the trained LoRA; it is not official native.",
    "reasoning_swapped": "Donor reasoning features retain donor-request encoding context; this does not isolate a causal clause while holding its encoding request fixed.",
    "source_mean_values": "Each layer broadcasts its per-reasoning mean execution value. Identical values cancel the effect of attention selection on the read, up to rounding. Reasoning's aggregate value remains; actual FFN deltas can still vary with the visual state. This is not a no-reasoning or semantically matched wrong-reasoning control, and it can also change read magnitudes.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=JOBS, required=True)
    ap.add_argument("--mode", choices=LIMITS, required=True)
    args = ap.parse_args()
    experiment, trial, step, run_name, prefix, review_name = JOBS[args.job]
    run = ROOT / "experiments/physical_content_r20i7/runs" / run_name
    evaluation = run / "evaluation"
    control_path = evaluation / "controls" / args.mode / "scores.json"
    if not control_path.exists():
        print(json.dumps({"job": args.job, "mode": args.mode, "status": "official_scores_pending"}))
        return
    normal_path = evaluation / "videophy60/scores.json"
    source, normal_source = read(control_path), read(normal_path)
    manifest = read(control_path.with_name("manifest.json"))
    normal_manifest = read(normal_path.with_name("manifest.json"))
    expected_checkpoint = run / f"step{step:04}.pt"
    assert source["mode"] == args.mode and normal_source["mode"] == "normal"
    for item in (source, normal_source, manifest, normal_manifest):
        assert Path(item["checkpoint"]) == expected_checkpoint
        assert item["revision"] == source["revision"]
    assert manifest["sampling"] == normal_manifest["sampling"]
    assert manifest["evaluation"] == normal_manifest["evaluation"]
    assert manifest["fps"] == normal_manifest["fps"]
    control = {c["id"]: c for c in source["cases"]}
    all_normal = {c["id"]: c for c in normal_source["cases"]}
    assert len(source["cases"]) == 16 and set(control) == set(IDS)
    assert len(manifest["cases"]) == 16 and {c["id"] for c in manifest["cases"]} == set(IDS)
    normal = {i: all_normal[i] for i in IDS}
    nm = {c["id"]: c for c in normal_manifest["cases"]}
    cm = {c["id"]: c for c in manifest["cases"]}
    for i in IDS:
        for key in ("caption", "generation_seed"):
            assert control[i][key] == normal[i][key] == nm[i][key] == cm[i][key], (i, key)
        assert cm[i]["initial_noise"] == nm[i]["initial_noise"], (i, "noise")
        for metric in ("sa", "pc"):
            assert 1 <= control[i][metric] <= 5 and 1 <= normal[i][metric] <= 5
    ns, cs = summarize(normal), summarize(control)
    for metric in ("count", "sa_mean", "pc_mean", "joint_count"):
        assert abs(cs[metric] - source["summary"][metric]) < 1e-8, metric
    review_path = HERE / review_name
    notes = read(review_path).get("modes", {}).get(args.mode, {}) if review_path.exists() else {}
    pairs = []
    for i in IDS:
        a, b = normal[i], control[i]
        pairs.append({"id": i, "caption": a["caption"],
                      "normal_sa": a["sa"], "normal_pc": a["pc"],
                      "control_sa": b["sa"], "control_pc": b["pc"],
                      "delta_sa": b["sa"] - a["sa"], "delta_pc": b["pc"] - a["pc"],
                      "normal_joint": a["sa"] >= 4 and a["pc"] >= 4,
                      "control_joint": b["sa"] >= 4 and b["pc"] >= 4,
                      "visual_note_zh": notes.get(i, {}).get("summary_zh", "尚未目视审阅")})
    counts = {metric: {"control_higher": [p["id"] for p in pairs if p[f"delta_{metric}"] > 0],
                       "same": [p["id"] for p in pairs if p[f"delta_{metric}"] == 0],
                       "control_lower": [p["id"] for p in pairs if p[f"delta_{metric}"] < 0]}
              for metric in ("sa", "pc")}
    result = {"updated_at": datetime.now(timezone.utc).isoformat(),
              "experiment": experiment, "trial": trial, "mode": args.mode,
              "scope": "Prespecified paired16, own checkpoint, matched prompt/seed/persisted noise/sampling/evaluator; no full40/60 extrapolation.",
              "control_limit": LIMITS[args.mode],
              "scores": {"normal": str(normal_path), "control": str(control_path)},
              "normal16_summary": ns, "control_summary": cs,
              "control_minus_normal": {k: cs[k] - ns[k] for k in ("sa_mean", "pc_mean", "joint_count")},
              "counts": counts, "pairs": pairs,
              "visual_reviewed_count": sum(i in notes for i in IDS),
              "reasoning_benefit_verified": False, "overall_target_achieved": False}
    stem = prefix + "paired_" + args.mode
    (HERE / f"{stem}_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (HERE / f"{stem}_comparison.zh.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps({"job": args.job, "mode": args.mode, "normal16": ns, "control": cs,
                      "difference": result["control_minus_normal"], "counts": counts,
                      "visual_reviewed": result["visual_reviewed_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
