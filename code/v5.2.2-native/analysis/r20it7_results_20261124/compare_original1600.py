"""Summarize existing official scores; does not generate or rescore videos."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z"


def read(path):
    return json.loads(Path(path).read_text())


def summarize(cases):
    rows = list(cases.values())
    n = len(rows)
    return {
        "count": n,
        "sa_mean": sum(c["sa"] for c in rows) / n,
        "pc_mean": sum(c["pc"] for c in rows) / n,
        "sa_pass_count": sum(c["sa"] >= 4 for c in rows),
        "pc_pass_count": sum(c["pc"] >= 4 for c in rows),
        "joint_count": sum(c["sa"] >= 4 and c["pc"] >= 4 for c in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=(40, 60), required=True)
    n = parser.parse_args().count
    score_path = RUN / f"evaluation/videophy{n}/scores.json"
    if not score_path.exists():
        print(json.dumps({"count": n, "status": "official_scores_pending"}))
        return
    source = read(score_path)
    ids = [f"VP{i:03}" for i in range(1, n + 1)]
    own = {c["id"]: c for c in source["cases"]}
    assert len(source["cases"]) == n and set(own) == set(ids)
    assert source["mode"] == "normal" and source["suite"] == f"videophy{n}"
    assert Path(source["checkpoint"]) == RUN / "step0400.pt"
    sources = read(HERE / "full60_results.json")["sources"]
    groups = {"IT7_400_original1600": own}
    used = {"IT7_400_original1600": str(score_path)}
    for name, relative in sources.items():
        path = ROOT / relative
        payload = read(path)
        cases = {c["id"]: c for c in payload["cases"]}
        groups[name] = {i: cases[i] for i in ids}
        used[name] = str(path)
        for i in ids:
            assert cases[i]["caption"] == own[i]["caption"], (name, i, "caption")
            assert cases[i]["generation_seed"] == own[i]["generation_seed"], (name, i, "seed")
    summaries = {name: summarize(cases) for name, cases in groups.items()}
    actual = summaries["IT7_400_original1600"]
    for metric in ("count", "sa_mean", "pc_mean", "joint_count"):
        assert abs(actual[metric] - source["summary"][metric]) < 1e-8, metric
    visual = read(HERE / "original1600_400_review.json")
    result = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": 71994,
        "trial": 73871,
        "training": {"samples": "exact_original1600", "batch_size": 4, "stages": [200, 200]},
        "suite": f"videophy{n}",
        "sources": used,
        "summary": summaries,
        "same_ids_prompts_and_seeds": True,
        "comparison_limit": "Historical training budgets/data and variants differ; not an isolated architecture or data-size ablation. Fixed40 baselines are the identical IDs from their completed60 score files.",
        "pc_pass_but_sa_fail_count": sum(c["pc"] >= 4 and c["sa"] < 4 for c in own.values()),
        "pc5_sa2_cases": [i for i in ids if own[i]["pc"] == 5 and own[i]["sa"] <= 2],
        "targets": {"pc_min": 3.85, "pc_preferred": 3.9, "sa_min": 3.25, "fixed40_joint_min": 13},
        "target_results": {"pc_min_met": actual["pc_mean"] >= 3.85,
                           "pc_preferred_met": actual["pc_mean"] >= 3.9,
                           "sa_met": actual["sa_mean"] >= 3.25,
                           "fixed40_joint_met": actual["joint_count"] >= 13 if n == 40 else None},
        "visual_reviewed_count": sum(i in visual["cases"] for i in ids),
        "visual_quality_goal_status": "contradicted_by_recorded_subject_and_structure_failures",
        "reasoning_benefit_verified": False,
        "overall_target_achieved": False,
        "pending": ["same_checkpoint_off16", "reasoning_swapped16", "source_mean_values16"],
    }
    stem = f"original1600_400_fixed{n}"
    (HERE / f"{stem}_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (HERE / f"{stem}_comparison.zh.csv").open("w", newline="") as f:
        fields = ["id", "caption"] + [f"{name}_{m}" for name in groups for m in ("sa", "pc", "joint")] + ["visual_note_zh"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in ids:
            row = {"id": i, "caption": own[i]["caption"], "visual_note_zh": visual["cases"].get(i, {}).get("summary_zh", "尚未目视审阅")}
            for name, cases in groups.items():
                c = cases[i]
                row.update({f"{name}_sa": c["sa"], f"{name}_pc": c["pc"], f"{name}_joint": int(c["sa"] >= 4 and c["pc"] >= 4)})
            writer.writerow(row)
    print(json.dumps({"count": n, "summary": summaries, "targets": result["target_results"], "pc_pass_but_sa_fail": result["pc_pass_but_sa_fail_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
