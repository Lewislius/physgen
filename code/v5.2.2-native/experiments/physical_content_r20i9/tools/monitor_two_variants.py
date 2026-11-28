"""Read-only, single-instance host monitor for the two authorized IT9 jobs.

The frozen training/evaluation drivers remain responsible for execution. This
observer never edits their sources/configs, submits/cancels jobs, or reserves a
GPU. Raw Determined output may contain credentials and is never persisted.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "submissions/two_variants.json"
STATE = ROOT / "reports/active_monitor.json"
HISTORY = ROOT / "reports/monitor_history.jsonl"
INTERVAL_SECONDS = 1800
TERMINAL = {"STATE_COMPLETED", "STATE_CANCELED", "STATE_ERROR", "STATE_DELETED"}
LOSS_FIELDS = ("update", "phase", "total", "fm", "tail", "weighted_process",
               "weighted_physical_concepts", "seconds", "peak_gib")


def now():
    return datetime.now(timezone.utc)


def write_state(value):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(STATE)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def select(value, keys):
    return {k: value[k] for k in keys if k in value}


def last_training_record(run):
    try:
        with (run / "train.jsonl").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 32768))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            try:
                return select(json.loads(line), LOSS_FIELDS)
            except (ValueError, TypeError):
                continue
    except OSError:
        pass
    return None


def query(variant):
    row = select(variant, ("variant", "experiment_id", "trial_ids"))
    try:
        result = subprocess.run(
            ["/home/liuzhirui/.local/bin/det", "-m", variant["master"],
             "experiment", "describe", str(variant["experiment_id"]), "--json"],
            capture_output=True, text=True, timeout=45)
        row["query_ok"] = False
        # CLI output contains a configuration object and may contain additional
        # text/JSON. Decode privately, retaining only the experiment identity/state.
        if result.returncode == 0:
            offset = 0
            while (start := result.stdout.find("{", offset)) >= 0:
                try:
                    value, length = json.JSONDecoder().raw_decode(result.stdout[start:])
                except ValueError:
                    offset = start + 1
                    continue
                offset = start + length
                experiment = value.get("experiment", value) if isinstance(value, dict) else {}
                if (experiment.get("id") == variant["experiment_id"]
                        and experiment.get("state")):
                    row["query_ok"] = True
                    row["experiment"] = select(experiment, ("id", "state", "startTime", "endTime"))
                    break
        if not row["query_ok"]:
            row["observation"] = "query_failed_or_unparsed; not a terminal assertion"
    except (OSError, subprocess.TimeoutExpired):
        row["query_ok"] = False
        row["observation"] = "query_unavailable; do not restart job"

    run = Path(variant["run_dir"])
    status = read_json(run / "status.json")
    if isinstance(status, dict):
        row["training"] = select(status, ("update", "cursor", "status", "goal_achieved"))
    row["last_training_record"] = last_training_record(run)
    evaluations = {}
    for name, relative in (("primary", "evaluation"),
                           ("without_phys_law", "evaluation/without_phys_law")):
        suites = {}
        for suite in ("videophy40", "videophy60"):
            data = read_json(run / relative / suite / "scores.json")
            if isinstance(data, dict) and isinstance(data.get("summary"), dict):
                suites[suite] = select(data["summary"],
                    ("count", "sa_mean", "pc_mean", "joint_count", "joint_pass_rate"))
        paired = read_json(run / relative / "paired16_scores.json")
        if isinstance(paired, dict):
            suites["paired16_complete"] = True
        if suites:
            evaluations[name] = suites
    row["completed_evaluations"] = evaluations
    return row


def main():
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with (STATE.parent / "active_monitor.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        registry = read_json(REGISTRY)
        if not isinstance(registry, dict) or not registry.get("variants"):
            raise RuntimeError("Missing authorized two-variant registry")
        variants = registry["variants"]
        identities = [(v["variant"], v["experiment_id"]) for v in variants]
        if identities != [("A", 72191), ("B", 72192)]:
            raise RuntimeError("Registry changed: review the observer before use")
        deadlines = [datetime.fromisoformat(v["next_check_utc"]) for v in variants]
        due = max(now(), min(deadlines))
        state = dict(pid=os.getpid(), started_utc=now().isoformat(),
                     status="waiting_for_scheduled_check", interval_seconds=INTERVAL_SECONDS,
                     experiment_ids=[v["experiment_id"] for v in variants],
                     next_check_utc=due.isoformat(), read_only=True)
        write_state(state)
        while True:
            remaining = (due - now()).total_seconds()
            if remaining > 0:
                time.sleep(min(remaining, 60))
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(query, variants))
            timestamp = now()
            record = dict(checked_utc=timestamp.isoformat(), variants=rows)
            with HISTORY.open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            terminal = all(v.get("query_ok") and
                           v.get("experiment", {}).get("state") in TERMINAL for v in rows)
            due = timestamp + timedelta(seconds=INTERVAL_SECONDS)
            state.update(status="both_jobs_terminal" if terminal else "monitoring",
                         last_checked_utc=timestamp.isoformat(), variants=rows,
                         next_check_utc=None if terminal else due.isoformat())
            write_state(state)
            if terminal:
                return


if __name__ == "__main__":
    main()
