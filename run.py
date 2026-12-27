#!/usr/bin/env python3
"""Benchmark Kimi K3.2 Flash against Qwen and Claude through OpenRouter."""
import argparse
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from bench import agentic, coding, extraction, reasoning, report
from bench.client import APIError, Mock, OpenRouter

ROOT = Path(__file__).parent
MAX_TURNS = 20


def load_tasks(seed, n, sandbox):
    return coding.make(sandbox) + agentic.make() + reasoning.make(seed, n) + extraction.make(seed, n)


def run_task(client, model, task, mock=False):
    """Run one task to the end. Raises APIError with partial cost attached."""
    msgs = [{"role": "system", "content": task.system}] if task.system else []
    msgs.append({"role": "user", "content": task.prompt})
    env = task.make_env() if task.make_env else None
    tot = {"tokens_in": 0, "tokens_out": 0, "cost": 0.0, "seconds": 0.0}
    providers, text, truncated, note = set(), "", False, "ran out of turns"
    extra = {"task": task} if mock else {}
    for turn in range(1, MAX_TURNS + 1):
        try:
            r = client.chat(model, msgs, task.tools or None, **extra)
        except APIError as e:
            e.partial = tot
            raise
        for k in tot:
            tot[k] += r[k]
        providers.add(r["provider"])
        msg, truncated = r["message"], r["finish"] == "length"
        text = msg.get("content") or ""
        calls = msg.get("tool_calls") or []
        if truncated or not env or not calls:
            note = ""
            break
        # Send reasoning back unchanged: some providers need it between tool calls.
        keep = ("content", "tool_calls", "reasoning", "reasoning_details")
        msgs.append({"role": "assistant", **{k: msg[k] for k in keep if k in msg}})
        for c in calls:
            f = c["function"]
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": env.call(f["name"], f["arguments"])})
    score, detail = task.grade(env if env else text)
    if truncated or note:
        score = 0.0
        detail = "truncated" if truncated else note
    return {**tot, "score": score, "passed": score == 1.0, "detail": detail, "truncated": truncated,
            "turns": turn, "tool_calls": env.calls if env else 0, "bad_tool_calls": env.bad_calls if env else 0,
            "providers": sorted(p for p in providers if p), "output": text}


def check(client, models):
    cat, ok = client.catalog(), True
    for name, m in models.items():
        c = cat.get(m["id"])
        if not c:
            print(f"MISSING  {m['id']}")
            ok = False
            continue
        params = c.get("supported_parameters") or []
        lacks = [p for p in ("tools", "reasoning") if p not in params]
        price = [float(c["pricing"][k]) * 1e6 for k in ("prompt", "completion")]
        print(f"ok       {m['id']:32} ${price[0]:.3f} in / ${price[1]:.3f} out per 1M"
              + (f"   not listed as supported: {', '.join(lacks)}" if lacks else ""))
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="verify model IDs and live prices, then stop")
    p.add_argument("--mock", action="store_true", help="offline dry run with known answers, no key needed")
    p.add_argument("--models", help="comma-separated names from models.json (default: all)")
    p.add_argument("--families", help="comma-separated: " + ",".join(report.FAMILIES))
    p.add_argument("--n", type=int, default=8, help="generated tasks per reasoning/extraction family")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "default"])
    p.add_argument("--max-tokens", type=int, default=32000)
    p.add_argument("--max-usd", type=float, default=10.0, help="start no new task after this much spend")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--sandbox", default="auto", choices=["auto", "docker", "process"])
    p.add_argument("--out", help="run folder; reuse one to resume")
    a = p.parse_args(argv)

    models = json.loads((ROOT / "models.json").read_text())
    if a.models:
        pick = a.models.split(",")
        if set(pick) - models.keys():
            p.error(f"unknown model; choose from {', '.join(models)}")
        models = {k: v for k, v in models.items() if k in pick}
    fams = a.families.split(",") if a.families else report.FAMILIES
    if set(fams) - set(report.FAMILIES):
        p.error(f"unknown family; choose from {', '.join(report.FAMILIES)}")
    client = Mock() if a.mock else OpenRouter(a.effort, a.max_tokens)
    if a.check:
        raise SystemExit(0 if a.mock or check(client, models) else 1)

    sandbox = a.sandbox
    if sandbox == "auto":
        sandbox = "docker" if coding.docker_ready() else "process"
    if sandbox == "docker" and "coding" in fams:
        # Pull now, so a slow first download is never counted as a model's code timing out.
        subprocess.run(["docker", "pull", "-q", coding.IMAGE], check=True)
    if sandbox == "process" and "coding" in fams and not a.mock:
        print("WARNING: Docker is not running, so model-written code will run directly on this machine.")

    now = datetime.now(timezone.utc)
    out = Path(a.out or ROOT / "runs" / f"{now:%Y%m%d-%H%M%S}{'-mock' if a.mock else ''}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"seed": a.seed, "n": a.n, "repeats": a.repeats, "effort": a.effort, "max_tokens": a.max_tokens,
           "mock": a.mock, "started": f"{now:%Y-%m-%d %H:%M} UTC"}
    cfg_file, res_file = out / "config.json", out / "results.jsonl"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text())
        if {**old, "started": 0} != {**cfg, "started": 0}:
            raise SystemExit(f"{out} was made with other settings; use a new --out folder.")
        cfg = old
    cfg_file.write_text(json.dumps(cfg, indent=2))

    def read():
        """Latest row per key, so a retried API error replaces the failed attempt."""
        lines = res_file.read_text().splitlines() if res_file.exists() else []
        return {(r["model"], r["task"], r["rep"]): r for r in map(json.loads, lines)}

    old_lines = res_file.read_text().splitlines() if res_file.exists() else []
    spent = sum(json.loads(x)["cost"] for x in old_lines)
    done = {k for k, r in read().items() if not r["error"]}
    tasks = [t for t in load_tasks(a.seed, a.n, sandbox) if t.family in fams]
    # All models get a task before the next one starts, so a budget stop stays roughly even.
    jobs = [(m, t, rep) for rep in range(a.repeats) for t in tasks for m in models
            if (m, t.id, rep) not in done]
    print(f"{len(jobs)} runs to do, {len(done)} already done, sandbox={sandbox}, writing to {out}")
    lock, count, skipped = threading.Lock(), 0, 0

    def work(job):
        nonlocal spent, count, skipped
        name, task, rep = job
        with lock:
            if spent >= a.max_usd:
                skipped += 1
                return
        row = {"model": name, "task": task.id, "family": task.family, "rep": rep, "error": None}
        try:
            row |= run_task(client, models[name], task, a.mock)
        except APIError as e:
            row |= {**e.partial, "error": str(e), "score": 0, "passed": False}
        with lock:
            spent += row["cost"]
            count += 1
            with res_file.open("a") as f:
                f.write(json.dumps(row) + "\n")
            mark = "ERR " if row["error"] else "pass" if row["passed"] else "FAIL"
            print(f"[{count}/{len(jobs)}] {mark} {name:18} {task.id:32} ${spent:.3f}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, jobs))
    if skipped:
        print(f"Stopped at the ${a.max_usd:.2f} limit with {skipped} runs left. "
              f"Resume with --out {out} and a higher --max-usd.")
    rows = list(read().values())
    text = report.build(rows, cfg, models)
    (out / "REPORT.md").write_text(text)
    print("\n" + text)
    return rows


if __name__ == "__main__":
    main()
