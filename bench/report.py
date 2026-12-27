"""Turn results.jsonl into a Markdown report with intervals resampled over tasks."""
import random
import statistics as st

FAMILIES = ["coding", "agentic", "reasoning", "extraction"]


def by_task(rows):
    out = {}
    for r in rows:
        out.setdefault(r["task"], []).append(r["passed"])
    return {k: sum(v) / len(v) for k, v in out.items()}


def interval(values, n=4000):
    """95% bootstrap over tasks, since repeats of one task are not independent evidence."""
    if len(values) < 2:
        return None
    rng = random.Random(0)
    means = sorted(st.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(n * .025)], means[int(n * .975)]


def pct(x):
    return f"{100 * x:.0f}%"


def span(ci, scale=lambda x: f"{100 * x:.0f}"):
    return f"{scale(ci[0])} to {scale(ci[1])}" if ci else "n/a"


def build(rows, cfg, models, baseline="kimi-k3.2-flash"):
    good = [r for r in rows if not r["error"]]
    names = [m for m in models if any(r["model"] == m for r in rows)]
    sel = {m: [r for r in good if r["model"] == m] for m in names}
    out = ["# Benchmark results", ""]
    if cfg["mock"]:
        out += ["> **MOCK RUN.** Answers came from the answer key, not from any model. These numbers "
                "mean nothing about model quality.", ""]
    out += [f"Seed {cfg['seed']}, {cfg['repeats']} repeat(s), reasoning effort `{cfg['effort']}`, "
            f"{cfg['max_tokens']} max output tokens, started {cfg['started']}.", "",
            "## Pass rate", "",
            "| Model | Tier | Overall | 95% interval | " + " | ".join(FAMILIES) + " | API errors |",
            "|---|---|---|---|" + "---|" * (len(FAMILIES) + 1)]
    ranked = sorted(names, key=lambda m: -st.fmean(by_task(sel[m]).values() or [0]))
    for m in ranked:
        t = by_task(sel[m])
        cells = []
        for f in FAMILIES:
            v = by_task([r for r in sel[m] if r["family"] == f])
            cells.append(pct(st.fmean(v.values())) if v else "n/a")
        errs = sum(1 for r in rows if r["model"] == m and r["error"])
        out.append(f"| {m} | {models[m]['tier']} | {pct(st.fmean(t.values())) if t else 'n/a'} | "
                   f"{span(interval(list(t.values())))} | " + " | ".join(cells) + f" | {errs} |")
    out += ["", "## Cost and speed", "",
            "| Model | Total cost | Cost per passed task | Median seconds per task | Output tokens/s | "
            "Median output tokens | Truncated |", "|---|---|---|---|---|---|---|"]
    for m in ranked:
        s = sel[m]
        if not s:
            continue
        cost, wins = sum(r["cost"] for r in s), sum(r["passed"] for r in s)
        secs = sum(r["seconds"] for r in s)
        out.append(f"| {m} | ${cost:.4f} | {f'${cost / wins:.5f}' if wins else 'n/a'} | "
                   f"{st.median(r['seconds'] for r in s):.1f} | "
                   f"{sum(r['tokens_out'] for r in s) / secs if secs else 0:.0f} | "
                   f"{st.median(r['tokens_out'] for r in s):.0f} | {sum(r['truncated'] for r in s)} |")
    if baseline in names and len(names) > 1:
        out += ["", f"## Difference from {baseline}", "",
                "Percentage points on the tasks both models completed. If the interval includes 0, this run "
                "does not separate the two models.", "",
                "| Model | Difference | 95% interval | Shared tasks |", "|---|---|---|---|"]
        base = by_task(sel[baseline])
        for m in ranked:
            if m == baseline:
                continue
            t = by_task(sel[m])
            diff = [t[k] - base[k] for k in sorted(t.keys() & base.keys())]
            if diff:
                out.append(f"| {m} | {100 * st.fmean(diff):+.0f} | "
                           f"{span(interval(diff), lambda x: f'{100 * x:+.0f}')} | {len(diff)} |")
    return "\n".join(out) + "\n"
