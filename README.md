# Kimi Flash benchmark

Compares **Kimi K3.2 Flash** with Qwen and Claude on coding, tool use, reasoning and extraction, and
measures cost and speed. Every answer is graded by code, with no LLM judge. It needs Python 3.10+ (3.13
recommended) and no packages.

| Name | OpenRouter ID | Tier |
|---|---|---|
| kimi-k3.2-flash | `moonshotai/kimi-k3.2-flash` | fast |
| qwen3.8-flash | `qwen/qwen3.8-flash` | fast |
| claude-haiku-5.5 | `anthropic/claude-haiku-5.5` | fast |
| qwen4-max | `qwen/qwen4-max` | flagship |
| claude-opus-5.6 | `anthropic/claude-opus-5.6` | flagship |

IDs and fallback prices are in `models.json`, as listed on OpenRouter in late December 2026.

## Run it

```bash
python3 -m unittest discover -s tests       # check the graders
python3 run.py --mock                       # offline dry run, no key needed

read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY   # paste the key; it stays hidden
python3 run.py --check                      # confirm model IDs and live prices
python3 run.py --repeats 1 --max-usd 3      # small pilot
python3 run.py                              # full run: 32 tasks x 5 models x 3 repeats
```

Each run writes `results.jsonl` and `REPORT.md` to `runs/<timestamp>/`. To resume a stopped run or retry API
errors, repeat the same command with `--out runs/<timestamp>`. `--max-usd` (default 10) stops new tasks once
that much is spent; tasks already in flight can go slightly over.

**Start Docker first if you have it.** Model-written code then runs in a container with no network. Without
Docker it runs directly on your machine in a separate process with a time limit, which is not a security
boundary.

## What it tests

| Family | Tasks | Passes when |
|---|---|---|
| coding | 8 functions, such as a cron scheduler and a CSV parser | every hidden test case matches |
| agentic | 8 support-desk requests with 8 tools and written policies | the changes made are exactly the right ones |
| reasoning | 8 generated puzzles | the final answer is exact |
| extraction | 8 generated messy documents | every JSON field is right |

Reasoning and extraction tasks come from `--seed`, so a new seed gives new questions.

## Reading the results

- **It is small.** With 32 tasks the intervals are wide. Raise `--n` for more generated tasks, and don't
  call a winner when the difference interval includes 0.
- **Same settings, not equal thinking.** All models get reasoning effort `high` and 32,000 output tokens, but
  "high" means something different to each vendor. Use `--effort default` for vendor defaults.
- **Sampling is left at vendor defaults**, because Kimi K3.2 Flash does not accept a custom temperature.
- **Speed includes OpenRouter, the network and thinking time**, and varies by provider and hour.
- **API errors are counted separately** and never as wrong answers. Truncated answers count as failures.
- **The author is not neutral.** Claude, one of the model families tested, wrote this code. The
  tasks, answers and graders are all here to inspect.
