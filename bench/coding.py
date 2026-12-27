"""Coding tasks. Model code runs in a sandbox; outputs are compared here with a reference."""
import functools
import inspect
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime, timedelta

from .core import Task

IMAGE = "python:3.13-slim"


def eval_expr(s):
    toks, pos = re.findall(r"\d+|[-+*/^()]", s), 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def add():
        v = mul()
        while peek() in ("+", "-"):
            v = v + mul() if take() == "+" else v - mul()
        return v

    def mul():
        v = unary()
        while peek() in ("*", "/"):
            if take() == "*":
                v *= unary()
            else:
                d = unary()
                q = abs(v) // abs(d)
                v = q if (v < 0) == (d < 0) else -q
        return v

    def unary():
        if peek() == "-":
            take()
            return -unary()
        return power()

    def power():
        if peek() == "(":
            take()
            v = add()
            take()
        else:
            v = int(take())
        if peek() == "^":
            take()
            v = v ** unary()
        return v

    try:
        return add()
    except ZeroDivisionError:
        return None


def cache_sim(capacity, ttl, ops):
    data, out = {}, []
    for t, op, k, *v in ops:
        live = k in data and t - data[k][1] < ttl
        if op == "get":
            out.append(data[k][0] if live else None)
            if live:
                data[k] = data.pop(k)
            continue
        data.pop(k, None)
        if len(data) >= capacity:
            data = {a: b for a, b in data.items() if t - b[1] < ttl}
        if len(data) >= capacity:
            del data[next(iter(data))]
        data[k] = (v[0], t)
    return out


def next_run(cron, after):
    def parse(f, lo, hi):
        s = set()
        for part in f.split(","):
            rng, _, step = part.partition("/")
            a, b = (lo, hi) if rng == "*" else (
                map(int, rng.split("-")) if "-" in rng else (int(rng), int(rng)))
            s.update(range(a, b + 1, int(step or 1)))
        return s

    f = cron.split()
    mi, hr, dom, mon, dow = (parse(x, *r) for x, r in zip(
        f, [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]))
    t = datetime.fromisoformat(after) + timedelta(minutes=1)
    while True:
        d, w = t.day in dom, t.isoweekday() % 7 in dow
        ok = (d or w) if f[2] != "*" and f[4] != "*" else (d and w)
        if t.month not in mon or not ok:
            t = t.replace(hour=0, minute=0) + timedelta(days=1)
        elif t.hour not in hr:
            t = t.replace(minute=0) + timedelta(hours=1)
        elif t.minute not in mi:
            t += timedelta(minutes=1)
        else:
            return t.strftime("%Y-%m-%dT%H:%M")


def glob_match(pattern, path):
    def seg(p):
        out, i = "", 0
        while i < len(p):
            if p[i] == "[":
                j = p.index("]", i + 1)
                body = p[i + 1:j]
                neg = body.startswith("!")
                out += "(?!/)[" + ("^" if neg else "") + body[neg:] + "]"
                i = j
            else:
                out += {"*": "[^/]*", "?": "[^/]"}.get(p[i], re.escape(p[i]))
            i += 1
        return re.compile(out, re.S)

    ps, xs = pattern.split("/"), path.split("/")

    @functools.lru_cache(None)
    def m(i, j):
        if i == len(ps):
            return j == len(xs)
        if ps[i] == "**":
            return m(i + 1, j) or (j < len(xs) and m(i, j + 1))
        return j < len(xs) and bool(seg(ps[i]).fullmatch(xs[j])) and m(i + 1, j + 1)

    return m(0, 0)


def build_batches(deps):
    pre = {k: set(v) for k, v in deps.items()}
    for v in deps.values():
        for x in v:
            pre.setdefault(x, set())
    done, out = set(), []
    while len(done) < len(pre):
        b = sorted(k for k in pre if k not in done and pre[k] <= done)
        if not b:
            break
        out.append(b)
        done |= set(b)
    if len(done) == len(pre):
        return {"batches": out}

    def reaches_itself(s):
        seen, todo = set(), list(pre[s])
        while todo:
            x = todo.pop()
            if x == s:
                return True
            if x not in seen:
                seen.add(x)
                todo += pre[x]
        return False

    return {"cycle": sorted(k for k in pre if reaches_itself(k))}


def subtract_intervals(a, b):
    pts = {p for x in a for p in range(x[0], x[1])} - {p for x in b for p in range(x[0], x[1])}
    out = []
    for p in sorted(pts):
        if out and out[-1][1] == p:
            out[-1][1] = p + 1
        else:
            out.append([p, p + 1])
    return out


def parse_csv(text):
    rows, row, cur, i, n = [], [], "", 0, len(text)
    start, fresh = True, True
    while i < n:
        c = text[i]
        fresh = False
        if start and c == '"':
            i += 1
            while i < n:
                if text[i] == '"':
                    if text[i + 1:i + 2] != '"':
                        break
                    i += 1
                cur += text[i]
                i += 1
            start = False
        elif c == ",":
            row.append(cur)
            cur, start = "", True
        elif c == "\n" or text[i:i + 2] == "\r\n":
            i += c == "\r"
            rows.append(row + [cur])
            row, cur, start, fresh = [], "", True, True
        else:
            cur += c
            start = False
        i += 1
    if not fresh:
        rows.append(row + [cur])
    return rows


def max_satisfying(versions, spec):
    def v(s):
        return tuple(map(int, s.split(".")))

    def ok(x, c):
        op, ver = re.fullmatch(r"(\^|~|>=|<=|>|<|=)?(\d+\.\d+\.\d+)", c).groups()
        w = v(ver)
        if op == "^":
            i = next((i for i, p in enumerate(w) if p), 2)
            return x >= w and x[:i + 1] == w[:i + 1]
        if op == "~":
            return x >= w and x[:2] == w[:2]
        return {">=": x >= w, "<=": x <= w, ">": x > w, "<": x < w}.get(op, x == w)

    good = [s for s in versions if any(
        all(ok(v(s), c) for c in alt.split()) for alt in spec.split("||"))]
    return max(good, key=v, default=None)


SPECS = [
    (eval_expr, "eval_expr(s: str)", """
Evaluate an integer arithmetic expression with non-negative integer literals, spaces,
parentheses, binary + - * / ^ and unary minus. ^ is right-associative and binds tighter than a
unary minus on its left, so -2^2 is -4. * and / bind equally, left to right, tighter than
+ and -. Division truncates toward zero. Exponents are never negative. Return an int, or None if
any division by zero occurs.""",
     [["-2^2"], ["2^3^2"], ["-7/2"], ["7/-2"], ["2*-3"], ["(1+2)*3-4/2*5"], ["8/(3-3)"],
      ["--5"], ["-(2+3)^2/4"], ["100/7/2*3"], ["2 - -3 ^ 2"], ["0-9/2+1"]]),
    (cache_sim, "cache_sim(capacity: int, ttl: int, ops: list)", """
Simulate an LRU cache with expiry. Each op is [t, "put", key, value] or [t, "get", key], with t
non-decreasing. An entry is expired once t - (time of its last put) >= ttl. A put sets the write
time and makes the key most recently used. A successful get makes the key most recently used but
does not change its write time. When a put of a key that has no live entry finds the cache full,
drop all expired entries first and, only if it is still full, evict the least recently used one.
Return the list of get results in order, with None for a miss.""",
     [[2, 10, [[0, "put", "a", 1], [1, "put", "b", 2], [2, "get", "a"], [3, "put", "c", 3],
               [4, "get", "b"], [5, "get", "a"], [10, "get", "a"], [11, "get", "c"]]],
      [2, 5, [[0, "put", "a", 1], [3, "put", "b", 2], [4, "get", "a"], [5, "put", "c", 3],
              [6, "get", "b"], [6, "get", "a"], [7, "get", "c"]]],
      [1, 3, [[0, "put", "x", 1], [0, "put", "x", 2], [2, "get", "x"], [2, "put", "x", 3],
              [4, "get", "x"], [5, "get", "x"]]],
      [2, 100, [[0, "put", "a", 1], [1, "put", "b", 2], [2, "put", "a", 9], [3, "put", "c", 3],
                [4, "get", "b"], [4, "get", "a"], [4, "get", "c"]]]]),
    (next_run, "next_run(cron: str, after: str)", """
Return the first minute strictly after `after` ("YYYY-MM-DDTHH:MM") that matches a five-field cron
expression (minute, hour, day of month, month, day of week with 0 = Sunday to 6), in the same
format. Fields support *, numbers, comma lists, ranges a-b, and steps */n and a-b/n. If both the
day-of-month and day-of-week fields are something other than exactly "*", a day matches when either
one matches; otherwise both must match. A match always exists.""",
     [["0 0 29 2 *", "2026-03-01T00:00"], ["*/15 9-17 * * 1-5", "2026-12-25T17:45"],
      ["0 12 13 * 5", "2026-11-01T00:00"], ["59 23 31 12 *", "2026-12-31T23:59"],
      ["5-50/20 */6 * * *", "2026-12-26T06:45"], ["30 4 1,15 * *", "2026-02-15T04:30"],
      ["0 0 * * 0", "2026-12-26T10:00"], ["0 0 31 4,6,7 *", "2026-01-01T00:00"]]),
    (glob_match, "glob_match(pattern: str, path: str)", """
Return True if the whole path matches the pattern. * matches any run of characters except "/",
? matches one character except "/", [abc], [a-z] and [!a-z] match one character except "/", and a
path segment that is exactly ** matches zero or more whole segments. Every other character,
including "." and "+", is literal. There is no escaping.""",
     [["src/**/*.py", "src/a.py"], ["src/**/*.py", "src/x/y/a.py"], ["src/*.py", "src/x/a.py"],
      ["**", "a/b/c"], ["a/**/b", "a/b"], ["a/**/b", "ab"], ["file.t?t", "fileatxt"],
      ["[!a-c]*", "d1"], ["[!a-c]*", "b1"], ["a?b", "a/b"], ["**/x/**", "x"],
      ["v[0-9].+", "v3.+"], ["*", ""], ["a**b", "axxb"]]),
    (build_batches, "build_batches(deps: dict)", """
deps maps a task name to the list of its prerequisites; prerequisites may be missing as keys, which
means they have none. If there is no cycle return {"batches": [...]}: each batch holds, sorted,
every not-yet-placed task whose prerequisites are all in earlier batches. If there is a cycle
return {"cycle": [...]} with the sorted tasks that lie on some cycle, excluding tasks that merely
depend on one or are depended on by one.""",
     [[{"app": ["lib", "cfg"], "lib": ["core"], "test": ["app"]}], [{}],
      [{"a": ["b"], "b": ["c"], "c": ["b"], "d": ["a"], "e": []}], [{"a": ["a"], "b": ["a"]}],
      [{"a": ["b"], "b": ["a"], "c": ["d", "a"], "d": ["c"], "z": ["y"]}],
      [{"w": ["x", "y"], "x": ["z"], "y": ["z"], "v": []}]]),
    (subtract_intervals, "subtract_intervals(a: list, b: list)", """
a and b are lists of half-open integer intervals [start, end), unsorted, possibly overlapping or
empty (start >= end). Return the points in a but not in b as a sorted list of [start, end] lists
that is as short as possible, so touching intervals are merged.""",
     [[[[0, 10]], [[3, 5]]], [[[5, 8], [0, 5]], []], [[[0, 4], [2, 9]], [[1, 2], [8, 20]]],
      [[[3, 3]], [[0, 1]]], [[[0, 5]], [[0, 5]]], [[[0, 10]], [[4, 4], [6, 2]]],
      [[[-5, 5], [7, 9]], [[-1, 1], [1, 2], [8, 8]]]]),
    (parse_csv, "parse_csv(text: str)", r'''
Parse CSV text into a list of rows of strings. Fields are split by commas and rows by \n or \r\n.
A field that starts with a double quote runs to its closing quote and may contain commas, newlines
and doubled quotes ("" means "). A quote anywhere else is literal. Keep spaces. A newline at the
very end adds no extra row, and an empty line elsewhere is a row holding one empty string. Empty
text gives [].''',
     [["a,b\nc,d\n"], ['"a,1","b\n2"\r\nx,'], ['"say ""hi""",z'], [""], ["a\n\nb"], ["\n"],
      ['a"b, c '], [',,\n""'], ['""""']]),
    (max_satisfying, "max_satisfying(versions: list, spec: str)", """
Return the highest version string "x.y.z" satisfying the spec, or None. The spec is one or more
alternatives joined by "||"; each alternative is space-separated comparators that must all hold.
Comparators are ^, ~, >=, <=, >, <, = or no operator (meaning =), directly followed by x.y.z.
^ allows changes that keep the leftmost non-zero part (^1.2.3 is <2.0.0, ^0.2.3 is <0.3.0, ^0.0.3
is <0.0.4); ~1.2.3 is >=1.2.3 and <1.3.0.""",
     [[["1.2.3", "1.10.0", "2.0.0"], "^1.2.0"], [["0.2.3", "0.2.10", "0.3.0"], "^0.2.3"],
      [["0.0.3", "0.0.4"], "^0.0.3"], [["1.2.9", "1.3.0"], "~1.2.3"],
      [["1.0.0", "2.5.0", "3.0.0"], ">=1.0.0 <3.0.0"], [["1.0.0"], ">1.0.0"],
      [["1.4.0", "2.1.0", "4.0.0"], "^1.0.0 || ~2.1.0"], [["9.0.0", "10.0.0"], ">=9.0.0"],
      [["1.0.0", "1.0.1"], "1.0.0"]]),
]

RUNNER = '''
import contextlib, io, json, sys
job = json.loads(sys.stdin.read())
real, out = sys.stdout, []
with contextlib.redirect_stdout(io.StringIO()):
    ns = {"__name__": "solution"}
    exec(job["code"], ns)
    for args in job["cases"]:
        try:
            out.append({"v": json.loads(json.dumps(ns[job["fn"]](*args)))})
        except Exception as e:
            out.append({"e": type(e).__name__ + ": " + str(e)[:80]})
real.write(chr(10) + job["mark"] + json.dumps(out) + chr(10))
'''


@functools.lru_cache(None)
def docker_ready():
    return bool(shutil.which("docker")) and subprocess.run(
        ["docker", "info"], capture_output=True).returncode == 0


def run_code(code, fn, cases, sandbox="process", timeout=20):
    mark = secrets.token_hex(12)
    job = json.dumps({"code": code, "fn": fn, "cases": cases, "mark": mark})
    with tempfile.TemporaryDirectory() as d:
        if sandbox == "docker":
            timeout += 20
            cmd = ["docker", "run", "--rm", "-i", "--network=none", "--memory=512m", "--cpus=1",
                   "--pids-limit=64", "--read-only", "--cap-drop=ALL", "--user=65534",
                   IMAGE, "timeout", "20", "python", "-I", "-c", RUNNER]
            env = None
        else:
            cmd, env = [sys.executable, "-I", "-c", RUNNER], {"PATH": "/usr/bin:/bin"}
        try:
            p = subprocess.run(cmd, input=job, capture_output=True, text=True,
                               timeout=timeout, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            return None, "timed out"
    if p.returncode == 125:
        raise RuntimeError("docker could not start: " + p.stderr[-300:])
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(mark):
            return json.loads(line[len(mark):]), ""
    return None, (p.stderr.strip().splitlines() or ["no output"])[-1][:200]


def extract_code(text, fn):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)
    hits = [b for b in blocks if re.search(rf"def {fn}\b", b)]
    return hits[-1] if hits else (text or "")


def same(a, b):
    """Equality that does not let True pass for 1."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def make(sandbox="process"):
    tasks = []
    for ref, sig, spec, cases in SPECS:
        fn = ref.__name__
        want = [json.loads(json.dumps(ref(*c))) for c in cases]

        def grade(text, fn=fn, cases=cases, want=want):
            got, err = run_code(extract_code(text, fn), fn, cases, sandbox)
            if got is None:
                return 0.0, err
            ok = [("v" in g and same(g["v"], w)) for g, w in zip(got, want)]
            bad = [i for i, x in enumerate(ok) if not x]
            return sum(ok) / len(ok), f"failed cases {bad}" if bad else ""

        imports = ("import re, functools\nfrom datetime import datetime, timedelta\n")
        tasks.append(Task(
            f"code-{fn}", "coding",
            f"Write a Python 3.13 function `{sig}`, using only the standard library.\n"
            f"{spec}\n\nReply with the complete code in one ```python block.",
            grade, oracle=f"```python\n{imports}{textwrap.dedent(inspect.getsource(ref))}```"))
    return tasks
