"""Reasoning tasks, generated from a seed so the exact questions are not in any training set."""
import itertools
import random
import re
from datetime import date, timedelta
from fractions import Fraction

from .core import Task


def registers(r):
    a, b, c, n = r.randint(3, 9), r.randint(3, 9), r.randint(2, 5), r.randint(9, 13)
    m, k = r.choice([97, 101, 103]), r.randint(2, 4)
    x, y = a, b
    for i in range(1, n + 1):
        if (x + y) % k == 0:
            x, y = y, (x * c + i) % m
        else:
            x = (x + y * i) % m
    return (f"Start with x={a}, y={b}. For i = 1 to {n}: if (x+y) is divisible by {k}, set x and y "
            f"simultaneously to y and (x*{c}+i) mod {m}; otherwise set x to (x+y*i) mod {m}. "
            f"What is 1000*x+y at the end?", 1000 * x + y)


def counting(r):
    lo, hi = r.randint(100, 400), r.randint(3000, 6000)
    p, q, z = r.sample([4, 6, 7, 9, 10, 15], 3)
    return (f"How many integers n with {lo} <= n <= {hi} are divisible by {p} or {q} but not by {z}, "
            "and have an odd digit sum?",
            sum((n % p == 0 or n % q == 0) and n % z != 0 and sum(map(int, str(n))) % 2 == 1
                for n in range(lo, hi + 1)))


def schedule(r):
    names, dur, pre = "ABCDEFGHIJ", {}, {}
    for i, x in enumerate(names):
        dur[x] = r.randint(2, 9)
        pre[x] = sorted(r.sample(names[:i], min(i, r.randint(0, 3))))
    # Two workers; a free worker always takes the alphabetically first ready task.
    t, run, done, left = 0, [], set(), list(names)
    while left or run:
        for x in list(left):
            if len(run) < 2 and set(pre[x]) <= done:
                run.append((t + dur[x], x))
                left.remove(x)
        t = min(run)[0]
        done |= {x for e, x in run if e == t}
        run = [q for q in run if q[0] > t]
    desc = "; ".join(f"{x}: {dur[x]}h, needs {', '.join(pre[x]) or 'nothing'}" for x in names)
    return (f"Two workers do these tasks: {desc}. A task can start once everything it needs is "
            "finished. Whenever a worker is free and tasks are ready, they immediately take the "
            "alphabetically first ready task, and work is never interrupted. After how many hours is "
            "everything finished?", t)


def knights(r):
    names = ["Ana", "Ben", "Cal", "Dee", "Eli", "Fay"]
    while True:
        st = []
        for i in range(6):
            a, b = r.sample([j for j in range(6) if j != i], 2)
            st.append((r.choice(["same", "diff", "liar", "count"]), a, b, r.randint(2, 4)))

        def true(s, w):
            k, a, b, n = s
            return {"same": w[a] == w[b], "diff": w[a] != w[b], "liar": not w[a],
                    "count": sum(w) == n}[k]

        sols = [w for w in itertools.product([0, 1], repeat=6)
                if all(true(s, w) == bool(w[i]) for i, s in enumerate(st))]
        if len(sols) == 1 and sum(sols[0]):
            break
    say = {"same": "{a} and {b} are the same type", "diff": "{a} and {b} are different types",
           "liar": "{a} is a knave", "count": "exactly {n} of the six of us are knights"}
    lines = " ".join(f'{names[i]}: "{say[k].format(a=names[a], b=names[b], n=n)}."'
                     for i, (k, a, b, n) in enumerate(st))
    return ("Knights always tell the truth and knaves always lie. " + lines +
            " Who are the knights? Give the names in alphabetical order, separated by commas.",
            ",".join(n for n, v in zip(names, sols[0]) if v))


def knapsack(r):
    it = [(r.randint(5, 25), r.randint(10, 60)) for _ in range(11)]
    cap = sum(w for w, _ in it) // 2
    best = max(sum(v for _, v in s) for k in range(12) for s in itertools.combinations(it, k)
               if sum(w for w, _ in s) <= cap)
    desc = ", ".join(f"{w} kg/${v}" for w, v in it)
    return (f"Eleven items have these weights and values: {desc}. Each can be taken at most once. What "
            f"is the highest total value, in dollars, that fits within {cap} kg?", best)


def probability(r):
    red, blue, green, k = r.randint(4, 7), r.randint(4, 7), r.randint(2, 4), 4
    balls = "R" * red + "B" * blue + "G" * green
    hit = tot = 0
    for c in itertools.combinations(balls, k):
        if c.count("R") >= 1:
            tot += 1
            hit += c.count("R") == c.count("B")
    return (f"A bag has {red} red, {blue} blue and {green} green balls. {k} are drawn at random without "
            "replacement. Given that at least one is red, what is the probability that the number of "
            "red equals the number of blue? Give a fraction in lowest terms, like 3/7.",
            str(Fraction(hit, tot)))


def grid(r):
    n = 7
    while True:
        bad = {(r.randrange(n), r.randrange(n)) for _ in range(9)} - {(0, 0), (n - 1, n - 1)}
        ways = {}
        for y, x in itertools.product(range(n), range(n)):
            for d in "RD":
                py, px = (y, x - 1) if d == "R" else (y - 1, x)
                if (y, x) in bad or (py, px) in bad or min(py, px) < 0:
                    continue
                if (py, px) == (0, 0):
                    ways[y, x, d, 1] = 1
                    continue
                for run in (1, 2, 3):
                    v = ways.get((py, px, d, run), 0)
                    if v and run < 3:
                        ways[y, x, d, run + 1] = ways.get((y, x, d, run + 1), 0) + v
                    o = ways.get((py, px, "D" if d == "R" else "R", run), 0)
                    if o:
                        ways[y, x, d, 1] = ways.get((y, x, d, 1), 0) + o
        total = sum(v for (y, x, *_), v in ways.items() if (y, x) == (n - 1, n - 1))
        if total > 5:
            break
    return (f"On a {n}x{n} grid with cells (row, column) numbered from 0, you go from (0,0) to "
            f"({n-1},{n-1}) moving only right or down one cell at a time. These cells are blocked: "
            f"{sorted(bad)}. You may never make more than 3 moves in a row in the same direction. How "
            "many different paths are there?", total)


def workdays(r):
    start = date(2027, r.randint(1, 9), r.randint(1, 28))
    n = r.randint(35, 60)
    hol = sorted({start + timedelta(days=r.randint(3, 60)) for _ in range(5)})
    d, left = start, n
    while left:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in hol and not (d.weekday() == 4 and d.day <= 7):
            left -= 1
    return (f"A project starts on {start} ({start:%A}) and finishes on the {n}th working day after that "
            "date (the start date itself is not counted). Saturdays, Sundays and the first Friday of "
            f"every month are not working days, nor are {', '.join(map(str, hol))}. On what date does it "
            "finish? Use the format YYYY-MM-DD.", str(d))


KINDS = [registers, counting, schedule, knights, knapsack, probability, grid, workdays]


def norm(s):
    return re.sub(r"[\s*$`,]|\.$", "", str(s).strip()).lower()


def make(seed, n=8):
    tasks = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        q, want = kind(random.Random(f"{seed}-reason-{i}"))

        def grade(text, want=want):
            m = re.findall(r"ANSWER:[ *]*(.+)", text or "", re.I)
            got = m[-1] if m else ""
            return float(bool(m) and norm(got) == norm(want)), f"got {got[:60]!r}, want {want!r}"

        tasks.append(Task(f"reason-{i:02d}-{kind.__name__}", "reasoning",
                          q + "\n\nEnd with one line in the form ANSWER: <answer>.",
                          grade, oracle=f"ANSWER: {want}"))
    return tasks
