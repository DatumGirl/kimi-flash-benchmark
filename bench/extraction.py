"""Structured extraction from messy text with corrections, distractors and unit changes."""
import json
import random
import re
from datetime import date, datetime, timedelta

from .core import Task

RULES = ("Extract the data below into one JSON object with exactly these keys. Later corrections in the "
         "text override earlier values. Use null for anything not stated. Reply with only the JSON.\n\n")


def invoice(r):
    d = date(2026, r.randint(1, 12), r.randint(1, 28))
    q1, q2, new = r.randint(3, 9), r.randint(10, 40), r.randint(41, 60)
    p1, p2 = r.randint(1000, 9000) / 100, r.randint(100, 900) / 100
    ship, no = r.randint(500, 3000) / 100, f"INV-{r.randint(10000, 99999)}"
    po, days = f"PO{r.randint(1000, 9999)}", r.choice([15, 30, 45])
    total = round(q1 * p1 + new * p2 + ship, 2)
    keys = ("invoice_number, purchase_order, invoice_date (YYYY-MM-DD), due_date (YYYY-MM-DD), "
            "items (list of {name, quantity, unit_price}), shipping, total (after corrections), "
            "discount_code")
    text = f"""From: billing@northwind-parts.example   Re: Re: {no} (replaces INV-{r.randint(1000, 9999)}, void)
Your ref {po}. Issued {d.day} {d:%B} {d.year}, net {days} days from issue.
  steel bracket ....... {q1} @ ${p1:.2f}
  M8 bolt pack ........ {q2} @ ${p2:.2f}
Freight {ship:.2f} USD. Old total ${q1 * p1 + q2 * p2 + ship:,.2f}.
> Sam: we actually received {new} bolt packs, not {q2}, please rebill at the same price
Agreed, corrected. Everything else stands."""
    return keys, text, {
        "invoice_number": no, "purchase_order": po, "invoice_date": str(d),
        "due_date": str(d + timedelta(days=days)),
        "items": [{"name": "steel bracket", "quantity": q1, "unit_price": p1},
                  {"name": "M8 bolt pack", "quantity": new, "unit_price": p2}],
        "shipping": ship, "total": total, "discount_code": None}


def incident(r):
    t = datetime(2026, r.randint(1, 12), r.randint(2, 27), r.randint(17, 23), r.randint(0, 59))
    off = r.choice([5, 6, 8])
    hosts = r.sample([f"web-{i:02d}" for i in range(1, 30)], 4)
    mins, gb = r.randint(35, 170), r.randint(2, 9)
    ip = f"203.0.113.{r.randint(2, 250)}"
    end = t + timedelta(minutes=mins)
    keys = ("severity (integer), detected_at_utc (YYYY-MM-DDTHH:MM), contained_at_utc (YYYY-MM-DDTHH:MM), "
            "affected_hosts (list), source_ip, data_out_mb (integer, 1 GB = 1000 MB), root_cause_known "
            "(boolean), ticket")
    text = f"""#sec-war-room, all times UTC-{off} unless marked
{t:%b %d %H:%M} pager: odd logins on {hosts[0]}, {hosts[1]} from {ip}. opening as SEV3
{t + timedelta(minutes=9):%H:%M} lee: {hosts[2]} and {hosts[3]} too. bumping to SEV{r.choice([1, 2])}? hold on
{t + timedelta(minutes=16):%H:%M} lee: confirmed, this is SEV2. 198.51.100.7 is our own scanner, ignore it
{t + timedelta(minutes=28):%H:%M} kim: {hosts[1]} was a false alarm, that was me patching
contained {mins} minutes after the first page. netflow shows {gb}.5 GB left the network.
still no idea how they got the credential. year is {t.year} for the archive bot"""
    u = timedelta(hours=off)
    return keys, text, {
        "severity": 2, "detected_at_utc": f"{t + u:%Y-%m-%dT%H:%M}",
        "contained_at_utc": f"{end + u:%Y-%m-%dT%H:%M}",
        "affected_hosts": [hosts[0], hosts[2], hosts[3]], "source_ip": ip,
        "data_out_mb": gb * 1000 + 500, "root_cause_known": False, "ticket": None}


def contract(r):
    start = date(2026, r.randint(1, 12), 1)
    yrs, notice, fee = r.choice([2, 3]), r.choice([30, 60, 90]), r.randint(20, 90) * 1000
    up, seats = r.choice([3, 4, 5]), r.randint(50, 400)
    end = date(start.year + yrs, start.month, 1) - timedelta(days=1)
    keys = ("customer, vendor, start_date (YYYY-MM-DD), end_date (YYYY-MM-DD, last day of the term), "
            "last_notice_date (YYYY-MM-DD), annual_fee_year_2 (number), seats (integer), "
            "auto_renews (boolean), governing_law")
    text = f"""ORDER FORM. Halden Analytics Ltd ("Provider") and Brightwater Clinics Inc ("Client").
1. Term: {yrs} years from {start:%B} 1, {start.year}. 2. Fee: USD {fee:,} for the first year, rising {up}% on
each anniversary. 3. Up to {seats} named users. 4. This order renews for successive one-year terms unless
either party gives written notice at least {notice} days before the last day of the term.
AMENDMENT 1. Clause 3 is replaced: up to {seats + 25} named users. Clause 4 is deleted and replaced:
"This order ends on the last day of the term unless the parties sign a renewal at least {notice} days before
that day." For last_notice_date, use the latest day a renewal can be signed."""
    return keys, text, {
        "customer": "Brightwater Clinics Inc", "vendor": "Halden Analytics Ltd",
        "start_date": str(start), "end_date": str(end),
        "last_notice_date": str(end - timedelta(days=notice)),
        "annual_fee_year_2": fee * (100 + up) / 100, "seats": seats + 25,
        "auto_renews": False, "governing_law": None}


def equal(a, b):
    if isinstance(b, bool) or b is None or isinstance(a, bool):
        return a is b
    if isinstance(b, (int, float)):
        return isinstance(a, (int, float)) and abs(a - b) < 0.006
    if isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            return False
        left = list(a)
        for y in b:                          # order does not matter
            hit = next((i for i, x in enumerate(left) if equal(x, y)), None)
            if hit is None:
                return False
            left.pop(hit)
        return True
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in b)
    return isinstance(a, str) and a.strip().casefold() == b.casefold()


def make(seed, n=8):
    tasks = []
    for i in range(n):
        kind = [invoice, incident, contract][i % 3]
        keys, text, want = kind(random.Random(f"{seed}-extract-{i}"))

        def grade(ans, want=want):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (ans or "").strip())
            try:
                got = json.loads(raw)
            except ValueError:
                return 0.0, "invalid JSON"
            if not isinstance(got, dict):
                return 0.0, "not an object"
            bad = [k for k in want if k not in got or not equal(got[k], want[k])]
            extra = sorted(got.keys() - want.keys())
            score = (len(want) - len(bad)) / (len(want) + len(extra))
            return score, f"wrong {bad}, extra {extra}" if bad or extra else ""

        tasks.append(Task(f"extract-{i:02d}-{kind.__name__}", "extraction",
                          f"{RULES}Keys: {keys}\n\n---\n{text}\n---", grade, oracle=json.dumps(want)))
    return tasks
