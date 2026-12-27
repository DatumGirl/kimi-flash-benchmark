import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parents[1]))
import run
from bench import agentic, coding, extraction, reasoning, report
from bench.client import APIError, OpenRouter

M = {"id": "x/y", "usd_in": 1.0, "usd_out": 2.0}


class Graders(unittest.TestCase):
    def test_known_answers_pass_and_blank_answers_fail(self):
        for seed in range(12):
            for t in reasoning.make(seed, 8) + extraction.make(seed, 9):
                self.assertEqual(t.grade(t.oracle)[0], 1.0, t.id)
                self.assertEqual(t.grade("")[0], 0.0, t.id)
        for t in coding.make():
            self.assertEqual(t.grade(t.oracle), (1.0, ""), t.id)
            self.assertEqual(t.grade("no idea")[0], 0.0, t.id)

    def test_coding_hand_checked_values(self):
        for expr, want in [("-2^2", -4), ("2^3^2", 512), ("-7/2", -3), ("8/(3-3)", None), ("2 - -3 ^ 2", 11)]:
            self.assertEqual(coding.eval_expr(expr), want)
        self.assertEqual(coding.next_run("0 0 29 2 *", "2026-03-01T00:00"), "2028-02-29T00:00")
        self.assertEqual(coding.next_run("0 12 13 * 5", "2026-11-01T00:00"), "2026-11-06T12:00")
        self.assertEqual(coding.next_run("*/15 9-17 * * 1-5", "2026-12-25T17:45"), "2026-12-28T09:00")
        self.assertTrue(coding.glob_match("a/**/b", "a/b"))
        self.assertFalse(coding.glob_match("src/*.py", "src/x/a.py"))
        self.assertEqual(coding.build_batches({"a": ["b"], "b": ["c"], "c": ["b"], "d": ["a"]}), {"cycle": ["b", "c"]})
        self.assertEqual(coding.parse_csv('"say ""hi""",z\n\nb\n'), [['say "hi"', "z"], [""], ["b"]])
        self.assertEqual(coding.max_satisfying(["0.2.3", "0.2.10", "0.3.0"], "^0.2.3"), "0.2.10")
        self.assertEqual(coding.cache_sim(*coding.SPECS[1][3][0]), [1, None, 1, None, 3])

    def test_bad_code_is_contained(self):
        out, err = coding.run_code("while True: pass", "f", [[]], timeout=1)
        self.assertEqual((out, err), (None, "timed out"))
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "secret"}):
            out, _ = coding.run_code("import os\ndef f(): return os.environ.get('OPENROUTER_API_KEY')", "f", [[]])
        self.assertEqual(out, [{"v": None}])
        self.assertFalse(coding.same(True, 1))

    def test_extraction_partial_credit(self):
        t = extraction.make(1, 1)[0]
        d = json.loads(t.oracle)
        d["total"] += 1
        self.assertAlmostEqual(t.grade("```json\n" + json.dumps(d) + "\n```")[0], 7 / 8)

    def test_agent_needs_exact_changes(self):
        for t in agentic.make():
            env = t.make_env()
            for n, a in t.script:
                self.assertEqual(json.loads(env.call(n, json.dumps(a))), {"ok": True})
            self.assertEqual(t.grade(env)[0], 1.0, t.id)
            env.call("cancel_order", '{"order_id": "O103"}')
            self.assertEqual(t.grade(env)[0], 0.0, t.id)
        env = agentic.Env()
        for name, raw in [("nope", "{}"), ("get_order", "{bad"), ("get_order", '{"order_id": "O9"}'),
                          ("refund_order", '{"order_id": "O101", "amount": "5"}')]:
            self.assertIn("error", json.loads(env.call(name, raw)))
        self.assertEqual((env.bad_calls, env.changes), (4, []))


class Client(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "k"})
        p.start()
        self.addCleanup(p.stop)
        s = mock.patch("time.sleep")
        s.start()
        self.addCleanup(s.stop)

    def reply(self, d):
        return io.BytesIO(json.dumps(d).encode())

    def test_retries_then_succeeds_and_falls_back_to_list_price(self):
        good = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}
        seq = [urllib.error.HTTPError("u", 429, "slow", {"Retry-After": "1"}, io.BytesIO(b"")),
               self.reply({"error": {"message": "upstream"}}), self.reply(good)]
        with mock.patch("urllib.request.urlopen", side_effect=seq) as u:
            r = OpenRouter().chat(M, [])
        self.assertEqual((u.call_count, r["cost"]), (3, 0.002))
        self.assertNotIn("temperature", json.loads(u.call_args[0][0].data))

    def test_bad_request_is_not_retried(self):
        e = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b"nope"))
        with mock.patch("urllib.request.urlopen", side_effect=e) as u, self.assertRaises(APIError):
            OpenRouter().chat(M, [])
        self.assertEqual(u.call_count, 1)


class EndToEnd(unittest.TestCase):
    def test_mock_run_resume_and_report(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            args = ["--mock", "--sandbox", "process", "--repeats", "1", "--out", d]
            rows = run.main(args)
            self.assertEqual(len(rows), 5 * 32)
            self.assertEqual([r["task"] for r in rows if not r["passed"]], [])
            run.main(args)
            self.assertEqual(len((Path(d) / "results.jsonl").read_text().splitlines()), 160)
            self.assertIn("MOCK RUN", (Path(d) / "REPORT.md").read_text())
            with self.assertRaises(SystemExit):
                run.main(args + ["--seed", "1"])

    def test_api_error_is_kept_out_of_accuracy(self):
        base = {"model": "kimi-k3.2-flash", "family": "coding", "rep": 0, "cost": 0.1, "seconds": 2.0,
                "tokens_out": 10, "truncated": False}
        rows = [{**base, "task": "a", "passed": True, "error": None},
                {**base, "task": "b", "passed": False, "error": "HTTP 500"}]
        cfg = {"mock": False, "seed": 1, "repeats": 1, "effort": "high", "max_tokens": 1, "started": ""}
        text = report.build(rows, cfg, {"kimi-k3.2-flash": {"tier": "fast"}})
        self.assertIn("| kimi-k3.2-flash | fast | 100% | n/a | 100% | n/a | n/a | n/a | 1 |", text)


if __name__ == "__main__":
    unittest.main()
