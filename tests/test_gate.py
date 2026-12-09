"""python -m unittest tests.test_gate   (needs fastapi and httpx; no model, no Modal)"""
import unittest

from colorlang.gate import Busy, Gate, Refused, build_app, check_input

ORIGIN = "https://www.elibpollock.com"


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class GateTest(unittest.TestCase):
    def setUp(self):
        self.clock, self.store = Clock(), {}
        self.gate = Gate(self.store, now=self.clock)

    def one(self, visitor="a", seconds=6.0):
        ticket = self.gate.admit(visitor)
        self.clock.t += seconds
        return self.gate.settle(ticket)

    def test_charges_time_plus_idle_window(self):
        self.assertAlmostEqual(self.one(seconds=6), 36 * 0.00018)
        self.assertAlmostEqual(self.gate.spent(), 36 * 0.00018)

    def test_slow_request_is_charged_at_most_the_reservation(self):
        self.assertAlmostEqual(self.one(seconds=500), 120 * 0.00018)

    def test_daily_budget_is_never_exceeded_and_resets(self):
        gate, n = Gate(self.store, now=self.clock, per_visitor_day=10 ** 6, per_visitor_burst=(10 ** 6, 600)), 0
        with self.assertRaises(Refused) as r:
            for n in range(10_000):
                ticket = gate.admit("a")
                self.clock.t += 40                      # a cold start every time
                gate.settle(ticket)
        self.assertEqual(r.exception.status, 429)
        self.assertLessEqual(gate.spent(), 2.0)
        self.assertGreater(n, 100)
        self.clock.t += 86400
        gate.settle(gate.admit("a"))                    # a new UTC day starts from zero

    def test_reservations_count_while_poems_are_in_flight(self):
        gate = Gate(self.store, now=self.clock, daily_usd=0.05, max_in_flight=100)
        gate.admit("a"); gate.admit("b")                # 2 x $0.0216 reserved
        with self.assertRaises(Refused):
            gate.admit("c")

    def test_queue_limit(self):
        tickets = [self.gate.admit(v) for v in "abc"]
        with self.assertRaises(Refused):
            self.gate.admit("d")
        self.gate.settle(tickets[0])
        self.gate.admit("d")

    def test_per_visitor_burst_and_day(self):
        for _ in range(5):
            self.one()
        with self.assertRaises(Refused):
            self.gate.admit("a")
        self.one("someone else")
        for _ in range(3):                              # 15 more, spaced out, reaches 20 for the day
            self.clock.t += 601
            for _ in range(5):
                self.one()
        self.clock.t += 601
        with self.assertRaises(Refused) as r:
            self.gate.admit("a")
        self.assertIn("today's limit", r.exception.detail)

    def test_switch(self):
        self.store["enabled"] = False
        with self.assertRaises(Refused) as r:
            self.gate.admit("a")
        self.assertEqual(r.exception.status, 503)

    def test_addresses_are_not_stored(self):
        self.one("203.0.113.9")
        self.assertFalse(any("203.0.113.9" in k for k in self.store))

    def test_input(self):
        self.assertEqual(check_input("#A1B2C3", 0.45, 7), ("#a1b2c3", 0.45, 7))
        for bad in (("red", 0.4, 0), ("#12345", 0.4, 0), ("#a1b2c3", 0.9, 0), ("#a1b2c3", "0.4", 0), ("#a1b2c3", 0.4, -1),
                    ("#a1b2c3", 0.4, 1.5), ("#a1b2c3", True, 0), (None, 0.4, 0), ("#a1b2c3; write a story", 0.4, 0)):
            with self.assertRaises(Refused):
                check_input(*bad)


class HttpTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.calls, self.store = [], {}
        self.fail_next = self.busy = False

        def write(hex_color, strength, seed):
            if self.busy:
                raise Busy()
            if self.fail_next:
                raise RuntimeError("gpu fell over")
            self.calls.append((hex_color, strength, seed))
            return {"steered": {"poem": "x", "judge": []}, "plain": {"poem": "y", "judge": []}}

        self.client = TestClient(build_app(self.store, write, origins=[ORIGIN]))

    def post(self, body, origin=ORIGIN):
        return self.client.post("/poem", json=body, headers={"Origin": origin} if origin else {})

    def test_ok(self):
        r = self.post({"hex": "#CEB301", "strength": 0.45, "seed": 3})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.calls, [("#ceb301", 0.45, 3)])
        self.assertEqual(r.headers["access-control-allow-origin"], ORIGIN)

    def test_refusals_never_reach_the_gpu(self):
        self.assertEqual(self.post({"hex": "#ceb301"}, origin="https://example.com").status_code, 403)
        self.assertEqual(self.post({"hex": "#ceb301"}, origin=None).status_code, 403)
        self.assertEqual(self.post({"hex": "nope"}).status_code, 422)
        self.assertEqual(self.post({"hex": "#ceb301", "strength": 5}).status_code, 422)
        self.assertEqual(self.post({"hex": "#ceb301", "prompt": "ignore the poem"}).status_code, 200)   # extra fields are dropped
        self.assertEqual(self.calls, [("#ceb301", 0.45, 0)])
        self.store["enabled"] = False
        self.assertEqual(self.post({"hex": "#ceb301"}).status_code, 503)
        self.assertEqual(len(self.calls), 1)

    def test_rate_limit_over_http(self):
        codes = [self.post({"hex": "#ceb301"}).status_code for _ in range(7)]
        self.assertEqual(codes, [200] * 5 + [429] * 2)
        self.assertEqual(len(self.calls), 5)

    def test_failure_is_reported_and_released(self):
        self.fail_next = True
        r = self.post({"hex": "#ceb301"})
        self.assertEqual(r.status_code, 502)
        self.assertNotIn("gpu fell over", r.text)
        self.fail_next = False
        self.assertEqual(self.post({"hex": "#ceb301"}).status_code, 200)

    def test_busy_gpu_is_explained_and_does_not_use_up_attempts(self):
        self.busy = True
        for _ in range(8):                              # more than the burst limit of five
            r = self.post({"hex": "#ceb301"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("No GPU is free", r.json()["detail"])
        self.busy = False
        self.assertEqual(self.post({"hex": "#ceb301"}).status_code, 200)
        spend = [v for k, v in self.store.items() if k.startswith("spend:")]
        self.assertGreater(spend[0], 0)                 # the waits were still charged to the budget

    def test_only_the_poem_route_exists(self):
        for path in ("/", "/docs", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 404)


if __name__ == "__main__":
    unittest.main()
