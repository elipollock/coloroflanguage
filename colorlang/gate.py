"""The public front door for fresh poems: decides whether a request may wake the GPU.

Runs on a small CPU container (see modal_live.py), so a refused request costs almost nothing.
Limits, in the order they are checked:

  switch        "enabled" in the store; turn the demo off without redeploying
  input         a hex color, a strength in [0, MAX_STRENGTH], an integer seed; the prompt is fixed
  origin        only pages served from the allowed sites (stops casual reuse, not a determined caller)
  daily budget  estimated GPU dollars per UTC day; each request is charged for the time it took
                plus the idle window that keeps the GPU awake afterwards
  queue         a few requests in flight at most
  per visitor   a handful per ten minutes and per day, keyed by a daily salted hash of the address

If no GPU picks an admitted request up in time, `write` raises Busy: the visitor is told to try
again later and gets the attempt back, but the budget is still charged for the wait.

The store is a modal.Dict in production and a plain dict in tests. This module imports only the
standard library at load time so the front-door image stays small.
"""
import hashlib
import re
import threading
import time
from datetime import datetime, timezone

HEX = re.compile(r"#[0-9a-fA-F]{6}")
MAX_STRENGTH = 0.8


class Refused(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class Busy(Refused):
    """No GPU picked the request up in time. Raised by the `write` callable."""

    def __init__(self):
        super().__init__(503, "No GPU is free right now. Try again in a few minutes; the poems written in advance still work.")


class Gate:
    def __init__(self, store, daily_usd: float = 2.0, usd_per_second: float = 0.00018, idle_seconds: float = 30,
                 reserve_seconds: float = 90, per_visitor_burst: tuple[int, float] = (5, 600), per_visitor_day: int = 20,
                 max_in_flight: int = 3, now=time.time):
        self.store, self.now = store, now
        self.daily_usd, self.rate, self.idle = daily_usd, usd_per_second, idle_seconds
        self.reserve = (reserve_seconds + idle_seconds) * usd_per_second     # worst case, held while a poem is written
        self.burst, self.per_day, self.max_in_flight = per_visitor_burst, per_visitor_day, max_in_flight
        self.in_flight = 0
        self.lock = threading.Lock()

    def _day(self) -> str:
        return datetime.fromtimestamp(self.now(), timezone.utc).strftime("%Y-%m-%d")

    def spent(self) -> float:
        return float(self.store.get(f"spend:{self._day()}", 0.0))

    def admit(self, visitor: str) -> dict:
        """Reserve budget for one poem, or raise Refused. Pair every admit with a settle."""
        with self.lock:
            if not self.store.get("enabled", True):
                raise Refused(503, "Fresh poems are switched off for now. The poems written in advance still work.")
            day, t = self._day(), self.now()
            spent = float(self.store.get(f"spend:{day}", 0.0))
            if spent + self.reserve > self.daily_usd:
                raise Refused(429, "Today's budget for fresh poems is used up. It resets at midnight UTC; the poems written in advance still work.")
            if self.in_flight >= self.max_in_flight:
                raise Refused(429, "Several poems are already being written. Try again in a minute.")
            key = "visitor:" + day + ":" + hashlib.sha256(f"{day}|{visitor}".encode()).hexdigest()[:20]
            stamps = list(self.store.get(key, []))
            n, window = self.burst
            if len(stamps) >= self.per_day:
                raise Refused(429, "You have reached today's limit for fresh poems. The poems written in advance still work.")
            if sum(1 for s in stamps if t - s < window) >= n:
                raise Refused(429, "That is a lot of poems in a short time. Try again in a few minutes.")
            self.store[key] = stamps + [t]
            self.store[f"spend:{day}"] = spent + self.reserve
            self.in_flight += 1
            return {"day": day, "t0": t, "visitor": key}

    def settle(self, ticket: dict, refund_visit: bool = False) -> float:
        """Replace the reservation with what the request is estimated to have cost. Returns that cost.
        The budget is charged either way; refund_visit gives the visitor their attempt back."""
        with self.lock:
            self.in_flight -= 1
            if refund_visit:
                stamps = list(self.store.get(ticket["visitor"], []))
                if ticket["t0"] in stamps:
                    stamps.remove(ticket["t0"])
                    self.store[ticket["visitor"]] = stamps
            cost = min(self.reserve, (self.now() - ticket["t0"] + self.idle) * self.rate)
            key = f"spend:{ticket['day']}"
            self.store[key] = max(0.0, float(self.store.get(key, 0.0)) - self.reserve + cost)
            return cost


def check_input(hex_color, strength, seed) -> tuple[str, float, int]:
    if not isinstance(hex_color, str) or not HEX.fullmatch(hex_color):
        raise Refused(422, "Expected a color like #a1b2c3.")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= MAX_STRENGTH:
        raise Refused(422, f"Strength must be between 0 and {MAX_STRENGTH}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 31:
        raise Refused(422, "Seed must be a whole number.")
    return hex_color.lower(), float(strength), seed


def build_app(store, write, origins: list[str], **limits):
    """FastAPI app with one route, POST /poem. `write(hex, strength, seed)` runs the GPU model."""
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    gate = Gate(store, **limits)
    app = FastAPI(title="Color of Language: fresh poems", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST"], allow_headers=["Content-Type"], max_age=3600)

    @app.post("/poem")
    def poem(body: dict, request: Request):
        ticket, busy = None, False
        try:
            if request.headers.get("origin") not in origins:
                raise Refused(403, "This endpoint only serves the demo page.")
            args = check_input(body.get("hex"), body.get("strength", 0.45), body.get("seed", 0))
            ticket = gate.admit(request.client.host if request.client else "unknown")
            return write(*args)
        except Refused as e:
            busy = isinstance(e, Busy)
            return JSONResponse({"detail": e.detail}, status_code=e.status)
        except Exception:
            return JSONResponse({"detail": "The poem could not be written. Try again in a minute."}, status_code=502)
        finally:
            if ticket:
                gate.settle(ticket, refund_visit=busy)

    return app
