"""
What each MiMo-V2.6 RL run was doing at any moment, rebuilt from data/mimo_rl/replay.json. Used by mimo_replay.py (manim)
and mimo_dashboard/ (Xiaomi's own UI). See mimo_replay.py for what is measured, interpolated and assumed.
Times are unix seconds, UTC.
"""
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "mimo_rl" / "replay.json"
CATEGORY_ORDER = ("code", "visual", "general", "cyber", "chat")

# fraction of the collecting time -> fraction of the prompts in (Pro step 30)
FILL_SHAPE = ((0, 0), (0.08, 0.018), (0.32, 0.257), (0.81, 0.786), (1, 1))

class Attempt:
    """One try at a step: collecting from t0 to t1, training to t2, over at `end` (completed, relaunched or stopped).
    have / want: per-dataset prompts at t0 -> at t1; target: per-dataset prompts trained on."""

    def __init__(self, step, t0, t1, t2, end, have, want, target):
        self.step, self.t0, self.t1, self.t2, self.end = step, t0, t1, t2, end
        self.have, self.want, self.target = have, want, target
        self.a0, self.a1 = sum(have.values()), sum(want.values())
        self.curve = None

    def anchor(self, reports):
        """Pin the prompt count to the sampler reports made during this attempt."""
        inside = [(e["t"], e["accept"]) for e in reports if self.t0 < e["t"] < min(self.t1, self.end)
                  and self.a0 <= e["accept"] <= self.a1 and e["step"] == self.step]
        if inside:
            self.curve = np.array([(self.t0, self.a0)] + inside + [(self.t1, self.a1)], float)
        else:
            s = np.array(FILL_SHAPE)
            self.curve = np.c_[self.t0 + s[:, 0] * (self.t1 - self.t0), self.a0 + s[:, 1] * (self.a1 - self.a0)]
        return self

    def count(self, t):
        return float(np.interp(t, self.curve[:, 0], self.curve[:, 1]))

    def per_dataset(self, t):
        f = (self.count(t) - self.a0) / max(1, self.a1 - self.a0)
        return {d: (1 - f) * self.have.get(d, 0) + f * self.want[d] for d in self.want}

    def state(self, t):
        return "collecting" if t < self.t1 else "training" if t < self.t2 else "down"


class Run:
    def __init__(self, key, raw, benchmarks):
        self.key, self.start, self.end = key, raw["start"], raw["end"]
        self.cost_per_s = raw["cost_per_s"]
        S = raw["series"]
        names = [t.split("/num_accepted/")[0][len("dynsam/"):] for t in S if t.endswith("/num_accepted/held")]
        # category order, biggest dataset first
        size = {d: max(v or 0 for v in S[f"dynsam/{d}/num_accepted/held"]) for d in names}
        self.datasets = sorted(names, key=lambda d: (CATEGORY_ORDER.index(d.split("/")[0]), -size[d]))

        def per(step, kind):
            return {d: S[f"dynsam/{d}/num_accepted/{kind}"][step - 1] or 0 for d in self.datasets}

        # completions in the order they happened, including the two that were thrown away
        self.relaunches = [e["t"] for e in raw["events"] if e["kind"] == "restart"]
        self.done = []
        for e in sorted((e for e in raw["events"] if e["kind"] == "step"), key=lambda e: e["t"]):
            final = abs(e["t"] - raw["walls"][e["step"] - 1]) < 60
            self.done.append(dict(step=e["step"], t=e["t"], rate=100 * e["value"], tokens=e["tokens"], final=final,
                                  dropped=float("inf")))
        for a, b in zip(self.done, self.done[1:]):
            if b["step"] <= a["step"]:                          # a rollback, at the last relaunch before b
                when = max(r for r in self.relaunches if r < b["t"])
                for c in self.done:
                    if c["t"] < when and c["step"] >= b["step"]:
                        c["dropped"] = when

        # attempts
        self.attempts = []
        free, carry, nothing = self.start, {}, {}
        lengths = (S["timing_s/outer_gen"][0], S["timing_s/trainer_ops"][0])        # pace of the latest step
        for c in self.done:
            i = c["step"] - 1
            want, left = per(c["step"], "held"), per(c["step"], "carryover")
            target = {d: want[d] - left[d] for d in want}
            if c["final"]:
                own = (S["timing_s/outer_gen"][i], S["timing_s/trainer_ops"][i])
                t0 = max(free, c["t"] - S["timing_s/step"][i])
            else:
                own, t0 = lengths, free
            lost_step = self.attempts[-1].step + 1 if self.attempts else 1
            for r in [r for r in self.relaunches if free < r <= t0 + 60]:            # tries that were lost
                self._add(lost_step, free, free + lengths[0], free + sum(lengths), r, carry, want, target)
                free, carry = r, nothing
            self._add(c["step"], t0, t0 + own[0], c["t"], c["t"], carry, want, target)
            free, carry, lengths = c["t"], left, own
        # the step that was under way when the run was stopped
        last = raw["source_snapshots"][-1]
        want = {d: (last["ds"].get(d) or [0])[0] for d in self.datasets}
        target = {d: (last["ds"].get(d) or [0, 0])[1] for d in self.datasets}
        self._add(31, free, last["t"], self.end + 1, self.end, {d: min(carry.get(d, 0), want[d]) for d in want},
                  want, target)
        for a in self.attempts:
            a.anchor(raw["feed"])
        self.starts = [a.t0 for a in self.attempts]

        self.marks = {
            "pass": [(c["t"], c["rate"], c["dropped"]) for c in self.done],
            "deepswe": [(raw["walls"][int(s) - 1], v, float("inf")) for s, v in
                        sorted(benchmarks[key].items(), key=lambda kv: int(kv[0]))],
        }

    def _add(self, *args):
        self.attempts.append(Attempt(*args))

    def now(self, t):
        """-> (attempt, state) at time t."""
        if t < self.start:
            return None, "waiting"
        a = self.attempts[max(0, bisect_right(self.starts, t) - 1)]
        if t >= self.end:
            return a, "stopped"
        return a, (a.state(t) if t < a.end else "down")

    def kept(self, t):
        return [c for c in self.done if c["t"] <= t < c["dropped"]]

    def cost(self, t):
        return self.cost_per_s * float(np.clip(t - self.start, 0, self.end - self.start))
