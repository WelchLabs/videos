#!/usr/bin/env python3
"""
Merge the MiMo-V2.6 RL run data into one replay.json.

raw/      final export from https://mimo.xiaomi.com/rl/data.04135c89/ (per-step series, 30 steps per run)
wayback/  Internet Archive captures of the live API during the run (<UTC timestamp>_<endpoint>.json)

The final export keeps only the last 30 events and last 60 sampler reports; the captures fill in some earlier ones.
Times are unix seconds, UTC.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text())


out = dict(notices=sorted(load(HERE / "raw/notices.json")["notices"], key=lambda n: n["t"]),
           benchmarks=load(HERE / "raw/benchmarks.json")["benchmarks"], runs={})
for run in ("pro", "flash"):
    status, series = load(HERE / f"raw/status-{run}.json"), load(HERE / f"raw/series-{run}.json")
    events, feed, sources = {}, {}, {}
    for p in sorted((HERE / "wayback").glob(f"*_status_run_{run}.json")) + [HERE / f"raw/status-{run}.json"]:
        for e in load(p)["events"]:
            events[(round(e["t"]), e["kind"])] = e
    for p in sorted((HERE / "wayback").glob(f"*_live_run_{run}.json")) + [HERE / f"raw/live-{run}.json"]:
        live = load(p)
        for e in live["entries"]:
            feed[round(e["t"])] = e
        if live.get("latest"):
            sources[round(live["latest"]["t"])] = live["latest"]      # has the per-dataset counts
    out["runs"][run] = dict(
        label=status["run"]["label"], start=status["run"]["start"], end=status["run"]["end"],
        cost_per_s=status["cost"]["rate_per_s"], cost=status["cost"]["so_far"],
        steps=series["steps"], walls=series["walls"], series=series["series"],
        events=[events[k] for k in sorted(events)], feed=[feed[k] for k in sorted(feed)],
        source_snapshots=[sources[k] for k in sorted(sources)])
(HERE / "replay.json").write_text(json.dumps(out))
