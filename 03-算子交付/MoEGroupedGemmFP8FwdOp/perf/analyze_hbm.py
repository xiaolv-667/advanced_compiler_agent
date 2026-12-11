import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK = 1.6e12
COUNTER_BYTES = 32
MARGIN_NS = 200_000_000
SANITY_LIMIT = 2 * PEAK
EXPECTED = {(i, e) for i in range(8) for e in ("read", "write")}


def get_intervals(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    raw_count = con.execute("select count(*) from HBMOriginalData").fetchone()[0]
    rows = con.execute(
        "select distinct device_id,replayid,timestamp,counts,event_type,hbmid from HBMOriginalData order by timestamp"
    ).fetchall()
    con.close()
    groups = defaultdict(list)
    for dev, replay, stamp, count, event, hbm in rows:
        groups[int(stamp)].append((dev, replay, count, event, hbm))
    intervals = []
    previous = None
    for stamp, group in groups.items():
        reasons = []
        if previous is None:
            previous = stamp
            continue
        dt = stamp - previous
        if {(h, e) for d, r, c, e, h in group} != EXPECTED or len(group) != 16:
            reasons.append("incomplete_or_conflicting_channels")
        if any(d != 1 or r != 0 or c < 0 for d, r, c, e, h in group):
            reasons.append("unexpected_device_replay_or_counter")
        if dt <= 0 or dt > 100_000_000:
            reasons.append("nonpositive_or_long_sample_interval")
        rb = sum(c for d, r, c, e, h in group if e == "read") * COUNTER_BYTES
        wb = sum(c for d, r, c, e, h in group if e == "write") * COUNTER_BYTES
        bw = (rb + wb) / (dt / 1e9) if dt > 0 else None
        if bw is not None and bw > SANITY_LIMIT:
            reasons.append("counter_implies_more_than_2x_rated_peak")
        intervals.append(
            dict(
                start_ns=previous,
                end_ns=stamp,
                duration_ns=dt,
                read_bytes=rb,
                write_bytes=wb,
                bandwidth_B_s=bw,
                valid=not reasons,
                invalid_reasons=";".join(reasons),
            )
        )
        previous = stamp
    return intervals, dict(
        raw_rows=raw_count,
        distinct_rows=len(rows),
        unique_timestamps=len(groups),
        duplicate_rows_removed=raw_count - len(rows),
    )


def summarize(selected, interior_ns):
    valid = [s for s in selected if s["valid"]]
    dur = sum(s["duration_ns"] for s in valid) / 1e9
    rb = sum(s["read_bytes"] for s in valid)
    wb = sum(s["write_bytes"] for s in valid)
    bw = (rb + wb) / dur if dur else None
    values = [s["bandwidth_B_s"] for s in valid]
    best = []
    run = []
    for s in selected:
        if not s["valid"]:
            if len(run) > len(best):
                best = run
            run = []
        else:
            if run and s["start_ns"] != run[-1]["end_ns"]:
                if len(run) > len(best):
                    best = run
                run = []
            run.append(s)
    if len(run) > len(best):
        best = run
    bd = sum(s["duration_ns"] for s in best) / 1e9
    return dict(
        selected_intervals=len(selected),
        valid_intervals=len(valid),
        invalid_intervals=len(selected) - len(valid),
        valid_duration_s=dur,
        interior_duration_s=interior_ns / 1e9,
        valid_time_coverage_pct=100 * dur / (interior_ns / 1e9)
        if interior_ns > 0
        else None,
        read_bytes=rb,
        write_bytes=wb,
        read_GB_s=rb / dur / 1e9 if dur else None,
        write_GB_s=wb / dur / 1e9 if dur else None,
        total_GB_s=bw / 1e9 if bw is not None else None,
        mbu_pct=bw / PEAK * 100 if bw is not None else None,
        sample_median_GB_s=statistics.median(values) / 1e9 if values else None,
        longest_clean_window_s=bd,
        longest_clean_window_GB_s=sum(s["read_bytes"] + s["write_bytes"] for s in best)
        / bd
        / 1e9
        if bd
        else None,
    )


def analyze(folder):
    dbs = list((folder / "capture").rglob("hbm.db"))
    if len(dbs) != 1:
        raise ValueError(f"Expected one HBM DB: {folder} {dbs}")
    intervals, metadata = get_intervals(dbs[0])
    case = json.loads((folder / "case.json").read_text())
    phases = json.loads((folder / "phases.json").read_text())
    results = []
    active = []
    active_duration = 0
    idle = []
    idle_duration = 0
    for p in phases:
        start = p["start_ns"] + MARGIN_NS
        end = p["end_ns"] - MARGIN_NS
        selected = [
            s for s in intervals if s["start_ns"] >= start and s["end_ns"] <= end
        ]
        row = dict(p, **summarize(selected, end - start))
        if "calls" in p:
            row["event_amortized_us"] = p["event_total_us"] / p["calls"]
        results.append(row)
        for s in selected:
            s["phase"] = p["phase"]
        if p["phase"].startswith("measure_"):
            active += selected
            active_duration += end - start
        else:
            idle += selected
            idle_duration += end - start
    active_summary = summarize(active, active_duration)
    idle_summary = summarize(idle, idle_duration)
    repeats = [p for p in results if p["phase"].startswith("measure_")]
    quality = (
        "valid_sampled_windows"
        if all(
            p["valid_time_coverage_pct"] >= 95 and p["longest_clean_window_s"] >= 0.5
            for p in repeats
        )
        else "insufficient_valid_coverage"
    )
    if (
        idle_summary["total_GB_s"] is not None
        and active_summary["total_GB_s"]
        and idle_summary["total_GB_s"] > 0.02 * active_summary["total_GB_s"]
    ):
        quality += ";background_exceeds_2pct"
    result = dict(
        label=folder.name,
        case=case,
        hbm_db=str(dbs[0]),
        quality=quality,
        metadata=metadata,
        active=active_summary,
        idle=idle_summary,
        repeat_mbu_min_pct=min(p["mbu_pct"] for p in repeats),
        repeat_mbu_max_pct=max(p["mbu_pct"] for p in repeats),
        phases=results,
    )
    fields = [
        "phase",
        "start_ns",
        "end_ns",
        "duration_ns",
        "read_bytes",
        "write_bytes",
        "bandwidth_B_s",
        "valid",
        "invalid_reasons",
    ]
    with (folder / "hbm-intervals.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(intervals)
    (folder / "hbm-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
