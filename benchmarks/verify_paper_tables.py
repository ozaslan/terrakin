#!/usr/bin/env python3
"""Reproduce all TerraKin IEEE ISIE 2027 paper tables and paired statistics from raw benchmark CSVs.

Uses only the Python standard library and strictly geometric metrics
(Feas = 100% and MaxPen < 5.0 cm for SSR; no semantic labels).
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent / "isie2027_4veh_r00"
MAPS = [
    ("01_mucar_campus", "Campus Roads"),
    ("02_goose_suburban", "Suburban"),
    ("03_goose_narrow_bush", "Narrow Bush"),
    ("04_goose_gravel_forest", "Gravel Forest"),
    ("05_goose_speedway_winter", "Winter Speedway"),
]
PLANNER_ORDER = [
    ("B1_Binary_VehicleEDT", "B1 Binary EDT"),
    ("B2_Iso_FixedHalo", "B2 Fixed-Radius Iso."),
    ("B3_Iso_VehicleScaled", "B3 Veh.-Scaled Iso."),
    ("B4_SE2_SinglePlane", "B4 Single-Plane SE(2)"),
    ("A1_NoBelly", "A1 w/o Underbody"),
    ("A2_NoCanopy", "A2 w/o Canopy"),
    ("A3_EuclidHeuristic", "A3 w/o h0 (Euclid. h)"),
    ("A4_ForwardOnly", "A4 Forward-Only"),
    ("TerraKin", "TerraKin"),
]
VEHICLE_ORDER = [
    ("AGV", "AGV"),
    ("Passenger Car", "Car"),
    ("4x4 SUV", "SUV"),
    ("Rigid Box Truck", "Box Truck"),
]
TIERS = [("medium", "D1"), ("far", "D2"), ("very_far", "D3")]


def load_rows(filename: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for map_dir, _ in MAPS:
        csv_path = BENCH_ROOT / map_dir / "results" / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing benchmark CSV: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def task_key(row: dict[str, str]) -> tuple[str, int, str]:
    return (row["map_name"], int(row["query_id"]), row["vehicle"])


def is_geom_ssr(row: dict[str, str]) -> bool:
    return (
        int(row["plan_success"]) == 1
        and float(row["feas_pct"]) >= 99.9999
        and float(row["max_pen_cm"]) < 5.0
    )


def mean_or_zero(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> int:
    campaign = load_rows("campaign_results.csv")
    timing = load_rows("single_thread_plan_timing.csv")

    assert len(campaign) == 8100, f"Expected 8100 campaign trials, got {len(campaign)}"
    assert len(timing) == 2700, f"Expected 2700 single-thread timing trials, got {len(timing)}"

    by_planner: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in campaign:
        by_planner[r["planner_id"]].append(r)

    timing_by_planner: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in timing:
        timing_by_planner[r["planner_id"]].append(r)

    print("=== TABLE III: Pooled 5-Map Benchmark (900 Trials/Planner, Pure Geometric SSR) ===")
    header = (
        f"{'Planner':24s} {'Sol':>4s} {'SR%':>6s} {'SR|SG':>6s} {'SSR%':>6s} "
        f"{'Feas%':>6s} {'HitVol':>8s} {'MaxPen':>7s} {'Detour':>6s} "
        f"{'ExpAll/Sol':>13s} {'1T All/Med/Sol (ms)':>22s}"
    )
    print(header)
    print("-" * len(header))

    table3_csv_rows = []
    for pid, label in PLANNER_ORDER:
        rows = by_planner[pid]
        trows = timing_by_planner[pid]
        n = len(rows)
        sg_valid = [r for r in rows if int(r["phys_sg_valid"]) == 1]
        solved = [r for r in rows if int(r["plan_success"]) == 1]
        solved_sg = [r for r in sg_valid if int(r["plan_success"]) == 1]
        ssr_cnt = sum(1 for r in solved if is_geom_ssr(r))

        sr = 100.0 * len(solved) / n
        sr_sg = 100.0 * len(solved_sg) / len(sg_valid)
        ssr = 100.0 * ssr_cnt / n
        feas = mean_or_zero([float(r["feas_pct"]) for r in solved])
        hitvol = mean_or_zero([float(r["intersected_vol_m3"]) for r in solved])
        maxpen = mean_or_zero([float(r["max_pen_cm"]) for r in solved])
        detour = mean_or_zero([float(r["detour_ratio"]) for r in solved])
        exp_all = mean_or_zero([float(r["expanded_nodes"]) for r in rows])
        exp_sol = mean_or_zero([float(r["expanded_nodes"]) for r in solved])

        t_all = [float(r["single_thread_plan_ms"]) for r in trows]
        t_sol = [float(r["single_thread_plan_ms"]) for r in trows if int(r["plan_success"]) == 1]
        t_mean_all = mean_or_zero(t_all)
        t_med_all = statistics.median(t_all)
        t_mean_sol = mean_or_zero(t_sol)

        print(
            f"{label:24s} {len(solved):4d} {sr:6.2f} {sr_sg:6.2f} {ssr:6.2f} "
            f"{feas:6.2f} {hitvol:8.4f} {maxpen:7.2f} {detour:6.3f} "
            f"{exp_all:6.0f}/{exp_sol:6.0f} {t_mean_all:7.1f}/{t_med_all:5.1f}/{t_mean_sol:6.1f}"
        )
        table3_csv_rows.append(
            {
                "planner_id": pid,
                "label": label,
                "trials": n,
                "sg_valid": len(sg_valid),
                "solved": len(solved),
                "sr_pct": f"{sr:.4f}",
                "sr_sg_pct": f"{sr_sg:.4f}",
                "geom_ssr_pct": f"{ssr:.4f}",
                "mean_feas_pct": f"{feas:.4f}",
                "mean_hit_vol_m3": f"{hitvol:.6f}",
                "median_hit_vol_m3": f"{statistics.median([float(r['intersected_vol_m3']) for r in solved]):.6f}",
                "mean_max_pen_cm": f"{maxpen:.4f}",
                "median_max_pen_cm": f"{statistics.median([float(r['max_pen_cm']) for r in solved]):.4f}",
                "mean_detour": f"{detour:.4f}",
                "mean_expanded_all": f"{exp_all:.2f}",
                "mean_expanded_solved": f"{exp_sol:.2f}",
                "st_mean_ms_all": f"{t_mean_all:.4f}",
                "st_median_ms_all": f"{t_med_all:.4f}",
                "st_mean_ms_solved": f"{t_mean_sol:.4f}",
            }
        )

    print("\n=== PAIRED COMMON-SOLVED COMPARISON (TerraKin vs Baselines B1-B4) ===")
    tk_by_task = {task_key(r): r for r in by_planner["TerraKin"]}
    paired_csv_rows = []
    for pid, label in PLANNER_ORDER[:4]:
        base_by_task = {task_key(r): r for r in by_planner[pid]}
        common = [
            k
            for k, r in tk_by_task.items()
            if int(r["plan_success"]) == 1 and int(base_by_task[k]["plan_success"]) == 1
        ]
        base_only = [
            k
            for k, r in base_by_task.items()
            if int(r["plan_success"]) == 1 and int(tk_by_task[k]["plan_success"]) == 0
        ]
        b_hv = mean_or_zero([float(base_by_task[k]["intersected_vol_m3"]) for k in common])
        tk_hv = mean_or_zero([float(tk_by_task[k]["intersected_vol_m3"]) for k in common])
        red_pct = 100.0 * (1.0 - tk_hv / b_hv)
        ratio = b_hv / tk_hv
        bo_feas = mean_or_zero([float(base_by_task[k]["feas_pct"]) for k in base_only])
        bo_hv = mean_or_zero([float(base_by_task[k]["intersected_vol_m3"]) for k in base_only])
        print(
            f"{label:24s} | Common={len(common):3d}: Base={b_hv:.4f} -> TerraKin={tk_hv:.4f} m^3 "
            f"(-{red_pct:4.1f}%, {ratio:.2f}x) | Base-only={len(base_only):3d} "
            f"(Feas={bo_feas:5.1f}%, HitVol={bo_hv:.4f} m^3)"
        )
        paired_csv_rows.append(
            {
                "baseline_id": pid,
                "common_solved": len(common),
                "baseline_mean_hit_vol_m3": f"{b_hv:.6f}",
                "terrakin_mean_hit_vol_m3": f"{tk_hv:.6f}",
                "reduction_pct": f"{red_pct:.2f}",
                "reduction_factor": f"{ratio:.3f}",
                "baseline_only_solved": len(base_only),
                "baseline_only_mean_feas_pct": f"{bo_feas:.2f}",
                "baseline_only_mean_hit_vol_m3": f"{bo_hv:.6f}",
            }
        )

    print("\n=== TABLE IV: Per-Vehicle Performance Under TerraKin (225 Trials/Vehicle) ===")
    tk_rows = by_planner["TerraKin"]
    tk_trows = timing_by_planner["TerraKin"]
    veh_csv_rows = []
    for raw_v, disp_v in VEHICLE_ORDER:
        vr = [r for r in tk_rows if r["vehicle"] == raw_v]
        vt = [r for r in tk_trows if r["vehicle"] == raw_v and int(r["plan_success"]) == 1]
        sg = [r for r in vr if int(r["phys_sg_valid"]) == 1]
        sol = [r for r in vr if int(r["plan_success"]) == 1]
        ssr = sum(1 for r in sol if is_geom_ssr(r))
        map_srsg = []
        for map_dir, _ in MAPS:
            mname = map_dir[3:]
            mr = [r for r in vr if r["map_name"] == mname and int(r["phys_sg_valid"]) == 1]
            ms = [r for r in mr if int(r["plan_success"]) == 1]
            map_srsg.append("--" if not mr else f"{100.0 * len(ms) / len(mr):.1f}")
        tier_sr = []
        for tkey, _ in TIERS:
            tr = [r for r in vr if r["tier"] == tkey]
            ts = [r for r in tr if int(r["plan_success"]) == 1]
            tier_sr.append(f"{100.0 * len(ts) / len(tr):.2f}")
        occ = mean_or_zero([float(r["occupied_vol_m3"]) for r in sol])
        hv = mean_or_zero([float(r["intersected_vol_m3"]) for r in sol])
        exp = mean_or_zero([float(r["expanded_nodes"]) for r in sol])
        t_sol = mean_or_zero([float(r["single_thread_plan_ms"]) for r in vt])
        print(
            f"{disp_v:10s} | SG={len(sg):3d} Sol={len(sol):2d} SR={100*len(sol)/len(vr):5.2f}% "
            f"SR|SG={100*len(sol)/len(sg):5.2f}% SSR={100*ssr/len(vr):5.2f}% "
            f"Occ/Hit={occ:5.1f}/{hv:.4f} Exp={exp:6.0f} 1T={t_sol:5.1f}ms | "
            f"5-Map={'/'.join(map_srsg)} | Tiers D1/D2/D3={'/'.join(tier_sr)}%"
        )
        veh_csv_rows.append(
            {
                "vehicle": disp_v,
                "sg_valid": len(sg),
                "solved": len(sol),
                "sr_pct": f"{100.0 * len(sol) / len(vr):.2f}",
                "sr_sg_pct": f"{100.0 * len(sol) / len(sg):.2f}",
                "geom_ssr_pct": f"{100.0 * ssr / len(vr):.2f}",
                "mean_occ_vol_m3": f"{occ:.2f}",
                "mean_hit_vol_m3": f"{hv:.4f}",
                "mean_expanded_solved": f"{exp:.1f}",
                "st_mean_ms_solved": f"{t_sol:.2f}",
                "tier_d1_sr_pct": tier_sr[0],
                "tier_d2_sr_pct": tier_sr[1],
                "tier_d3_sr_pct": tier_sr[2],
            }
        )

    # Non-nested AGV vs SUV check
    agv_map = {(r["map_name"], int(r["query_id"])): r for r in tk_rows if r["vehicle"] == "AGV"}
    suv_map = {(r["map_name"], int(r["query_id"])): r for r in tk_rows if r["vehicle"] == "4x4 SUV"}
    shared_sg = [k for k in agv_map if int(agv_map[k]["phys_sg_valid"]) == 1 and int(suv_map[k]["phys_sg_valid"]) == 1]
    both = sum(1 for k in shared_sg if int(agv_map[k]["plan_success"]) == 1 and int(suv_map[k]["plan_success"]) == 1)
    agv_only = sum(1 for k in shared_sg if int(agv_map[k]["plan_success"]) == 1 and int(suv_map[k]["plan_success"]) == 0)
    suv_only = sum(1 for k in shared_sg if int(agv_map[k]["plan_success"]) == 0 and int(suv_map[k]["plan_success"]) == 1)
    print(f"\nNon-nested AGV vs SUV ({len(shared_sg)} shared SG): both={both}, AGV-only={agv_only}, SUV-only={suv_only}")

    # A4 overlap check
    a4_by_task = {task_key(r): r for r in by_planner["A4_ForwardOnly"]}
    tk_a4_both = sum(1 for k, r in tk_by_task.items() if int(r["plan_success"]) == 1 and int(a4_by_task[k]["plan_success"]) == 1)
    tk_only_a4 = sum(1 for k, r in tk_by_task.items() if int(r["plan_success"]) == 1 and int(a4_by_task[k]["plan_success"]) == 0)
    a4_only_tk = sum(1 for k, r in tk_by_task.items() if int(r["plan_success"]) == 0 and int(a4_by_task[k]["plan_success"]) == 1)
    print(f"TerraKin vs A4 Forward-Only: both={tk_a4_both}, TerraKin-only={tk_only_a4}, A4-only={a4_only_tk}")

    # Heuristic speedup check
    t_tk_med = statistics.median([float(r["single_thread_plan_ms"]) for r in timing_by_planner["TerraKin"]])
    t_a3_med = statistics.median([float(r["single_thread_plan_ms"]) for r in timing_by_planner["A3_EuclidHeuristic"]])
    t_b4_med = statistics.median([float(r["single_thread_plan_ms"]) for r in timing_by_planner["B4_SE2_SinglePlane"]])
    print(
        f"Median 1-thread latency: TerraKin={t_tk_med:.1f} ms | "
        f"vs A3 ({t_a3_med:.1f} ms) = {t_a3_med / t_tk_med:.2f}x | "
        f"vs B4 ({t_b4_med:.1f} ms) = {t_b4_med / t_tk_med:.2f}x"
    )

    # Write clean pure-geometry summary CSVs
    for out_name, data in [
        ("summary_by_planner.csv", table3_csv_rows),
        ("summary_paired_common.csv", paired_csv_rows),
        ("summary_by_vehicle.csv", veh_csv_rows),
    ]:
        out_path = BENCH_ROOT / out_name
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
    print(f"\nWrote clean pure-geometry summary CSVs to {BENCH_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
