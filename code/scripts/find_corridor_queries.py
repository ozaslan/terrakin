#!/usr/bin/env python3
"""Analyze real terrain traversability grids to locate multi-vehicle corridor divergence pairs."""

import argparse
import glob
import os
import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def load_terrain(path: str):
    d = np.genfromtxt(path, delimiter=",", names=True)
    ix = d["ix"].astype(int)
    iy = d["iy"].astype(int)
    w, h = int(ix.max()) + 1, int(iy.max()) + 1
    x = np.zeros((h, w))
    y = np.zeros((h, w))
    valid = np.zeros((h, w), dtype=bool)
    elev = np.full((h, w), np.nan)
    slope = np.full((h, w), np.nan)
    vobs = np.zeros((h, w), dtype=bool)
    x[iy, ix] = d["x"]
    y[iy, ix] = d["y"]
    valid[iy, ix] = d["valid"] > 0.5
    vobs[iy, ix] = d["has_vertical_obstacle"] > 0.5
    elev[iy, ix] = d["elevation"]
    slope[iy, ix] = d["slope_deg"]
    return x, y, valid, vobs, elev, slope


def load_trav(path: str, w: int, h: int):
    d = np.genfromtxt(path, delimiter=",", names=True)
    ix = d["ix"].astype(int)
    iy = d["iy"].astype(int)
    feas = np.zeros((h, w), dtype=bool)
    cost = np.full((h, w), np.inf)
    lf = np.zeros((h, w), dtype=int)
    feas[iy, ix] = d["feasible"] > 0.5
    c = d["cost"]
    cost[iy, ix] = np.where(c > 0, c, np.inf)
    lf[iy, ix] = d["limiting_factor"].astype(int)
    return feas, cost, lf


def build_grid_graph(feas: np.ndarray, res: float) -> csr_matrix:
    h, w = feas.shape
    rows, cols, vals = [], [], []
    shifts = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2.0)), (1, -1, np.sqrt(2.0))]
    idx = np.arange(h * w).reshape(h, w)
    for dy, dx, mult in shifts:
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        m = feas[y0:y1, x0:x1] & feas[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        u = idx[y0:y1, x0:x1][m]
        v = idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx][m]
        dist = np.full(u.size, mult * res, dtype=np.float32)
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([dist, dist])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w))


def main() -> None:
    parser = argparse.ArgumentParser(description="Find high-contrast multi-vehicle planning queries on real terrain.")
    parser.add_argument("--dir", required=True, help="Directory with terrain.csv and trav_*.csv")
    parser.add_argument("--res", type=float, default=0.5, help="Grid resolution (m)")
    args = parser.parse_args()

    x, y, valid, vobs, elev, slope = load_terrain(os.path.join(args.dir, "terrain.csv"))
    h, w = valid.shape
    g_mask = valid & (~vobs)
    print(f"Grid: {w}x{h} ({w*args.res:.1f}x{h*args.res:.1f} m), valid={valid.sum()}, non-obstacle ground={g_mask.sum()}")
    if g_mask.any():
        gs = slope[g_mask]
        ge = elev[g_mask]
        qs = np.nanpercentile(gs, [25, 50, 75, 90, 95, 99])
        qe = np.nanpercentile(ge, [1, 5, 50, 95, 99])
        print("Ground elevation quantiles (m):", ", ".join(f"p{p}={v:.2f}" for p, v in zip([1,5,50,95,99], qe)))
        print("Ground slope quantiles (deg):", ", ".join(f"p{p}={v:.1f}" for p, v in zip([25,50,75,90,95,99], qs)))

    # Vehicle half-widths (cells) for 2D footprint erosion check
    half_widths_m = {
        "compact_ugv": 0.45,
        "offroad_4x4": 0.96,
        "sedan_car": 0.93,
        "ambulance": 1.13,
        "utility_truck": 1.28,
    }
    lf_names = {
        0: "None", 1: "Invalid", 2: "ObsSurf", 3: "Slope", 4: "Step",
        5: "Rough", 6: "ForbSurf", 7: "VertObs", 8: "Overhead",
        9: "Pitch", 10: "Roll", 11: "Belly",
    }

    eroded_maps = {}
    for tf in sorted(glob.glob(os.path.join(args.dir, "trav_*.csv"))):
        vname = os.path.basename(tf)[len("trav_"):-len(".csv")]
        feas, cost, lf = load_trav(tf, w, h)
        r_cells = max(1, int(np.ceil(half_widths_m.get(vname, 0.9) / args.res)))
        yy, xx = np.ogrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
        disk = (xx * xx + yy * yy) <= (r_cells * r_cells)
        eroded = binary_erosion(feas, structure=disk)
        eroded_maps[vname] = eroded

        labeled, ncomp = label(eroded)
        largest = int(np.max(np.bincount(labeled.ravel())[1:])) if ncomp > 0 else 0
        # Breakdown of non-vertical-obstacle infeasibility on valid ground cells
        infeas_g = g_mask & (~feas)
        counts = {lf_names.get(int(k), str(k)): int(np.sum(lf[infeas_g] == k)) for k in np.unique(lf[infeas_g])}
        print(f"  {vname:14s}: raw_feas={feas.sum():6d} ({100*feas.sum()/max(g_mask.sum(),1):5.1f}% of ground), "
              f"eroded_feas={eroded.sum():6d}, largest_comp={largest:6d}, ground_blocks={counts}")

    # Find pairs in common largest component of ambulance & compact_ugv where shortest path ratio diverges!
    v_small = "compact_ugv"
    v_large = "ambulance"
    if v_small in eroded_maps and v_large in eroded_maps:
        e_small = eroded_maps[v_small]
        e_large = eroded_maps[v_large]
        lab_l, n_l = label(e_large)
        if n_l == 0:
            print("No eroded feasible component for ambulance.")
            return
        main_l = 1 + int(np.argmax(np.bincount(lab_l.ravel())[1:]))
        common = (lab_l == main_l) & e_small
        cy, cx = np.where(common)
        if cy.size < 20:
            print("Too few common feasible cells for divergence search.")
            return

        # Subsample up to 40 spatially spread seed nodes in common feasible space
        rng = np.random.default_rng(42)
        picks = rng.choice(cy.size, size=min(40, cy.size), replace=False)
        node_ids = cy[picks] * w + cx[picks]

        g_small = build_grid_graph(e_small, args.res)
        g_large = build_grid_graph(e_large, args.res)

        d_small = dijkstra(g_small, directed=False, indices=node_ids)
        d_large = dijkstra(g_large, directed=False, indices=node_ids)

        candidates = []
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                ds = float(d_small[i, node_ids[j]])
                dl = float(d_large[i, node_ids[j]])
                if not (np.isfinite(ds) and np.isfinite(dl)):
                    continue
                if ds < 25.0:
                    continue
                ratio = dl / max(ds, 1e-6)
                diff = dl - ds
                if diff > 5.0:
                    y1, x1 = divmod(int(node_ids[i]), w)
                    y2, x2 = divmod(int(node_ids[j]), w)
                    candidates.append((diff, ratio, ds, dl, x[y1, x1], y[y1, x1], x[y2, x2], y[y2, x2]))

        candidates.sort(reverse=True)
        print(f"\nTop corridor-divergence queries ({v_small} vs {v_large}, {len(candidates)} pairs with >5m divergence):")
        for rank, (diff, ratio, ds, dl, x1, y1, x2, y2) in enumerate(candidates[:8], 1):
            print(f"  #{rank}: ({x1:6.1f}, {y1:6.1f}) -> ({x2:6.1f}, {y2:6.1f}) | "
                  f"UGV={ds:6.1f}m, Amb={dl:6.1f}m, Δ={diff:+6.1f}m ({ratio:.2f}x)")


if __name__ == "__main__":
    main()

