#!/usr/bin/env python3
"""Render publication-quality 2D visualizations from TerraKin C++ CSV outputs."""

import argparse
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_grid_csv(csv_path: str):
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    ix = data["ix"].astype(int)
    iy = data["iy"].astype(int)
    w = int(ix.max()) + 1
    h = int(iy.max()) + 1
    return data, ix, iy, w, h


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize TerraKin terrain, traversability, and paths.")
    parser.add_argument("--dir", required=True, help="Directory with terrain.csv, trav_*.csv, path_*.csv")
    parser.add_argument("--out", required=True, help="Output PNG path")
    parser.add_argument("--title", default="TerraKin Real-Terrain Analysis", help="Figure title")
    args = parser.parse_args()

    t_data, ix, iy, w, h = load_grid_csv(os.path.join(args.dir, "terrain.csv"))
    xs = t_data["x"]
    ys = t_data["y"]
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    extent = [xmin, xmax, ymin, ymax]

    valid = np.zeros((h, w), dtype=bool)
    elev = np.full((h, w), np.nan)
    slope = np.full((h, w), np.nan)
    vobs = np.zeros((h, w), dtype=bool)

    valid[iy, ix] = t_data["valid"] > 0.5
    vobs[iy, ix] = t_data["has_vertical_obstacle"] > 0.5
    elev[iy, ix] = np.where(t_data["valid"] > 0.5, t_data["elevation"], np.nan)
    slope[iy, ix] = np.where(
        (t_data["valid"] > 0.5) & (t_data["has_vertical_obstacle"] < 0.5),
        t_data["slope_deg"],
        np.nan,
    )

    trav_files = sorted(glob.glob(os.path.join(args.dir, "trav_*.csv")))
    path_files = sorted(glob.glob(os.path.join(args.dir, "path_*.csv")))

    # Panel layout: Elevation, Slope, plus one panel per vehicle traversability, plus overlaid paths panel.
    n_panels = 3 + len(trav_files)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 5.2 * nrows), dpi=150)
    axes = np.atleast_1d(axes).ravel()

    # 1. Elevation (ground only)
    g_elev = np.where(valid & (~vobs), elev, np.nan)
    vmin_e = float(np.nanpercentile(g_elev, 2)) if np.any(np.isfinite(g_elev)) else 0.0
    vmax_e = float(np.nanpercentile(g_elev, 98)) if np.any(np.isfinite(g_elev)) else 1.0
    im0 = axes[0].imshow(g_elev, origin="lower", extent=extent, cmap="terrain", vmin=vmin_e, vmax=vmax_e)
    axes[0].imshow(np.where(vobs, 1.0, np.nan), origin="lower", extent=extent, cmap="gray", alpha=0.75, vmin=0, vmax=2)
    axes[0].set_title("Ground Elevation (m) + Buildings/Obs (gray)")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    plt.colorbar(im0, ax=axes[0], shrink=0.8)

    # 2. Ground slope
    im1 = axes[1].imshow(slope, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=30.0)
    axes[1].imshow(np.where(vobs, 1.0, np.nan), origin="lower", extent=extent, cmap="gray", alpha=0.6, vmin=0, vmax=2)
    axes[1].set_title("Ground Plane Slope (deg)")
    axes[1].set_xlabel("X (m)")
    plt.colorbar(im1, ax=axes[1], shrink=0.8)

    # 3. Vehicle traversability maps
    for idx, tf in enumerate(trav_files):
        ax = axes[2 + idx]
        vname = os.path.basename(tf)[len("trav_"):-len(".csv")]
        td, tix, tiy, tw, th = load_grid_csv(tf)
        feas = np.zeros((th, tw), dtype=float)
        cost = np.full((th, tw), np.nan)
        feas[tiy, tix] = td["feasible"]
        cost[tiy, tix] = np.where(td["feasible"] > 0.5, td["cost"], np.nan)

        bg = np.where(vobs, 0.25, np.where(valid, 0.75, 0.0))
        ax.imshow(bg, origin="lower", extent=extent, cmap="gray", vmin=0.0, vmax=1.0)
        im = ax.imshow(cost, origin="lower", extent=extent, cmap="YlGn_r", vmin=1.0, vmax=6.0, alpha=0.85)
        pct = 100.0 * float(np.sum(feas > 0.5)) / max(float(np.sum(valid)), 1.0)
        ax.set_title(f"{vname} Feasible ({pct:.1f}% of valid)")
        ax.set_xlabel("X (m)")
        plt.colorbar(im, ax=ax, shrink=0.8)

    # 4. Overlaid trajectories panel
    ax_p = axes[2 + len(trav_files)]
    ax_p.imshow(slope, origin="lower", extent=extent, cmap="Greys", vmin=0.0, vmax=35.0, alpha=0.65)
    ax_p.imshow(np.where(vobs, 1.0, np.nan), origin="lower", extent=extent, cmap="bone", alpha=0.75, vmin=0, vmax=1.5)

    color_map = {
        "compact_ugv": "#1f77b4",
        "offroad_4x4": "#2ca02c",
        "sedan_car": "#ff7f0e",
        "ambulance": "#d62728",
        "utility_truck": "#9467bd",
    }
    style_map = {
        "B1_Binary": ":",
        "B2_IsoTrav": "--",
        "TerraKin": "-",
    }

    for pf in path_files:
        base = os.path.basename(pf)[len("path_"):-len(".csv")]
        mode = "TerraKin"
        for m in ("B1_Binary", "B2_IsoTrav", "TerraKin"):
            if base.endswith("_" + m):
                mode = m
                vname = base[: -(len(m) + 1)]
                break
        else:
            vname = base

        p = np.genfromtxt(pf, delimiter=",", names=True)
        if p.size < 2:
            continue
        col = color_map.get(vname, "#111111")
        ls = style_map.get(mode, "-")
        lw = 2.4 if mode == "TerraKin" else 1.4
        ax_p.plot(p["x"], p["y"], linestyle=ls, color=col, linewidth=lw, label=f"{vname} ({mode})")
        ax_p.scatter([p["x"][0]], [p["y"][0]], c="lime", s=40, zorder=5, edgecolors="k")
        ax_p.scatter([p["x"][-1]], [p["y"][-1]], c="yellow", marker="*", s=80, zorder=5, edgecolors="k")

    ax_p.set_title("Planned Paths (solid=TerraKin, --=B2, :=B1)")
    ax_p.set_xlabel("X (m)")
    if path_files:
        ax_p.legend(fontsize=7, loc="best", framealpha=0.85)

    for k in range(n_panels, len(axes)):
        axes[k].axis("off")

    fig.suptitle(args.title, fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out)
    plt.close(fig)
    print(f"Saved visualization to: {args.out}")


if __name__ == "__main__":
    main()
