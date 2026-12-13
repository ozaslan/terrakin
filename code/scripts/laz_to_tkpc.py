#!/usr/bin/env python3
"""Stream-inspect and export dense UAV-LiDAR LAZ/LAS point clouds to TerraKin binary (.tkpc).

Usage:
  # Inspect bounding box, density, elevation quantiles, and render a 1.0 m preview map:
  code/.venv/bin/python code/scripts/laz_to_tkpc.py inspect data/tum2twin/TUM_Downtown_ULS_20241217_nadir.laz \
      --preview data/tum2twin/preview.png

  # Export a cropped region to compact binary .tkpc (16 bytes/point, local coordinates):
  code/.venv/bin/python code/scripts/laz_to_tkpc.py export data/tum2twin/TUM_Downtown_ULS_20241217_nadir.laz \
      --out data/tum2twin/roi.tkpc --xmin 100 --xmax 250 --ymin 100 --ymax 250 --voxel 0.05
"""

import argparse
import os
import struct
import sys
import numpy as np
import laspy


MAGIC = b"TKPC"
VERSION = 1

# ASPRS LAS standard classification -> tkp::SurfaceClass
# 0 Unknown, 1 Asphalt, 2 Gravel, 3 Soil, 4 LowVegetation, 5 Rock, 6 Obstacle
ASPRS_TO_SURFACE = {
    2: 3,   # Ground -> Soil (generic ground if unpaved/unspecified)
    3: 4,   # Low Vegetation -> LowVegetation
    4: 6,   # Medium Vegetation -> Obstacle
    5: 6,   # High Vegetation -> Obstacle
    6: 6,   # Building -> Obstacle
    11: 1,  # Road Surface -> Asphalt
}


def map_asprs_class(cls_arr: np.ndarray) -> np.ndarray:
    out = np.zeros(cls_arr.shape, dtype=np.uint8)
    for k, v in ASPRS_TO_SURFACE.items():
        out[cls_arr == k] = v
    return out


def detect_unit_scale(header) -> tuple[float, str]:
    """Detect LAS/LAZ linear units from GeoKeyDirectoryTag (34735): 9001=m, 9002=ft, 9003=US survey ft."""
    for v in header.vlrs:
        if hasattr(v, "geo_keys"):
            for gk in v.geo_keys:
                if gk.id in (3076, 2052, 4099):
                    if gk.value_offset == 9003:
                        return 1200.0 / 3937.0, "US survey foot -> meters (0.30480061)"
                    if gk.value_offset == 9002:
                        return 0.3048, "International foot -> meters (0.3048)"
                    if gk.value_offset == 9001:
                        return 1.0, "meters (1.0)"
    return 1.0, "unspecified (assumed meters, 1.0)"


def cmd_inspect(args: argparse.Namespace) -> None:
    path = args.input
    with laspy.open(path) as reader:
        h = reader.header
        unit_scale, unit_desc = detect_unit_scale(h)
        if args.unit_scale is not None:
            unit_scale = float(args.unit_scale)
            unit_desc = f"manual override ({unit_scale})"
        n_pts = h.point_count
        mins = np.array(h.mins, dtype=np.float64) * unit_scale
        maxs = np.array(h.maxs, dtype=np.float64) * unit_scale
        span = maxs - mins
        area = max(span[0] * span[1], 1e-6)

        print(f"File: {path}")
        print(f"LAS version: {h.version}, point_format: {h.point_format.id}, units: {unit_desc}")
        print(f"Point count: {n_pts:,}")
        print(f"X (m): [{mins[0]:.3f}, {maxs[0]:.3f}]  span = {span[0]:.2f} m")
        print(f"Y (m): [{mins[1]:.3f}, {maxs[1]:.3f}]  span = {span[1]:.2f} m")
        print(f"Z (m): [{mins[2]:.3f}, {maxs[2]:.3f}]  span = {span[2]:.2f} m")
        print(f"BBox area: {area:.1f} m^2 ({area/1e4:.3f} ha), mean density: {n_pts/area:.1f} pts/m^2")
        print(f"Dimensions: {list(h.point_format.dimension_names)}")

        # Stream-accumulate coarse preview grid (min z, max z, count)
        res = args.preview_res
        gx = int(np.floor(span[0] / res)) + 1
        gy = int(np.floor(span[1] / res)) + 1
        z_min_grid = np.full((gy, gx), np.inf, dtype=np.float32)
        z_max_grid = np.full((gy, gx), -np.inf, dtype=np.float32)
        cnt_grid = np.zeros((gy, gx), dtype=np.uint32)

        cls_counts = np.zeros(256, dtype=np.int64)
        last_ret_count = 0
        z_samples = []
        sample_stride = max(1, n_pts // 200_000)

        for chunk in reader.chunk_iterator(2_000_000):
            x = np.asarray(chunk.x, dtype=np.float64) * unit_scale - mins[0]
            y = np.asarray(chunk.y, dtype=np.float64) * unit_scale - mins[1]
            z = (np.asarray(chunk.z, dtype=np.float64) * unit_scale).astype(np.float32)

            ix = np.clip((x / res).astype(np.int32), 0, gx - 1)
            iy = np.clip((y / res).astype(np.int32), 0, gy - 1)

            np.minimum.at(z_min_grid, (iy, ix), z)
            np.maximum.at(z_max_grid, (iy, ix), z)
            np.add.at(cnt_grid, (iy, ix), 1)

            if hasattr(chunk, "classification"):
                bc = np.bincount(np.asarray(chunk.classification, dtype=np.uint8), minlength=256)
                cls_counts += bc
            if hasattr(chunk, "return_number") and hasattr(chunk, "number_of_returns"):
                rn = np.asarray(chunk.return_number)
                nr = np.asarray(chunk.number_of_returns)
                last_ret_count += int(np.sum((rn == nr) | (nr == 0)))

            z_samples.append(z[::sample_stride])

        z_all = np.concatenate(z_samples) if z_samples else np.array([], dtype=np.float32)
        if z_all.size > 0:
            qs = np.percentile(z_all, [1, 5, 10, 25, 50, 75, 90, 95, 99])
            print("Z percentiles (m):", ", ".join(f"p{p}={v:.2f}" for p, v in zip([1,5,10,25,50,75,90,95,99], qs)))
        print(f"Last-return ratio: {100.0 * last_ret_count / max(n_pts, 1):.2f}%")
        nonzero_cls = [(i, int(c)) for i, c in enumerate(cls_counts) if c > 0]
        print("ASPRS classes:", nonzero_cls)

        valid_cells = cnt_grid > 0
        occ_area = float(np.sum(valid_cells)) * res * res
        print(f"Occupied area ({res:.2f} m cells): {occ_area:.1f} m^2 ({occ_area/1e4:.3f} ha), "
              f"occupied-cell density: {n_pts/max(occ_area,1.0):.1f} pts/m^2")

        if args.preview:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
            z_lo = np.where(valid_cells, z_min_grid - float(np.nanpercentile(z_min_grid[valid_cells], 2)), np.nan)
            dz = np.where(valid_cells, z_max_grid - z_min_grid, np.nan)
            # Compute local slope of z_min_grid
            gy_grad, gx_grad = np.gradient(z_lo, res)
            slope_deg = np.degrees(np.arctan(np.hypot(gx_grad, gy_grad)))

            extent = [0.0, gx * res, 0.0, gy * res]
            im0 = axes[0].imshow(z_lo, origin="lower", extent=extent, cmap="terrain",
                                 vmin=0.0, vmax=float(np.nanpercentile(z_lo, 95)))
            axes[0].set_title("Min-Z Elevation Above p2 (m)")
            axes[0].set_xlabel("Local X (m)")
            axes[0].set_ylabel("Local Y (m)")
            plt.colorbar(im0, ax=axes[0], shrink=0.8)

            im1 = axes[1].imshow(slope_deg, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=35.0)
            axes[1].set_title("Approx. Ground Slope (deg)")
            axes[1].set_xlabel("Local X (m)")
            plt.colorbar(im1, ax=axes[1], shrink=0.8)

            im2 = axes[2].imshow(np.log1p(dz), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=3.5)
            axes[2].set_title("log(1 + Z_max - Z_min) Structures/Trees")
            axes[2].set_xlabel("Local X (m)")
            plt.colorbar(im2, ax=axes[2], shrink=0.8)

            for ax in axes:
                ax.grid(True, alpha=0.3, linestyle="--")

            fig.suptitle(f"{os.path.basename(path)} ({n_pts:,} pts, {span[0]:.0f}x{span[1]:.0f} m)")
            plt.tight_layout()
            os.makedirs(os.path.dirname(os.path.abspath(args.preview)), exist_ok=True)
            plt.savefig(args.preview)
            plt.close(fig)
            print(f"Saved preview image to: {args.preview}")


def cmd_export(args: argparse.Namespace) -> None:
    path = args.input
    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with laspy.open(path) as reader:
        h = reader.header
        unit_scale, unit_desc = detect_unit_scale(h)
        if args.unit_scale is not None:
            unit_scale = float(args.unit_scale)
            unit_desc = f"manual override ({unit_scale})"
        print(f"Export units: {unit_desc}")
        mins = np.array(h.mins, dtype=np.float64) * unit_scale
        maxs = np.array(h.maxs, dtype=np.float64) * unit_scale
        span = maxs - mins

        xmin = args.xmin if args.xmin is not None else 0.0
        xmax = args.xmax if args.xmax is not None else float(span[0])
        ymin = args.ymin if args.ymin is not None else 0.0
        ymax = args.ymax if args.ymax is not None else float(span[1])
        zmin = args.zmin if args.zmin is not None else -1e9
        zmax = args.zmax if args.zmax is not None else 1e9

        origin_x = mins[0] + xmin
        origin_y = mins[1] + ymin
        origin_z = mins[2]

        xs_list, ys_list, zs_list, surf_list, flag_list = [], [], [], [], []
        kept_total = 0

        for chunk in reader.chunk_iterator(2_000_000):
            x = np.asarray(chunk.x, dtype=np.float64) * unit_scale - mins[0]
            y = np.asarray(chunk.y, dtype=np.float64) * unit_scale - mins[1]
            z = np.asarray(chunk.z, dtype=np.float64) * unit_scale - mins[2]

            mask = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax) & (z >= zmin) & (z <= zmax)
            if not np.any(mask):
                continue

            lx = (x[mask] - xmin).astype(np.float32)
            ly = (y[mask] - ymin).astype(np.float32)
            lz = z[mask].astype(np.float32)

            if hasattr(chunk, "classification"):
                surf = map_asprs_class(np.asarray(chunk.classification, dtype=np.uint8)[mask])
            else:
                surf = np.zeros(lx.shape, dtype=np.uint8)

            if hasattr(chunk, "return_number") and hasattr(chunk, "number_of_returns"):
                rn = np.asarray(chunk.return_number)[mask]
                nr = np.asarray(chunk.number_of_returns)[mask]
                is_last = ((rn == nr) | (nr == 0)).astype(np.uint8)
            else:
                is_last = np.ones(lx.shape, dtype=np.uint8)

            xs_list.append(lx)
            ys_list.append(ly)
            zs_list.append(lz)
            surf_list.append(surf)
            flag_list.append(is_last)
            kept_total += lx.size

        if kept_total == 0:
            print("ERROR: No points in requested ROI.", file=sys.stderr)
            sys.exit(1)

        lx = np.concatenate(xs_list)
        ly = np.concatenate(ys_list)
        lz = np.concatenate(zs_list)
        surf = np.concatenate(surf_list)
        flags = np.concatenate(flag_list)

        # Optional deterministic 3D voxel deduplication to keep dense ULS manageable
        if args.voxel is not None and args.voxel > 0.0:
            v = float(args.voxel)
            vx = np.floor(lx / v).astype(np.int64)
            vy = np.floor(ly / v).astype(np.int64)
            vz = np.floor((lz - float(np.min(lz))) / v).astype(np.int64)
            # Pack into single 64-bit integer key (21 bits each -> up to 2M voxels/axis)
            # Prefer last-return points first by sorting descending on flags.
            keys = (vx << 42) | (vy << 21) | vz
            order = np.lexsort((-flags, keys))
            sorted_keys = keys[order]
            keep_mask = np.empty(sorted_keys.size, dtype=bool)
            keep_mask[0] = True
            keep_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
            unique_idx = order[keep_mask]
            lx = lx[unique_idx]
            ly = ly[unique_idx]
            lz = lz[unique_idx]
            surf = surf[unique_idx]
            flags = flags[unique_idx]

        # Shift Z origin to local min Z of exported cloud for clean readability
        local_z0 = float(np.min(lz))
        lz = (lz - local_z0).astype(np.float32)
        origin_z += local_z0

        n_out = lx.size
        rec_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("surface", "u1"), ("flags", "u1"), ("reserved", "<u2"),
        ])
        records = np.empty(n_out, dtype=rec_dtype)
        records["x"] = lx
        records["y"] = ly
        records["z"] = lz
        records["surface"] = surf
        records["flags"] = flags
        records["reserved"] = 0

        with open(out_path, "wb") as f:
            f.write(struct.pack("<4sIQ3d", MAGIC, VERSION, n_out, origin_x, origin_y, origin_z))
            records.tofile(f)

        print(f"Exported {n_out:,} points (from {kept_total:,} ROI points) to {out_path} "
              f"({os.path.getsize(out_path)/1e6:.2f} MB)")
        print(f"Local bounds: X=[0, {lx.max():.2f}], Y=[0, {ly.max():.2f}], Z=[0, {lz.max():.2f}] m")


def main() -> None:
    parser = argparse.ArgumentParser(description="TerraKin LAZ/LAS point cloud inspector and .tkpc exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect LAZ metadata and optionally render 2D overview")
    p_ins.add_argument("input", help="Path to .laz or .las file")
    p_ins.add_argument("--preview", default=None, help="Output path for 2D preview PNG")
    p_ins.add_argument("--preview-res", type=float, default=1.0, help="Grid resolution (m) for preview")
    p_ins.add_argument("--unit-scale", type=float, default=None, help="Manual linear unit scale to meters")

    p_exp = sub.add_parser("export", help="Export ROI to TerraKin compact binary .tkpc")
    p_exp.add_argument("input", help="Path to .laz or .las file")
    p_exp.add_argument("--out", required=True, help="Output .tkpc path")
    p_exp.add_argument("--xmin", type=float, default=None, help="Local X min relative to file min X (m)")
    p_exp.add_argument("--xmax", type=float, default=None, help="Local X max relative to file min X (m)")
    p_exp.add_argument("--ymin", type=float, default=None, help="Local Y min relative to file min Y (m)")
    p_exp.add_argument("--ymax", type=float, default=None, help="Local Y max relative to file min Y (m)")
    p_exp.add_argument("--zmin", type=float, default=None, help="Local Z min relative to file min Z (m)")
    p_exp.add_argument("--zmax", type=float, default=None, help="Local Z max relative to file min Z (m)")
    p_exp.add_argument("--voxel", type=float, default=0.05, help="3D voxel downsampling size in meters (0 to disable)")
    p_exp.add_argument("--unit-scale", type=float, default=None, help="Manual linear unit scale to meters")

    args = parser.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    else:
        cmd_export(args)


if __name__ == "__main__":
    main()
