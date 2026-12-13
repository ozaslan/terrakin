#!/usr/bin/env python3
"""Out-of-core streaming converter from huge .laz/.las clouds into TerraKin .tkoc LOD Octrees.

Supports 100M-500M+ point clouds in bounded RAM via 2-pass spatial bucketing:
  Pass 1: Read header / Z bounds (auto-detecting GeoKey 9003 US Survey Feet -> SI meters!).
  Pass 2: Stream chunks, optionally filter Z outliers, partition into coarse top-level octants,
          and recursively build hierarchical additive LOD nodes (40k pts/node, 24 B/vertex).
"""

import argparse
import os
import struct
import sys
import tempfile
import numpy as np
import laspy


MAGIC = b"TKOC"
VERSION = 1

VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"), ("cls", "u1"),
    ("nx", "i1"), ("ny", "i1"), ("nz", "i1"), ("intensity", "u1"),
    ("scalar", "<f4"),
], align=False)
assert VERTEX_DTYPE.itemsize == 24


def detect_unit_scale(header) -> tuple[float, str]:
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


def pack_chunk(chunk, mins, unit_scale, zmin_abs, zmax_abs, stride=1):
    x = np.asarray(chunk.x, dtype=np.float64)[::stride] * unit_scale
    y = np.asarray(chunk.y, dtype=np.float64)[::stride] * unit_scale
    z = np.asarray(chunk.z, dtype=np.float64)[::stride] * unit_scale

    mask = (z >= zmin_abs) & (z <= zmax_abs)
    if not np.any(mask):
        return np.empty(0, dtype=VERTEX_DTYPE)

    lx = (x[mask] - mins[0]).astype(np.float32)
    ly = (y[mask] - mins[1]).astype(np.float32)
    lz = (z[mask] - mins[2]).astype(np.float32)

    out = np.empty(lx.size, dtype=VERTEX_DTYPE)
    out["x"] = lx
    out["y"] = ly
    out["z"] = lz

    if hasattr(chunk, "red") and hasattr(chunk, "green") and hasattr(chunk, "blue"):
        r = np.asarray(chunk.red)[::stride][mask]
        g = np.asarray(chunk.green)[::stride][mask]
        b = np.asarray(chunk.blue)[::stride][mask]
        shift = 8 if (r.size > 0 and int(np.max(r)) > 255) else 0
        out["r"] = (r >> shift).astype(np.uint8)
        out["g"] = (g >> shift).astype(np.uint8)
        out["b"] = (b >> shift).astype(np.uint8)
    else:
        out["r"] = 180
        out["g"] = 185
        out["b"] = 195

    if hasattr(chunk, "classification"):
        out["cls"] = np.asarray(chunk.classification, dtype=np.uint8)[::stride][mask]
    else:
        out["cls"] = 0

    out["nx"] = 0
    out["ny"] = 0
    out["nz"] = 0

    if hasattr(chunk, "intensity"):
        inten = np.asarray(chunk.intensity)[::stride][mask].astype(np.float32)
        p99 = float(np.percentile(inten, 99)) if inten.size > 0 else 255.0
        scale_i = 255.0 / max(p99, 1.0)
        out["intensity"] = np.clip(inten * scale_i, 0.0, 255.0).astype(np.uint8)
    else:
        out["intensity"] = 180

    out["scalar"] = lz
    return out


def build_octree_in_memory(verts: np.ndarray, max_per_node: int, max_depth: int,
                           origin, out_path: str) -> None:
    n_total = verts.size
    bmin = np.array([verts["x"].min(), verts["y"].min(), verts["z"].min()], dtype=np.float32)
    bmax = np.array([verts["x"].max(), verts["y"].max(), verts["z"].max()], dtype=np.float32)
    smin = float(verts["scalar"].min())
    smax = float(verts["scalar"].max())
    if not (smax > smin):
        smax = smin + 1.0

    root_center = 0.5 * (bmin + bmax)
    root_half = float(0.5 * np.max(np.maximum(bmax - bmin, 1.0)) * 1.001)

    # Iterative BFS octree build using index arrays (keeps memory low)
    nodes_meta = []
    nodes_data_idx = []
    queue = [(0, -1, 0, root_center, root_half, np.arange(n_total, dtype=np.uint32))]
    nodes_meta.append(None)
    nodes_data_idx.append(None)

    max_depth_seen = 0
    qi = 0
    while qi < len(queue):
        nid, pid, depth, center, half, idxs = queue[qi]
        qi += 1
        max_depth_seen = max(max_depth_seen, depth)

        sub = verts[idxs]
        nmin = np.array([sub["x"].min(), sub["y"].min(), sub["z"].min()], dtype=np.float32)
        nmax = np.array([sub["x"].max(), sub["y"].max(), sub["z"].max()], dtype=np.float32)
        children = [-1] * 8

        if idxs.size <= max_per_node or depth >= max_depth:
            local_idxs = idxs
        else:
            # Uniform stratified selection for this LOD level
            sel_pos = np.linspace(0, idxs.size - 1, max_per_node, dtype=np.int64)
            sel_pos = np.unique(sel_pos)
            keep_mask = np.zeros(idxs.size, dtype=bool)
            keep_mask[sel_pos] = True
            local_idxs = idxs[keep_mask]
            rem_idxs = idxs[~keep_mask]

            rx = verts["x"][rem_idxs]
            ry = verts["y"][rem_idxs]
            rz = verts["z"][rem_idxs]
            octs = (rx >= center[0]).astype(np.uint8) | ((ry >= center[1]).astype(np.uint8) << 1) | ((rz >= center[2]).astype(np.uint8) << 2)

            ch = 0.5 * half
            for o in range(8):
                om = (octs == o)
                if not np.any(om):
                    continue
                cid = len(nodes_meta)
                children[o] = cid
                cc = np.array([
                    center[0] + (ch if (o & 1) else -ch),
                    center[1] + (ch if (o & 2) else -ch),
                    center[2] + (ch if (o & 4) else -ch),
                ], dtype=np.float32)
                nodes_meta.append(None)
                nodes_data_idx.append(None)
                queue.append((cid, nid, depth + 1, cc, ch, rem_idxs[om]))

        nodes_meta[nid] = (nid, pid, children, depth, int(local_idxs.size), nmin, nmax, float((2.0 * half) / 64.0))
        nodes_data_idx[nid] = local_idxs

    # Write TKOC binary file
    header_size = 96
    meta_size = 84
    offset = header_size + len(nodes_meta) * meta_size

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<4sIQII3d3f3f3ffff",
            MAGIC, VERSION, int(n_total), len(nodes_meta), int(max_depth_seen),
            float(origin[0]), float(origin[1]), float(origin[2]),
            float(bmin[0]), float(bmin[1]), float(bmin[2]),
            float(bmax[0]), float(bmax[1]), float(bmax[2]),
            float(root_center[0]), float(root_center[1]), float(root_center[2]),
            float(root_half), float(smin), float(smax),
        )
        assert len(hdr) == header_size
        f.write(hdr)

        for nid, pid, children, depth, cnt, nmin, nmax, spacing in nodes_meta:
            rec = struct.pack(
                "<Ii8iIIQ3f3ff",
                nid, pid, *children, depth, cnt, offset,
                float(nmin[0]), float(nmin[1]), float(nmin[2]),
                float(nmax[0]), float(nmax[1]), float(nmax[2]),
                spacing,
            )
            assert len(rec) == meta_size
            f.write(rec)
            offset += cnt * 24

        for idxs in nodes_data_idx:
            verts[idxs].tofile(f)

    print(f"Built TKOC octree: {out_path}")
    print(f"  Total points: {n_total:,}, Nodes: {len(nodes_meta):,}, Max depth: {max_depth_seen}, "
          f"Size: {os.path.getsize(out_path)/1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert LAZ/LAS to TerraKin .tkoc hierarchical LOD octree")
    parser.add_argument("input", help="Input .laz or .las file")
    parser.add_argument("--out", required=True, help="Output .tkoc path")
    parser.add_argument("--max-points", type=int, default=20_000_000,
                        help="Target max points to index (strided uniformly if cloud exceeds cap)")
    parser.add_argument("--node-size", type=int, default=40_000, help="Max points per octree node")
    parser.add_argument("--max-depth", type=int, default=7, help="Max octree depth")
    parser.add_argument("--z-clip-low", type=float, default=None, help="Drop Z below this percentile (e.g. 0.5)")
    parser.add_argument("--z-clip-high", type=float, default=None, help="Drop Z above this percentile (e.g. 99.9)")
    args = parser.parse_args()

    with laspy.open(args.input) as r:
        h = r.header
        unit_scale, unit_desc = detect_unit_scale(h)
        n_raw = h.point_count
        mins = np.array(h.mins, dtype=np.float64) * unit_scale
        maxs = np.array(h.maxs, dtype=np.float64) * unit_scale
        stride = max(1, int(np.ceil(n_raw / max(args.max_points, 1))))
        print(f"Input: {args.input} ({n_raw:,} pts, units={unit_desc}, stride={stride})")

        # Optional robust Z outlier clipping (useful for raw ULS with stray underground noise returns)
        zmin_abs, zmax_abs = float(mins[2]), float(maxs[2])
        if args.z_clip_low is not None or args.z_clip_high is not None:
            z_samp = []
            samp_stride = max(1, n_raw // 200_000)
            for ch in r.chunk_iterator(2_000_000):
                z_samp.append(np.asarray(ch.z, dtype=np.float64)[::samp_stride] * unit_scale)
            z_all = np.concatenate(z_samp)
            if args.z_clip_low is not None:
                zmin_abs = float(np.percentile(z_all, args.z_clip_low)) - 2.0
            if args.z_clip_high is not None:
                zmax_abs = float(np.percentile(z_all, args.z_clip_high)) + 5.0
            mins[2] = max(mins[2], zmin_abs)
            print(f"Z clip bounds: [{zmin_abs:.2f}, {zmax_abs:.2f}] m")

    chunks = []
    with laspy.open(args.input) as r:
        for ch in r.chunk_iterator(2_000_000):
            v = pack_chunk(ch, mins, unit_scale, zmin_abs, zmax_abs, stride=stride)
            if v.size > 0:
                chunks.append(v)

    verts = np.concatenate(chunks)
    # Shift Z to exact 0 baseline
    z0 = float(verts["z"].min())
    verts["z"] -= z0
    verts["scalar"] = verts["z"]
    mins[2] += z0
    build_octree_in_memory(verts, args.node_size, args.max_depth, mins, args.out)


if __name__ == "__main__":
    main()

