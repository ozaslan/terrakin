#include "tkp/proc/ortho_bev.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>

namespace tkp {

namespace {

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kRadToDegF = 180.0f / kPiF;

Eigen::Vector3f turboColor(float x) {
  x = std::clamp(x, 0.0f, 1.0f);
  const float x2 = x * x;
  const float x3 = x2 * x;
  const float x4 = x2 * x2;
  const float x5 = x4 * x;
  const float r = 0.13572138f + 4.61539260f * x - 42.66032258f * x2 + 132.13108234f * x3
                  - 152.94239396f * x4 + 59.28637943f * x5;
  const float g = 0.09140261f + 2.19418839f * x + 4.84296658f * x2 - 14.18503333f * x3
                  + 4.27729857f * x4 + 2.82956604f * x5;
  const float b = 0.10667330f + 12.64194608f * x - 60.58204836f * x2 + 110.36276771f * x3
                  - 89.90310912f * x4 + 27.34824973f * x5;
  return Eigen::Vector3f(std::clamp(r, 0.0f, 1.0f),
                         std::clamp(g, 0.0f, 1.0f),
                         std::clamp(b, 0.0f, 1.0f));
}

Eigen::Vector3f terrainColor(float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  const Eigen::Vector3f c0(0.14f, 0.30f, 0.68f);
  const Eigen::Vector3f c1(0.16f, 0.64f, 0.56f);
  const Eigen::Vector3f c2(0.74f, 0.78f, 0.32f);
  const Eigen::Vector3f c3(0.62f, 0.42f, 0.28f);
  const Eigen::Vector3f c4(0.93f, 0.93f, 0.95f);
  if (t < 0.25f) return c0 + (t / 0.25f) * (c1 - c0);
  if (t < 0.55f) return c1 + ((t - 0.25f) / 0.30f) * (c2 - c1);
  if (t < 0.85f) return c2 + ((t - 0.55f) / 0.30f) * (c3 - c2);
  return c3 + ((t - 0.85f) / 0.15f) * (c4 - c3);
}

void morphPass(
    const std::vector<std::uint8_t>& src,
    std::vector<std::uint8_t>& dst,
    int w, int h, int radius, bool dilate) {
  if (w <= 0 || h <= 0 || src.empty()) {
    dst.clear();
    return;
  }
  if (radius <= 0) {
    dst = src;
    return;
  }

  // Exact separable 2D box dilation/erosion in O(1) per pixel via 1D sliding counts.
  const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  std::vector<std::uint8_t> horiz(n, 0u);
  dst.assign(n, 0u);

  const std::uint8_t hit_val = dilate ? 1u : 0u;
  const std::uint8_t out_hit = dilate ? 1u : 0u;
  const std::uint8_t out_miss = dilate ? 0u : 1u;

  // Pass 1: Horizontal 1D window [max(0, x-r), min(w-1, x+r)]
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < h; ++y) {
    const std::uint8_t* row_in = src.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
    std::uint8_t* row_out = horiz.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
    int hits = 0;
    const int init_r = std::min(w - 1, radius);
    for (int x = 0; x <= init_r; ++x) {
      if ((row_in[x] != 0u) == (hit_val != 0u)) ++hits;
    }
    for (int x = 0; x < w; ++x) {
      row_out[x] = (hits > 0) ? out_hit : out_miss;
      const int rem = x - radius;
      if (rem >= 0 && ((row_in[rem] != 0u) == (hit_val != 0u))) --hits;
      const int add = x + radius + 1;
      if (add < w && ((row_in[add] != 0u) == (hit_val != 0u))) ++hits;
    }
  }

  // Pass 2: Vertical 1D window [max(0, y-r), min(h-1, y+r)] in cache-friendly column strips.
  constexpr int kStrip = 64;
  const int num_strips = (w + kStrip - 1) / kStrip;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < num_strips; ++s) {
    const int x0 = s * kStrip;
    const int x1 = std::min(w, x0 + kStrip);
    const int sw = x1 - x0;
    int hits[kStrip];
    for (int j = 0; j < sw; ++j) hits[j] = 0;

    const int init_b = std::min(h - 1, radius);
    for (int y = 0; y <= init_b; ++y) {
      const std::uint8_t* r_in = horiz.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + x0;
      for (int j = 0; j < sw; ++j) {
        if ((r_in[j] != 0u) == (hit_val != 0u)) ++hits[j];
      }
    }
    for (int y = 0; y < h; ++y) {
      std::uint8_t* r_out = dst.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + x0;
      for (int j = 0; j < sw; ++j) {
        r_out[j] = (hits[j] > 0) ? out_hit : out_miss;
      }
      const int rem = y - radius;
      if (rem >= 0) {
        const std::uint8_t* r_rem = horiz.data() + static_cast<std::size_t>(rem) * static_cast<std::size_t>(w) + x0;
        for (int j = 0; j < sw; ++j) {
          if ((r_rem[j] != 0u) == (hit_val != 0u)) --hits[j];
        }
      }
      const int add = y + radius + 1;
      if (add < h) {
        const std::uint8_t* r_add = horiz.data() + static_cast<std::size_t>(add) * static_cast<std::size_t>(w) + x0;
        for (int j = 0; j < sw; ++j) {
          if ((r_add[j] != 0u) == (hit_val != 0u)) ++hits[j];
        }
      }
    }
  }
}

// Exact O(N) 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012)
// in double precision, skipping infinite parabolas to prevent cancellation or overflow.
void edt1D(
    const double* f, double* d, int n,
    std::vector<int>& v, std::vector<double>& z) {
  constexpr double kInf = 1e30;
  constexpr double kInfCut = 0.5 * kInf;
  int q0 = 0;
  while (q0 < n && f[q0] >= kInfCut) ++q0;
  if (q0 >= n) {
    for (int q = 0; q < n; ++q) d[q] = kInf;
    return;
  }

  int k = 0;
  v[0] = q0;
  z[0] = -std::numeric_limits<double>::infinity();
  z[1] = std::numeric_limits<double>::infinity();

  for (int q = q0 + 1; q < n; ++q) {
    if (f[q] >= kInfCut) continue;
    const double dq = static_cast<double>(q);
    double s = 0.0;
    while (true) {
      const int vk = v[static_cast<std::size_t>(k)];
      const double dvk = static_cast<double>(vk);
      s = ((f[q] + dq * dq) - (f[vk] + dvk * dvk)) / (2.0 * (dq - dvk));
      if (s <= z[static_cast<std::size_t>(k)]) {
        if (k == 0) break;
        --k;
      } else {
        break;
      }
    }
    ++k;
    v[static_cast<std::size_t>(k)] = q;
    z[static_cast<std::size_t>(k)] = s;
    z[static_cast<std::size_t>(k + 1)] = std::numeric_limits<double>::infinity();
  }

  k = 0;
  for (int q = 0; q < n; ++q) {
    const double dq = static_cast<double>(q);
    while (z[static_cast<std::size_t>(k + 1)] < dq) {
      ++k;
    }
    const int vk = v[static_cast<std::size_t>(k)];
    const double diff = dq - static_cast<double>(vk);
    d[q] = diff * diff + f[vk];
  }
}

void computeExactEdt2D(
    const std::vector<std::uint8_t>& barrier,
    int w, int h, float gsd_m,
    std::vector<float>& out_dist_m,
    float& out_max_m) {
  constexpr double kInf = 1e30;
  const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  std::vector<double> tmp(n, kInf);
  out_dist_m.assign(n, 0.0f);

  // Pass 1: Along columns (Y)
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<double> f(static_cast<std::size_t>(h));
    std::vector<double> d(static_cast<std::size_t>(h));
    std::vector<int> v(static_cast<std::size_t>(h + 1));
    std::vector<double> z(static_cast<std::size_t>(h + 2));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int x = 0; x < w; ++x) {
      for (int y = 0; y < h; ++y) {
        f[static_cast<std::size_t>(y)] =
            barrier[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)]
                ? 0.0
                : kInf;
      }
      edt1D(f.data(), d.data(), h, v, z);
      for (int y = 0; y < h; ++y) {
        tmp[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)] =
            d[static_cast<std::size_t>(y)];
      }
    }
  }

  // Pass 2: Along rows (X)
  float global_max = 0.0f;
#ifdef _OPENMP
#pragma omp parallel reduction(max : global_max)
#endif
  {
    std::vector<double> d(static_cast<std::size_t>(w));
    std::vector<int> v(static_cast<std::size_t>(w + 1));
    std::vector<double> z(static_cast<std::size_t>(w + 2));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
      const double* row_f = tmp.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
      edt1D(row_f, d.data(), w, v, z);
      float* row_out = out_dist_m.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
      for (int x = 0; x < w; ++x) {
        const double dv = d[static_cast<std::size_t>(x)];
        const float dist =
            (dv < kInf * 0.5)
                ? static_cast<float>(std::sqrt(std::max(0.0, dv)) * static_cast<double>(gsd_m))
                : 0.0f;
        row_out[x] = dist;
        global_max = std::max(global_max, dist);
      }
    }
  }
  out_max_m = std::max(global_max, 0.5f);
}

}  // namespace

std::string bevChannelName(BevChannel ch) {
  switch (ch) {
    case BevChannel::Rgb: return "Orthographic RGB";
    case BevChannel::GroundElevation: return "Ground Depth (Z_ground)";
    case BevChannel::TopElevation: return "Top Surface (Z_top DSM)";
    case BevChannel::OverheadClearance: return "Overhead Clearance (H_clear)";
    case BevChannel::SurfaceNormal: return "Surface Normals (RGB)";
    case BevChannel::SlopeDeg: return "Slope Angle (deg)";
    case BevChannel::Roughness: return "Local Roughness (m)";
    case BevChannel::DepthEdge: return "Depth / Curb Edges (m)";
    case BevChannel::NormalEdge: return "Normal Crease Edges (deg)";
    case BevChannel::CombinedEdge: return "Combined Barrier Edges";
    case BevChannel::EdtClearance: return "EDT Corridor Clearance (m)";
    case BevChannel::DrivableMask: return "Seeded Drivable Road Mask";
    default: return "Unknown";
  }
}

bool OrthoBevStack::worldToPixel(float wx, float wy, int& ix, int& iy) const {
  if (empty() || !std::isfinite(gsd_m) || gsd_m <= 1e-6f ||
      !std::isfinite(origin_x) || !std::isfinite(origin_y) ||
      !std::isfinite(wx) || !std::isfinite(wy)) {
    return false;
  }
  const double fx = std::floor((static_cast<double>(wx) - static_cast<double>(origin_x)) /
                               static_cast<double>(gsd_m));
  const double fy = std::floor((static_cast<double>(wy) - static_cast<double>(origin_y)) /
                               static_cast<double>(gsd_m));
  if (!(fx >= 0.0 && fx < static_cast<double>(width) &&
        fy >= 0.0 && fy < static_cast<double>(height))) {
    return false;
  }
  ix = static_cast<int>(fx);
  iy = static_cast<int>(fy);
  return true;
}

Eigen::Vector2f OrthoBevStack::pixelToWorld(int ix, int iy) const {
  return Eigen::Vector2f(
      origin_x + (static_cast<float>(ix) + 0.5f) * gsd_m,
      origin_y + (static_cast<float>(iy) + 0.5f) * gsd_m);
}

OrthoBevStack buildOrthoBevStack(
    const std::vector<OctreeVertex>& vertices,
    const OrthoBevOptions& opts,
    bool has_start,
    const Eigen::Vector2f& start_xy,
    bool has_goal,
    const Eigen::Vector2f& goal_xy,
    const std::function<void(float)>& progress_cb) {
  OrthoBevStack bev;
  if (vertices.empty() || !std::isfinite(opts.gsd_m) || opts.gsd_m <= 1e-4f) {
    return bev;
  }

  float xmin = std::numeric_limits<float>::infinity();
  float ymin = std::numeric_limits<float>::infinity();
  float zmin = std::numeric_limits<float>::infinity();
  float xmax = -std::numeric_limits<float>::infinity();
  float ymax = -std::numeric_limits<float>::infinity();
  float zmax = -std::numeric_limits<float>::infinity();

  for (const auto& v : vertices) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
    ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
    zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
  }
  if (!std::isfinite(xmin) || !std::isfinite(ymin) || !std::isfinite(zmin)) {
    return bev;
  }

  const double span_x_d = std::max(static_cast<double>(xmax) - static_cast<double>(xmin),
                                   static_cast<double>(opts.gsd_m));
  const double span_y_d = std::max(static_cast<double>(ymax) - static_cast<double>(ymin),
                                   static_cast<double>(opts.gsd_m));
  if (!std::isfinite(span_x_d) || !std::isfinite(span_y_d)) {
    return bev;
  }
  double eff_gsd_d = static_cast<double>(opts.gsd_m);
  const int cap = std::max(64, opts.max_grid_dim);
  const double cap_d = static_cast<double>(cap);
  if (std::ceil(span_x_d / eff_gsd_d) > cap_d || std::ceil(span_y_d / eff_gsd_d) > cap_d) {
    eff_gsd_d = std::max(span_x_d, span_y_d) / static_cast<double>(cap - 2);
  }
  if (!std::isfinite(eff_gsd_d) || eff_gsd_d <= 0.0 ||
      eff_gsd_d > static_cast<double>(std::numeric_limits<float>::max()) * 0.25) {
    return bev;
  }
  const float eff_gsd = static_cast<float>(eff_gsd_d);

  bev.gsd_m = eff_gsd;
  bev.origin_x = xmin - eff_gsd;
  bev.origin_y = ymin - eff_gsd;
  bev.width = static_cast<int>(std::clamp(std::ceil(span_x_d / eff_gsd_d) + 3.0, 4.0, cap_d + 4.0));
  bev.height = static_cast<int>(std::clamp(std::ceil(span_y_d / eff_gsd_d) + 3.0, 4.0, cap_d + 4.0));
  bev.z_min = zmin;
  bev.z_max = (zmax > zmin) ? zmax : (zmin + 1.0f);

  const int w = bev.width;
  const int h = bev.height;
  const std::size_t n = bev.size();

  bev.orig_valid.assign(n, 0u);
  bev.raw_valid.assign(n, 0u);
  bev.valid.assign(n, 0u);
  bev.solid_vertical_obs.assign(n, 0u);
  bev.rgb.assign(n * 3u, 36u);
  bev.z_ground.assign(n, 0.0f);
  bev.z_top.assign(n, 0.0f);
  bev.overhead_clearance.assign(n, std::numeric_limits<float>::infinity());
  bev.normal_xyz.assign(n * 3u, 0.0f);
  for (std::size_t i = 0; i < n; ++i) bev.normal_xyz[i * 3u + 2u] = 1.0f;
  bev.slope_deg.assign(n, 0.0f);
  bev.roughness.assign(n, 0.0f);
  bev.depth_edge.assign(n, 0.0f);
  bev.normal_edge.assign(n, 0.0f);
  bev.combined_edge.assign(n, 0.0f);
  bev.raw_barrier_mask.assign(n, 1u);
  bev.barrier_mask.assign(n, 1u);
  bev.edt_clearance.assign(n, 0.0f);
  bev.drivable_mask.assign(n, 0u);
  bev.wave_dist_m.assign(n, std::numeric_limits<float>::infinity());
  bev.road_close_radius = std::clamp(opts.road_close_radius, 0, 5);
  bev.max_enclosed_hole_area_m2 = std::max(0.0f, opts.max_enclosed_hole_area_m2);
  bev.road_close_max_dz_m = std::max(0.02f, opts.road_close_max_dz_m);
  bev.max_slope_deg = std::max(5.0f, opts.max_slope_deg);

  // Step 1: Bin all finite 3D points into CSR flat contiguous columns (zero per-pixel heap allocs).
  struct BevPt {
    float z;
    std::uint8_t r;
    std::uint8_t g;
    std::uint8_t b;
    std::uint8_t pad;
  };
  constexpr std::uint32_t kInvalidCell = std::numeric_limits<std::uint32_t>::max();
  const std::size_t n_verts = vertices.size();
  std::vector<std::uint32_t> pt_cell(n_verts, kInvalidCell);
  std::vector<std::uint32_t> offsets(n + 1u, 0u);

  const double inv_g = 1.0 / static_cast<double>(eff_gsd);
  const double ox_d = static_cast<double>(bev.origin_x);
  const double oy_d = static_cast<double>(bev.origin_y);
  const double w_d = static_cast<double>(w);
  const double h_d = static_cast<double>(h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < n_verts; ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    const double fx = std::floor((static_cast<double>(v.x) - ox_d) * inv_g);
    const double fy = std::floor((static_cast<double>(v.y) - oy_d) * inv_g);
    if (fx >= 0.0 && fx < w_d && fy >= 0.0 && fy < h_d) {
      const int ix = static_cast<int>(fx);
      const int iy = static_cast<int>(fy);
      pt_cell[i] = static_cast<std::uint32_t>(static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
                                              static_cast<std::size_t>(ix));
    }
  }

  std::size_t total_valid_pts = 0;
  for (std::size_t i = 0; i < n_verts; ++i) {
    const std::uint32_t c = pt_cell[i];
    if (c != kInvalidCell) {
      ++offsets[static_cast<std::size_t>(c) + 1u];
      ++total_valid_pts;
    }
  }
  for (std::size_t idx = 0; idx < n; ++idx) {
    offsets[idx + 1u] += offsets[idx];
  }

  std::vector<BevPt> flat_pts(total_valid_pts);
  std::vector<std::uint32_t> write_pos(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(n));
  for (std::size_t i = 0; i < n_verts; ++i) {
    const std::uint32_t c = pt_cell[i];
    if (c != kInvalidCell) {
      const auto& v = vertices[i];
      flat_pts[write_pos[c]++] = BevPt{v.z, v.r, v.g, v.b, 0u};
    }
  }
  pt_cell.clear();
  pt_cell.shrink_to_fit();
  write_pos.clear();
  write_pos.shrink_to_fit();
  if (progress_cb) progress_cb(0.15f);

  // Step 2: Parallel robust Z_ground, Z_top, H_clear, vertical obstacle, roughness & RGB.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
  for (std::size_t idx = 0; idx < n; ++idx) {
    const std::uint32_t beg = offsets[idx];
    const std::uint32_t end = offsets[idx + 1u];
    const std::size_t k = static_cast<std::size_t>(end - beg);
    if (k == 0u) continue;

    BevPt* col = flat_pts.data() + beg;
    if (k > 1u) {
      std::sort(col, col + k, [](const BevPt& a, const BevPt& b) {
        return a.z < b.z;
      });
    }

    // Robust lowest support anchor: skip isolated 1-point underground noise spikes when k >= 4.
    float z_base = col[0].z;
    if (k >= 4u) {
      for (std::size_t j = 0; j + 2u < k; ++j) {
        if (col[j + 2u].z - col[j].z <= 0.35f) {
          z_base = col[j].z;
          break;
        }
      }
    }

    double dz_sum = 0.0;
    double dz_sq = 0.0;
    double r_sum = 0.0, gr_sum = 0.0, b_sum = 0.0;
    std::size_t g_cnt = 0;
    std::size_t mid_obs_cnt = 0;
    std::size_t canopy_cnt = 0;
    float canopy_low_z = std::numeric_limits<float>::infinity();

    for (std::size_t j = 0; j < k; ++j) {
      const BevPt& pt = col[j];
      const float dz = pt.z - z_base;
      if (dz >= -0.05f && dz <= 0.32f) {
        const double dz_d = static_cast<double>(dz);
        dz_sum += dz_d;
        dz_sq += dz_d * dz_d;
        r_sum += pt.r;
        gr_sum += pt.g;
        b_sum += pt.b;
        ++g_cnt;
      } else if (dz > 0.32f && dz <= 1.90f) {
        ++mid_obs_cnt;
      } else if (dz > 1.90f && dz <= 6.50f) {
        ++canopy_cnt;
        canopy_low_z = std::min(canopy_low_z, pt.z);
      }
    }

    const double mean_dz = (g_cnt > 0u) ? (dz_sum / static_cast<double>(g_cnt)) : 0.0;
    const float zg = (g_cnt > 0u) ? static_cast<float>(static_cast<double>(z_base) + mean_dz) : z_base;
    const float zt = col[std::min(k - 1u, (k * 95u) / 100u)].z;
    const double var = (g_cnt > 1u)
                           ? std::max(0.0, (dz_sq / static_cast<double>(g_cnt)) - mean_dz * mean_dz)
                           : 0.0;

    bev.orig_valid[idx] = 1u;
    bev.valid[idx] = 1u;
    bev.z_ground[idx] = zg;
    bev.z_top[idx] = zt;
    bev.roughness[idx] = static_cast<float>(std::sqrt(var));

    if (mid_obs_cnt >= 2 || (k >= 2 && mid_obs_cnt >= 1 && (zt - zg) > 0.45f && canopy_cnt == 0)) {
      bev.solid_vertical_obs[idx] = 1u;
      bev.overhead_clearance[idx] = 0.0f;
    } else if (canopy_cnt >= 2) {
      bev.overhead_clearance[idx] = std::max(0.0f, canopy_low_z - zg);
    }

    if (g_cnt > 0u) {
      const double inv_gcnt = 1.0 / static_cast<double>(g_cnt);
      bev.rgb[idx * 3u + 0u] = static_cast<std::uint8_t>(std::clamp(r_sum * inv_gcnt, 0.0, 255.0));
      bev.rgb[idx * 3u + 1u] = static_cast<std::uint8_t>(std::clamp(gr_sum * inv_gcnt, 0.0, 255.0));
      bev.rgb[idx * 3u + 2u] = static_cast<std::uint8_t>(std::clamp(b_sum * inv_gcnt, 0.0, 255.0));
    }
  }
  flat_pts.clear();
  flat_pts.shrink_to_fit();
  offsets.clear();
  offsets.shrink_to_fit();
  if (progress_cb) progress_cb(0.35f);

  // Step 3: Validity-masked 3x3 hole filling (fills tiny scan voids WITHOUT bleeding walls).
  for (int iter = 0; iter < std::clamp(opts.hole_fill_iters, 0, 6); ++iter) {
    auto next_valid = bev.valid;
    auto next_zg = bev.z_ground;
    auto next_zt = bev.z_top;
    auto next_rgb = bev.rgb;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 1; y < h - 1; ++y) {
      for (int x = 1; x < w - 1; ++x) {
        const std::size_t idx = static_cast<std::size_t>(y) * w + x;
        if (bev.valid[idx]) continue;

        double zg_s = 0.0, zt_s = 0.0, rs = 0.0, gs = 0.0, bs = 0.0, ws = 0.0;
        int n_ok = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const std::size_t ni = static_cast<std::size_t>(y + dy) * w + (x + dx);
            if (!bev.valid[ni]) continue;
            const double wt = (dx == 0 || dy == 0) ? 1.0 : 0.7;
            zg_s += wt * bev.z_ground[ni];
            zt_s += wt * bev.z_top[ni];
            rs += wt * bev.rgb[ni * 3u + 0u];
            gs += wt * bev.rgb[ni * 3u + 1u];
            bs += wt * bev.rgb[ni * 3u + 2u];
            ws += wt;
            ++n_ok;
          }
        }
        if (n_ok >= 3 && ws > 0.0) {
          next_valid[idx] = 1u;
          next_zg[idx] = static_cast<float>(zg_s / ws);
          next_zt[idx] = static_cast<float>(zt_s / ws);
          next_rgb[idx * 3u + 0u] = static_cast<std::uint8_t>(std::clamp(rs / ws, 0.0, 255.0));
          next_rgb[idx * 3u + 1u] = static_cast<std::uint8_t>(std::clamp(gs / ws, 0.0, 255.0));
          next_rgb[idx * 3u + 2u] = static_cast<std::uint8_t>(std::clamp(bs / ws, 0.0, 255.0));
        }
      }
    }
    bev.valid.swap(next_valid);
    bev.z_ground.swap(next_zg);
    bev.z_top.swap(next_zt);
    bev.rgb.swap(next_rgb);
  }

  // Step 4: Edge-preserving 3x3 bilateral filter on Z_ground (removes 1-2cm noise, keeps curbs sharp).
  std::vector<float> z_smooth = bev.z_ground;
  if (opts.bilateral_smooth) {
    const float inv_2sz2 = 0.5f / std::max(1e-4f, opts.bilateral_sigma_z * opts.bilateral_sigma_z);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 1; y < h - 1; ++y) {
      for (int x = 1; x < w - 1; ++x) {
        const std::size_t idx = static_cast<std::size_t>(y) * w + x;
        if (!bev.valid[idx]) continue;
        const float zc = bev.z_ground[idx];
        double num = zc;
        double den = 1.0;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const std::size_t ni = static_cast<std::size_t>(y + dy) * w + (x + dx);
            if (!bev.valid[ni]) continue;
            const float dz = bev.z_ground[ni] - zc;
            const double w_sp = (dx == 0 || dy == 0) ? 0.65 : 0.40;
            const double w_rg = std::exp(-static_cast<double>(dz * dz * inv_2sz2));
            const double wt = w_sp * w_rg;
            num += wt * bev.z_ground[ni];
            den += wt;
          }
        }
        z_smooth[idx] = static_cast<float>(num / den);
      }
    }
  }
  if (progress_cb) progress_cb(0.55f);

  // Step 5: Exact orthographic surface normals & slope from smoothed Z_ground.
  const float inv_2g = 0.5f / eff_gsd;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * w + x;
      if (!bev.valid[idx]) continue;

      const std::size_t il = static_cast<std::size_t>(y) * w + (x - 1);
      const std::size_t ir = static_cast<std::size_t>(y) * w + (x + 1);
      const std::size_t id = static_cast<std::size_t>(y - 1) * w + x;
      const std::size_t iu = static_cast<std::size_t>(y + 1) * w + x;

      const float zc = z_smooth[idx];
      float dzdx = 0.0f;
      if (bev.valid[il] && bev.valid[ir]) dzdx = (z_smooth[ir] - z_smooth[il]) * inv_2g;
      else if (bev.valid[ir]) dzdx = (z_smooth[ir] - zc) * inv_g;
      else if (bev.valid[il]) dzdx = (zc - z_smooth[il]) * inv_g;

      float dzdy = 0.0f;
      if (bev.valid[id] && bev.valid[iu]) dzdy = (z_smooth[iu] - z_smooth[id]) * inv_2g;
      else if (bev.valid[iu]) dzdy = (z_smooth[iu] - zc) * inv_g;
      else if (bev.valid[id]) dzdy = (zc - z_smooth[id]) * inv_g;

      Eigen::Vector3f n(-dzdx, -dzdy, 1.0f);
      n.normalize();
      bev.normal_xyz[idx * 3u + 0u] = n.x();
      bev.normal_xyz[idx * 3u + 1u] = n.y();
      bev.normal_xyz[idx * 3u + 2u] = n.z();
      bev.slope_deg[idx] = std::acos(std::clamp(n.z(), 0.0f, 1.0f)) * kRadToDegF;
    }
  }

  // Step 6: Tangent-plane depth edges (invariant to smooth ramps!), normal crease edges & barrier mask.
  static constexpr int kDx4[4] = {1, -1, 0, 0};
  static constexpr int kDy4[4] = {0, 0, 1, -1};

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * w + x;
      if (!bev.valid[idx]) {
        bev.barrier_mask[idx] = 1u;
        continue;
      }

      const Eigen::Vector3f np(
          bev.normal_xyz[idx * 3u + 0u],
          bev.normal_xyz[idx * 3u + 1u],
          bev.normal_xyz[idx * 3u + 2u]);
      const float zc = bev.z_ground[idx];

      float max_tan_step = 0.0f;
      float max_norm_ang = 0.0f;
      for (int d = 0; d < 4; ++d) {
        const std::size_t ni = static_cast<std::size_t>(y + kDy4[d]) * w + (x + kDx4[d]);
        if (!bev.valid[ni]) continue;

        const Eigen::Vector3f delta(
            static_cast<float>(kDx4[d]) * eff_gsd,
            static_cast<float>(kDy4[d]) * eff_gsd,
            bev.z_ground[ni] - zc);
        const Eigen::Vector3f nq(
            bev.normal_xyz[ni * 3u + 0u],
            bev.normal_xyz[ni * 3u + 1u],
            bev.normal_xyz[ni * 3u + 2u]);

        // Tangent-plane step deviation is ~0 on smooth ramps and = curb_height at steps/cliffs!
        const float step_pq = std::abs(np.dot(delta));
        const float step_qp = std::abs(nq.dot(delta));
        max_tan_step = std::max(max_tan_step, std::min(step_pq, step_qp));

        const float ang = std::acos(std::clamp(np.dot(nq), -1.0f, 1.0f)) * kRadToDegF;
        max_norm_ang = std::max(max_norm_ang, ang);
      }

      bev.depth_edge[idx] = max_tan_step;
      bev.normal_edge[idx] = max_norm_ang;

      const float e_d = max_tan_step / std::max(opts.depth_edge_thresh_m, 1e-3f);
      const float e_n = max_norm_ang / std::max(opts.normal_edge_thresh_deg, 1.0f);
      const float e_s = bev.slope_deg[idx] / std::max(opts.max_slope_deg, 1.0f);
      const float e_r = bev.roughness[idx] / std::max(opts.max_roughness_m, 1e-3f);
      const float comb = std::max({e_d, e_n, e_s, e_r, bev.solid_vertical_obs[idx] ? 1.5f : 0.0f});
      bev.combined_edge[idx] = comb;
      bev.barrier_mask[idx] = (comb >= 1.0f) ? 1u : 0u;
    }
  }
  if (progress_cb) progress_cb(0.75f);

  // Step 7: Morphological Closing (seals wall pinholes) + Optional Opening (removes road specks).
  if (opts.morph_close_radius > 0) {
    std::vector<std::uint8_t> tmp_m;
    morphPass(bev.barrier_mask, tmp_m, w, h, opts.morph_close_radius, true);
    morphPass(tmp_m, bev.barrier_mask, w, h, opts.morph_close_radius, false);
  }
  if (opts.morph_open_radius > 0) {
    std::vector<std::uint8_t> tmp_m;
    morphPass(bev.barrier_mask, tmp_m, w, h, opts.morph_open_radius, false);
    morphPass(tmp_m, bev.barrier_mask, w, h, opts.morph_open_radius, true);
  }
  // Ensure invalid outer void stays barrier; preserve clean pre-closing masks for interactive re-seeding.
  for (std::size_t i = 0; i < n; ++i) {
    if (!bev.valid[i]) bev.barrier_mask[i] = 1u;
  }
  bev.raw_valid = bev.valid;
  bev.raw_barrier_mask = bev.barrier_mask;
  bev.edt_modified_by_close = false;

  // Step 8: Exact O(H*W) Euclidean Distance Transform (metric corridor clearance!).
  computeExactEdt2D(bev.barrier_mask, w, h, eff_gsd, bev.edt_clearance, bev.max_edt_m);
  if (progress_cb) progress_cb(0.90f);

  // Step 9: 2D Seeded Flood-Fill / Geodesic Wave from Start Cone + Geometry-Gated Road Closing.
  runBevSeededFloodFill(bev, has_start, start_xy, has_goal, goal_xy);

  if (progress_cb) progress_cb(1.0f);
  return bev;
}

void runBevSeededFloodFill(
    OrthoBevStack& bev,
    bool has_start,
    const Eigen::Vector2f& start_xy,
    bool has_goal,
    const Eigen::Vector2f& goal_xy) {
  if (bev.empty()) return;
  const int w = bev.width;
  const int h = bev.height;
  const std::size_t n = bev.size();

  const bool had_prev_close = bev.edt_modified_by_close;
  if (bev.raw_valid.size() == n) {
    bev.valid = bev.raw_valid;
  }
  if (bev.raw_barrier_mask.size() == n) {
    bev.barrier_mask = bev.raw_barrier_mask;
  }
  auto refreshEdtIfNeeded = [&]() {
    if (had_prev_close || bev.closed_hole_pixels > 0) {
      computeExactEdt2D(bev.barrier_mask, w, h, bev.gsd_m, bev.edt_clearance, bev.max_edt_m);
      bev.edt_modified_by_close = (bev.closed_hole_pixels > 0);
    }
  };

  bev.has_start_seed = has_start;
  bev.start_xy = start_xy;
  bev.has_goal = has_goal;
  bev.goal_xy = goal_xy;
  bev.goal_reached = false;
  bev.reachable_pixels = 0;
  bev.reachable_area_m2 = 0.0f;
  bev.closed_hole_pixels = 0;
  bev.wave_dist_m.assign(n, std::numeric_limits<float>::infinity());
  bev.drivable_mask.assign(n, 0u);

  for (std::size_t i = 0; i < n; ++i) {
    if (bev.valid[i] && !bev.barrier_mask[i]) {
      bev.drivable_mask[i] = 1u;  // Unseeded free/flat island (e.g. roofs or other courtyards)
    }
  }

  if (!has_start) {
    // Without a seed, treat all non-barrier pixels as candidate free space.
    for (std::size_t i = 0; i < n; ++i) {
      if (bev.drivable_mask[i] == 1u) {
        bev.drivable_mask[i] = 2u;
        ++bev.reachable_pixels;
      }
    }
  } else {
    int sx = 0, sy = 0;
    if (!bev.worldToPixel(start_xy.x(), start_xy.y(), sx, sy)) {
      refreshEdtIfNeeded();
      return;
    }

    // If the exact clicked pixel sits on a 1-px edge speck, snap to closest free pixel within 1.5 m.
    int seed_x = -1, seed_y = -1;
    const int search_r = static_cast<int>(
        std::clamp(std::ceil(1.5 / static_cast<double>(bev.gsd_m)), 2.0,
                   static_cast<double>(std::max(w, h))));
    std::int64_t best_r2 = std::numeric_limits<std::int64_t>::max();
    for (int dy = -search_r; dy <= search_r; ++dy) {
      for (int dx = -search_r; dx <= search_r; ++dx) {
        const int nx = sx + dx;
        const int ny = sy + dy;
        if (!bev.inBounds(nx, ny)) continue;
        if (!bev.barrier_mask[static_cast<std::size_t>(ny) * w + nx]) {
          const std::int64_t r2 = static_cast<std::int64_t>(dx) * dx + static_cast<std::int64_t>(dy) * dy;
          if (r2 < best_r2) {
            best_r2 = r2;
            seed_x = nx;
            seed_y = ny;
          }
        }
      }
    }
    if (seed_x < 0) {
      refreshEdtIfNeeded();
      return;
    }

    using Item = std::pair<float, std::uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    const std::uint32_t sidx = static_cast<std::uint32_t>(seed_y * w + seed_x);
    bev.wave_dist_m[sidx] = 0.0f;
    pq.emplace(0.0f, sidx);

    static constexpr int kDx8[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    static constexpr int kDy8[8] = {0, 0, 1, -1, 1, 1, -1, -1};
    const float step_diag = bev.gsd_m * 1.41421356f;

    while (!pq.empty()) {
      const auto [d_cur, idx] = pq.top();
      pq.pop();
      if (bev.drivable_mask[idx] == 2u) continue;
      bev.drivable_mask[idx] = 2u;
      ++bev.reachable_pixels;

      const int cx = static_cast<int>(idx % static_cast<std::uint32_t>(w));
      const int cy = static_cast<int>(idx / static_cast<std::uint32_t>(w));
      for (int k = 0; k < 8; ++k) {
        const int nx = cx + kDx8[k];
        const int ny = cy + kDy8[k];
        if (!bev.inBounds(nx, ny)) continue;
        const std::uint32_t nidx = static_cast<std::uint32_t>(ny * w + nx);
        if (bev.barrier_mask[nidx] || bev.drivable_mask[nidx] == 2u) continue;
        const float nd = d_cur + ((k < 4) ? bev.gsd_m : step_diag);
        if (nd < bev.wave_dist_m[nidx]) {
          bev.wave_dist_m[nidx] = nd;
          pq.emplace(nd, nidx);
        }
      }
    }
  }

  // Stage A: Geometry-Gated Morphological Closing on the reachable road mask (drivable_mask == 2).
  // Closes scan voids & transient asphalt noise specks while strictly protecting solid vertical
  // obstacles (poles, trunks, cars) and elevation-discontinuous islands (curbs, medians, potholes).
  const float max_dz = std::max(0.02f, bev.road_close_max_dz_m);
  const float max_slope_allow = bev.max_slope_deg * 1.35f;

  if (bev.road_close_radius > 0 && bev.reachable_pixels > 0) {
    const int r = std::clamp(bev.road_close_radius, 1, 5);
    std::vector<std::uint8_t> road0(n, 0u);
    for (std::size_t i = 0; i < n; ++i) {
      if (bev.drivable_mask[i] == 2u) road0[i] = 1u;
    }
    std::vector<std::uint8_t> dil, closed;
    morphPass(road0, dil, w, h, r, true);
    morphPass(dil, closed, w, h, r, false);

    struct CloseFill {
      std::size_t idx = 0;
      float z_interp = 0.0f;
      Eigen::Vector3f n_interp = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
      float wave_d = 0.0f;
      std::uint8_t rgb[3] = {90, 94, 100};
    };
    std::vector<CloseFill> accepted;

    const int wr = r + 1;
    for (int y = 1; y < h - 1; ++y) {
      for (int x = 1; x < w - 1; ++x) {
        const std::size_t idx = static_cast<std::size_t>(y) * w + x;
        if (!closed[idx] || road0[idx]) continue;
        // Strict physical gate 1: never erase a real solid vertical obstacle (pole/trunk/car).
        if (bev.solid_vertical_obs[idx]) continue;

        double z_num = 0.0, w_sum = 0.0;
        double nx_s = 0.0, ny_s = 0.0, nz_s = 0.0;
        double r_s = 0.0, g_s = 0.0, b_s = 0.0;
        float min_wave = std::numeric_limits<float>::infinity();
        int n_road = 0;
        bool has_l = false, has_r = false, has_u = false, has_d = false;

        const int y0 = std::max(0, y - wr);
        const int y1 = std::min(h - 1, y + wr);
        const int x0 = std::max(0, x - wr);
        const int x1 = std::min(w - 1, x + wr);
        for (int ny = y0; ny <= y1; ++ny) {
          for (int nx = x0; nx <= x1; ++nx) {
            const std::size_t ni = static_cast<std::size_t>(ny) * w + nx;
            if (!road0[ni]) continue;
            const int dx_i = x - nx;
            const int dy_i = y - ny;
            if (dx_i > 0) has_l = true;
            if (dx_i < 0) has_r = true;
            if (dy_i > 0) has_d = true;
            if (dy_i < 0) has_u = true;

            const float dist = std::hypot(static_cast<float>(dx_i), static_cast<float>(dy_i));
            const double wt = 1.0 / std::max(0.5, static_cast<double>(dist));
            // Slope-invariant tangent-plane elevation prediction from neighbor q to pixel p.
            const float nqx = bev.normal_xyz[ni * 3u + 0u];
            const float nqy = bev.normal_xyz[ni * 3u + 1u];
            const float nqz = std::max(0.30f, bev.normal_xyz[ni * 3u + 2u]);
            const float z_pred = bev.z_ground[ni] -
                                 (nqx * (static_cast<float>(dx_i) * bev.gsd_m) +
                                  nqy * (static_cast<float>(dy_i) * bev.gsd_m)) / nqz;
            z_num += wt * static_cast<double>(z_pred);
            nx_s += wt * static_cast<double>(nqx);
            ny_s += wt * static_cast<double>(nqy);
            nz_s += wt * static_cast<double>(bev.normal_xyz[ni * 3u + 2u]);
            r_s += wt * static_cast<double>(bev.rgb[ni * 3u + 0u]);
            g_s += wt * static_cast<double>(bev.rgb[ni * 3u + 1u]);
            b_s += wt * static_cast<double>(bev.rgb[ni * 3u + 2u]);
            w_sum += wt;
            if (std::isfinite(bev.wave_dist_m[ni])) {
              min_wave = std::min(min_wave, bev.wave_dist_m[ni] + dist * bev.gsd_m);
            }
            ++n_road;
          }
        }

        // Must be bracketed by road on opposite sides (never expand outside map perimeter).
        if (n_road < 3 || !((has_l && has_r) || (has_u && has_d)) || w_sum <= 0.0) continue;

        const float z_interp = static_cast<float>(z_num / w_sum);
        // Strict physical gate 2: if real ground points exist here, elevation must match road plane!
        if (bev.orig_valid[idx]) {
          if (std::abs(bev.z_ground[idx] - z_interp) > max_dz) continue;
          if (bev.slope_deg[idx] > max_slope_allow) continue;
        }

        CloseFill cf;
        cf.idx = idx;
        cf.z_interp = z_interp;
        Eigen::Vector3f ni_v(
            static_cast<float>(nx_s / w_sum),
            static_cast<float>(ny_s / w_sum),
            static_cast<float>(nz_s / w_sum));
        cf.n_interp = (ni_v.norm() > 1e-4f) ? ni_v.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        cf.wave_d = min_wave;
        cf.rgb[0] = static_cast<std::uint8_t>(std::clamp(r_s / w_sum, 0.0, 255.0));
        cf.rgb[1] = static_cast<std::uint8_t>(std::clamp(g_s / w_sum, 0.0, 255.0));
        cf.rgb[2] = static_cast<std::uint8_t>(std::clamp(b_s / w_sum, 0.0, 255.0));
        accepted.push_back(cf);
      }
    }

    for (const auto& cf : accepted) {
      const std::size_t idx = cf.idx;
      bev.drivable_mask[idx] = 2u;
      bev.barrier_mask[idx] = 0u;
      if (!bev.orig_valid[idx]) {
        const bool was_valid = (bev.valid[idx] != 0u);
        bev.valid[idx] = 1u;
        bev.z_ground[idx] = cf.z_interp;
        bev.z_top[idx] = was_valid ? std::max(bev.z_top[idx], cf.z_interp) : cf.z_interp;
        bev.normal_xyz[idx * 3u + 0u] = cf.n_interp.x();
        bev.normal_xyz[idx * 3u + 1u] = cf.n_interp.y();
        bev.normal_xyz[idx * 3u + 2u] = cf.n_interp.z();
        bev.slope_deg[idx] = std::acos(std::clamp(cf.n_interp.z(), 0.0f, 1.0f)) * kRadToDegF;
        bev.rgb[idx * 3u + 0u] = cf.rgb[0];
        bev.rgb[idx * 3u + 1u] = cf.rgb[1];
        bev.rgb[idx * 3u + 2u] = cf.rgb[2];
      }
      if (std::isfinite(cf.wave_d)) bev.wave_dist_m[idx] = cf.wave_d;
      ++bev.reachable_pixels;
      ++bev.closed_hole_pixels;
    }
  }

  // Stage B: Safe Enclosed Interior Hole Fill (closes larger scan shadow voids up to max_hole_area_m2
  // completely enclosed by road, rejecting any component containing a vertical obstacle or curb/pit).
  if (bev.max_enclosed_hole_area_m2 > 0.0f && bev.reachable_pixels > 0) {
    const std::size_t max_hole_px = static_cast<std::size_t>(
        std::ceil(bev.max_enclosed_hole_area_m2 / std::max(1e-4f, bev.gsd_m * bev.gsd_m)));
    std::vector<std::uint8_t> visited(n, 0u);
    std::vector<std::uint32_t> comp;
    std::vector<std::uint32_t> bnd;
    std::vector<std::uint8_t> bnd_mark(n, 0u);
    std::vector<std::uint32_t> q;
    static constexpr int kDx4[4] = {1, -1, 0, 0};
    static constexpr int kDy4[4] = {0, 0, 1, -1};

    for (int y = 1; y < h - 1; ++y) {
      for (int x = 1; x < w - 1; ++x) {
        const std::size_t start_i = static_cast<std::size_t>(y) * w + x;
        if (visited[start_i] || bev.drivable_mask[start_i] == 2u) continue;

        comp.clear();
        bnd.clear();
        q.clear();
        visited[start_i] = 1u;
        q.push_back(static_cast<std::uint32_t>(start_i));
        bool touches_border = false;
        bool has_solid_obs = false;

        for (std::size_t head = 0; head < q.size(); ++head) {
          const std::uint32_t cur = q[head];
          comp.push_back(cur);
          if (bev.solid_vertical_obs[cur]) has_solid_obs = true;

          const int cx = static_cast<int>(cur % static_cast<std::uint32_t>(w));
          const int cy = static_cast<int>(cur / static_cast<std::uint32_t>(w));
          if (cx == 0 || cx == w - 1 || cy == 0 || cy == h - 1) {
            touches_border = true;
          }
          for (int k = 0; k < 4; ++k) {
            const int nx = cx + kDx4[k];
            const int ny = cy + kDy4[k];
            if (!bev.inBounds(nx, ny)) continue;
            const std::uint32_t ni = static_cast<std::uint32_t>(ny * w + nx);
            if (bev.drivable_mask[ni] == 2u) {
              if (!bnd_mark[ni]) {
                bnd_mark[ni] = 1u;
                bnd.push_back(ni);
              }
            } else if (!visited[ni]) {
              visited[ni] = 1u;
              q.push_back(ni);
            }
          }
        }

        for (const std::uint32_t bi : bnd) bnd_mark[bi] = 0u;
        if (touches_border || has_solid_obs || comp.size() > max_hole_px || bnd.size() < 4u) {
          continue;
        }

        // Fit an inclined road plane z(x,y) = a*(x-xm) + b*(y-ym) + c to the enclosing road ring.
        double xm = 0.0, ym = 0.0, zm = 0.0;
        double rm = 0.0, gm = 0.0, bm = 0.0;
        float min_wave = std::numeric_limits<float>::infinity();
        for (const std::uint32_t bi : bnd) {
          const int bx = static_cast<int>(bi % static_cast<std::uint32_t>(w));
          const int by = static_cast<int>(bi / static_cast<std::uint32_t>(w));
          xm += static_cast<double>(bx) * bev.gsd_m;
          ym += static_cast<double>(by) * bev.gsd_m;
          zm += static_cast<double>(bev.z_ground[bi]);
          rm += static_cast<double>(bev.rgb[bi * 3u + 0u]);
          gm += static_cast<double>(bev.rgb[bi * 3u + 1u]);
          bm += static_cast<double>(bev.rgb[bi * 3u + 2u]);
          if (std::isfinite(bev.wave_dist_m[bi])) {
            min_wave = std::min(min_wave, bev.wave_dist_m[bi]);
          }
        }
        const double inv_b = 1.0 / static_cast<double>(bnd.size());
        xm *= inv_b; ym *= inv_b; zm *= inv_b;
        const std::uint8_t fill_r = static_cast<std::uint8_t>(std::clamp(rm * inv_b, 0.0, 255.0));
        const std::uint8_t fill_g = static_cast<std::uint8_t>(std::clamp(gm * inv_b, 0.0, 255.0));
        const std::uint8_t fill_b = static_cast<std::uint8_t>(std::clamp(bm * inv_b, 0.0, 255.0));

        Eigen::Matrix3d ata = Eigen::Matrix3d::Zero();
        Eigen::Vector3d atb = Eigen::Vector3d::Zero();
        for (const std::uint32_t bi : bnd) {
          const int bx = static_cast<int>(bi % static_cast<std::uint32_t>(w));
          const int by = static_cast<int>(bi / static_cast<std::uint32_t>(w));
          const double dx = static_cast<double>(bx) * bev.gsd_m - xm;
          const double dy = static_cast<double>(by) * bev.gsd_m - ym;
          const double dz = static_cast<double>(bev.z_ground[bi]) - zm;
          const Eigen::Vector3d row(dx, dy, 1.0);
          ata += row * row.transpose();
          atb += row * dz;
        }
        ata(0, 0) += 1e-4;
        ata(1, 1) += 1e-4;
        ata(2, 2) += 1e-6;
        const Eigen::Vector3d coeff = ata.ldlt().solve(atb);
        const Eigen::Vector3f plane_n(
            static_cast<float>(-coeff.x()),
            static_cast<float>(-coeff.y()),
            1.0f);
        const Eigen::Vector3f n_unit = plane_n.normalized();
        const float plane_slope = std::acos(std::clamp(n_unit.z(), 0.0f, 1.0f)) * kRadToDegF;
        if (plane_slope > max_slope_allow) continue;

        // Verify every original valid pixel inside the enclosed hole agrees with the road plane.
        // Rejects raised curb islands, medians, and deep potholes!
        bool elev_ok = true;
        for (const std::uint32_t pi : comp) {
          if (!bev.orig_valid[pi]) continue;
          const int px = static_cast<int>(pi % static_cast<std::uint32_t>(w));
          const int py = static_cast<int>(pi / static_cast<std::uint32_t>(w));
          const double dx = static_cast<double>(px) * bev.gsd_m - xm;
          const double dy = static_cast<double>(py) * bev.gsd_m - ym;
          const float zp = static_cast<float>(zm + coeff.x() * dx + coeff.y() * dy + coeff.z());
          if (std::abs(bev.z_ground[pi] - zp) > max_dz) {
            elev_ok = false;
            break;
          }
        }
        if (!elev_ok) continue;

        for (const std::uint32_t pi : comp) {
          const int px = static_cast<int>(pi % static_cast<std::uint32_t>(w));
          const int py = static_cast<int>(pi / static_cast<std::uint32_t>(w));
          const double dx = static_cast<double>(px) * bev.gsd_m - xm;
          const double dy = static_cast<double>(py) * bev.gsd_m - ym;
          const float zp = static_cast<float>(zm + coeff.x() * dx + coeff.y() * dy + coeff.z());

          bev.drivable_mask[pi] = 2u;
          bev.barrier_mask[pi] = 0u;
          if (!bev.orig_valid[pi]) {
            const bool was_valid = (bev.valid[pi] != 0u);
            bev.valid[pi] = 1u;
            bev.z_ground[pi] = zp;
            bev.z_top[pi] = was_valid ? std::max(bev.z_top[pi], zp) : zp;
            bev.normal_xyz[pi * 3u + 0u] = n_unit.x();
            bev.normal_xyz[pi * 3u + 1u] = n_unit.y();
            bev.normal_xyz[pi * 3u + 2u] = n_unit.z();
            bev.slope_deg[pi] = plane_slope;
            bev.rgb[pi * 3u + 0u] = fill_r;
            bev.rgb[pi * 3u + 1u] = fill_g;
            bev.rgb[pi * 3u + 2u] = fill_b;
          }
          if (std::isfinite(min_wave)) {
            bev.wave_dist_m[pi] = min_wave + bev.gsd_m;
          }
          ++bev.reachable_pixels;
          ++bev.closed_hole_pixels;
        }
      }
    }
  }

  // Refresh exact EDT clearance whenever hole closure added or reverted cleared pixels.
  refreshEdtIfNeeded();

  bev.reachable_area_m2 = static_cast<float>(bev.reachable_pixels) * bev.gsd_m * bev.gsd_m;

  if (has_goal) {
    int gx = 0, gy = 0;
    if (bev.worldToPixel(goal_xy.x(), goal_xy.y(), gx, gy)) {
      const int gr = static_cast<int>(
          std::clamp(std::ceil(1.25 / static_cast<double>(bev.gsd_m)), 2.0,
                     static_cast<double>(std::max(w, h))));
      for (int dy = -gr; dy <= gr && !bev.goal_reached; ++dy) {
        for (int dx = -gr; dx <= gr && !bev.goal_reached; ++dx) {
          if (bev.inBounds(gx + dx, gy + dy) &&
              bev.drivable_mask[static_cast<std::size_t>(gy + dy) * w + (gx + dx)] == 2u) {
            bev.goal_reached = true;
          }
        }
      }
    }
  }
}

void projectBevToPointCloud(
    const OrthoBevStack& bev,
    std::vector<OctreeVertex>& vertices,
    bool scalar_is_edt) {
  if (bev.empty() || vertices.empty()) return;
  const int w = bev.width;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    auto& v = vertices[i];
    int ix = 0, iy = 0;
    if (!std::isfinite(v.z) || !bev.worldToPixel(v.x, v.y, ix, iy)) {
      v.cls = 0;
      v.scalar = 0.0f;
      continue;
    }
    const std::size_t idx = static_cast<std::size_t>(iy) * w + ix;
    const float dz = v.z - bev.z_ground[idx];
    const std::uint8_t dm = bev.drivable_mask[idx];

    if (dm == 2u) {
      if (dz >= -0.35f && dz <= 0.35f) {
        v.cls = 1;  // Reachable drivable ground
        packNormal(v, Eigen::Vector3f(
                          bev.normal_xyz[idx * 3u + 0u],
                          bev.normal_xyz[idx * 3u + 1u],
                          bev.normal_xyz[idx * 3u + 2u]));
      } else if (dz > 1.85f) {
        v.cls = 4;  // Overhead tree canopy / archway
      } else {
        v.cls = 6;  // Low obstacle or underground stray outlier
      }
    } else if (dm == 1u) {
      v.cls = 5;    // Disconnected flat island (e.g. roof / walled yard)
    } else {
      v.cls = 6;    // Barrier / edge / wall / steep slope
    }
    v.scalar = scalar_is_edt ? bev.edt_clearance[idx] : bev.combined_edge[idx];
  }
}

TriangleMesh extractBevDrivableMesh(
    const OrthoBevStack& bev,
    bool only_reachable_if_seeded,
    float max_edge_jump_m) {
  TriangleMesh mesh;
  if (bev.empty()) return mesh;
  const int w = bev.width;
  const int h = bev.height;
  const std::uint8_t min_dm = (only_reachable_if_seeded && bev.has_start_seed) ? 2u : 1u;

  std::vector<std::int32_t> vid(bev.size(), -1);
  const float dz_span = std::max(bev.z_max - bev.z_min, 1e-3f);

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * w + x;
      if (!bev.valid[idx] || bev.drivable_mask[idx] < min_dm) continue;
      vid[idx] = static_cast<std::int32_t>(mesh.vertices.size());
      const Eigen::Vector2f xy = bev.pixelToWorld(x, y);
      mesh.vertices.emplace_back(xy.x(), xy.y(), bev.z_ground[idx]);
      mesh.normals.emplace_back(
          bev.normal_xyz[idx * 3u + 0u],
          bev.normal_xyz[idx * 3u + 1u],
          bev.normal_xyz[idx * 3u + 2u]);
      mesh.colors.push_back(terrainColor((bev.z_ground[idx] - bev.z_min) / dz_span));
    }
  }

  auto okJump = [&](std::int32_t a, std::int32_t b) {
    return std::abs(mesh.vertices[static_cast<std::size_t>(a)].z() -
                    mesh.vertices[static_cast<std::size_t>(b)].z()) <= max_edge_jump_m;
  };

  for (int y = 0; y < h - 1; ++y) {
    for (int x = 0; x < w - 1; ++x) {
      const std::int32_t v00 = vid[static_cast<std::size_t>(y) * w + x];
      const std::int32_t v10 = vid[static_cast<std::size_t>(y) * w + (x + 1)];
      const std::int32_t v01 = vid[static_cast<std::size_t>(y + 1) * w + x];
      const std::int32_t v11 = vid[static_cast<std::size_t>(y + 1) * w + (x + 1)];
      if (v00 >= 0 && v10 >= 0 && v11 >= 0 && okJump(v00, v10) && okJump(v10, v11) && okJump(v00, v11)) {
        mesh.indices.push_back(static_cast<std::uint32_t>(v00));
        mesh.indices.push_back(static_cast<std::uint32_t>(v10));
        mesh.indices.push_back(static_cast<std::uint32_t>(v11));
      }
      if (v00 >= 0 && v11 >= 0 && v01 >= 0 && okJump(v00, v11) && okJump(v11, v01) && okJump(v00, v01)) {
        mesh.indices.push_back(static_cast<std::uint32_t>(v00));
        mesh.indices.push_back(static_cast<std::uint32_t>(v11));
        mesh.indices.push_back(static_cast<std::uint32_t>(v01));
      }
    }
  }
  return mesh;
}

void renderBevChannelRgb8(
    const OrthoBevStack& bev,
    BevChannel channel,
    std::vector<std::uint8_t>& out_rgb,
    bool overlay_markers) {
  if (bev.empty()) {
    out_rgb.clear();
    return;
  }
  const int w = bev.width;
  const int h = bev.height;
  out_rgb.assign(bev.size() * 3u, 18u);

  const float z_span = std::max(bev.z_max - bev.z_min, 0.5f);
  float max_wave = 1.0f;
  if (channel == BevChannel::DrivableMask) {
    for (std::size_t i = 0; i < bev.size(); ++i) {
      if (std::isfinite(bev.wave_dist_m[i])) max_wave = std::max(max_wave, bev.wave_dist_m[i]);
    }
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < h; ++row) {
    // Flip Y so row 0 of the 2D image is North (+Y) for intuitive map viewing.
    const int y = h - 1 - row;
    for (int x = 0; x < w; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * w + x;
      const std::size_t oidx = (static_cast<std::size_t>(row) * w + x) * 3u;
      if (!bev.valid[idx]) {
        out_rgb[oidx + 0u] = 20u;
        out_rgb[oidx + 1u] = 24u;
        out_rgb[oidx + 2u] = 32u;
        continue;
      }

      Eigen::Vector3f c(0.5f, 0.5f, 0.5f);
      switch (channel) {
        case BevChannel::Rgb:
          out_rgb[oidx + 0u] = bev.rgb[idx * 3u + 0u];
          out_rgb[oidx + 1u] = bev.rgb[idx * 3u + 1u];
          out_rgb[oidx + 2u] = bev.rgb[idx * 3u + 2u];
          continue;
        case BevChannel::GroundElevation:
          c = terrainColor((bev.z_ground[idx] - bev.z_min) / z_span);
          break;
        case BevChannel::TopElevation:
          c = terrainColor((bev.z_top[idx] - bev.z_min) / z_span);
          break;
        case BevChannel::OverheadClearance:
          if (bev.solid_vertical_obs[idx]) {
            c = Eigen::Vector3f(0.88f, 0.22f, 0.20f);
          } else if (!std::isfinite(bev.overhead_clearance[idx])) {
            c = Eigen::Vector3f(0.18f, 0.42f, 0.72f);  // Open sky
          } else {
            c = turboColor(std::clamp(bev.overhead_clearance[idx] / 5.0f, 0.0f, 1.0f));
          }
          break;
        case BevChannel::SurfaceNormal:
          c = Eigen::Vector3f(
              0.5f * bev.normal_xyz[idx * 3u + 0u] + 0.5f,
              0.5f * bev.normal_xyz[idx * 3u + 1u] + 0.5f,
              0.5f * bev.normal_xyz[idx * 3u + 2u] + 0.5f);
          break;
        case BevChannel::SlopeDeg:
          c = turboColor(std::clamp(bev.slope_deg[idx] / 35.0f, 0.0f, 1.0f));
          break;
        case BevChannel::Roughness:
          c = turboColor(std::clamp(bev.roughness[idx] / 0.15f, 0.0f, 1.0f));
          break;
        case BevChannel::DepthEdge:
          c = turboColor(std::clamp(bev.depth_edge[idx] / 0.30f, 0.0f, 1.0f));
          break;
        case BevChannel::NormalEdge:
          c = turboColor(std::clamp(bev.normal_edge[idx] / 40.0f, 0.0f, 1.0f));
          break;
        case BevChannel::CombinedEdge:
          if (bev.barrier_mask[idx]) {
            c = Eigen::Vector3f(0.98f, 0.28f, 0.22f);
          } else {
            const float v = std::clamp(bev.combined_edge[idx], 0.0f, 1.0f);
            c = Eigen::Vector3f(0.14f + 0.45f * v, 0.20f + 0.55f * v, 0.28f + 0.20f * v);
          }
          break;
        case BevChannel::EdtClearance:
          c = bev.barrier_mask[idx]
                  ? Eigen::Vector3f(0.12f, 0.14f, 0.18f)
                  : turboColor(std::clamp(
                        bev.edt_clearance[idx] / std::max(1e-3f, std::min(bev.max_edt_m, 12.0f)),
                        0.0f, 1.0f));
          break;
        case BevChannel::DrivableMask:
          if (bev.drivable_mask[idx] == 2u) {
            const float wv = std::isfinite(bev.wave_dist_m[idx])
                                 ? (bev.wave_dist_m[idx] / max_wave)
                                 : 0.2f;
            c = Eigen::Vector3f(0.14f + 0.22f * wv, 0.82f - 0.25f * wv, 0.38f + 0.20f * wv);
          } else if (bev.drivable_mask[idx] == 1u) {
            c = Eigen::Vector3f(0.56f, 0.48f, 0.72f);  // Disconnected flat island / roof
          } else {
            c = Eigen::Vector3f(0.22f, 0.24f, 0.29f);  // Barrier / wall / edge
          }
          break;
        default:
          break;
      }

      out_rgb[oidx + 0u] = static_cast<std::uint8_t>(std::clamp(c.x() * 255.0f, 0.0f, 255.0f));
      out_rgb[oidx + 1u] = static_cast<std::uint8_t>(std::clamp(c.y() * 255.0f, 0.0f, 255.0f));
      out_rgb[oidx + 2u] = static_cast<std::uint8_t>(std::clamp(c.z() * 255.0f, 0.0f, 255.0f));
    }
  }

  if (overlay_markers) {
    auto drawDot = [&](const Eigen::Vector2f& xy, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
      int ix = 0, iy = 0;
      if (!bev.worldToPixel(xy.x(), xy.y(), ix, iy)) return;
      const int row = h - 1 - iy;
      const int rad = std::clamp(std::min(w, h) / 75, 4, 10);
      for (int dy = -rad; dy <= rad; ++dy) {
        for (int dx = -rad; dx <= rad; ++dx) {
          const int d2 = dx * dx + dy * dy;
          if (d2 > rad * rad) continue;
          const int px = ix + dx;
          const int py = row + dy;
          if (px < 0 || px >= w || py < 0 || py >= h) continue;
          const std::size_t oidx = (static_cast<std::size_t>(py) * w + px) * 3u;
          const bool border = (d2 >= (rad - 2) * (rad - 2));
          out_rgb[oidx + 0u] = border ? 255u : r;
          out_rgb[oidx + 1u] = border ? 255u : g;
          out_rgb[oidx + 2u] = border ? 255u : b;
        }
      }
    };
    if (bev.has_start_seed) drawDot(bev.start_xy, 16u, 235u, 195u);
    if (bev.has_goal) drawDot(bev.goal_xy, 255u, 96u, 36u);
  }
}

}  // namespace tkp
