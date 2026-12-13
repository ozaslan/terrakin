#include "tkp/proc/point_cloud_ops.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <random>
#include <unordered_map>

namespace tkp {

namespace {

inline bool floorToIntSafe(double v, int& out) {
  if (!std::isfinite(v)) return false;
  const double f = std::floor(v);
  constexpr double kLim = 2000000000.0;  // Leaves margin for +/- neighborhood offsets without int overflow.
  if (!(f >= -kLim && f <= kLim)) return false;
  out = static_cast<int>(f);
  return true;
}

struct Int3 {
  int x, y, z;
  bool operator==(const Int3& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct Int3Hash {
  std::size_t operator()(const Int3& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(k.x) * 73856093u;
    h ^= static_cast<std::size_t>(k.y) * 19349663u;
    h ^= static_cast<std::size_t>(k.z) * 83492791u;
    return h;
  }
};

// Cube corner offsets: 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
//                      4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
static constexpr int kCornerOffset[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};

// Marching Tetrahedra decomposition of a cube into 6 consistent tetrahedra (exact, manifold,
// zero topological ambiguity, compact lookup without 256x16 table bloat).
static constexpr int kCubeTets[6][4] = {
    {0, 5, 1, 6},
    {0, 1, 2, 6},
    {0, 2, 3, 6},
    {0, 3, 7, 6},
    {0, 7, 4, 6},
    {0, 4, 5, 6}
};

void polygonizeTet(
    const std::array<Eigen::Vector3f, 4>& p,
    const std::array<float, 4>& val,
    float iso,
    TriangleMesh& mesh) {
  int idx = 0;
  for (int i = 0; i < 4; ++i) {
    if (val[static_cast<std::size_t>(i)] > iso) {
      idx |= (1 << i);
    }
  }
  if (idx == 0 || idx == 15) {
    return;
  }

  auto interp = [&](int a, int b) -> Eigen::Vector3f {
    const float va = val[static_cast<std::size_t>(a)];
    const float vb = val[static_cast<std::size_t>(b)];
    const float denom = vb - va;
    const float t = (std::abs(denom) > 1e-8f) ? std::clamp((iso - va) / denom, 0.0f, 1.0f) : 0.5f;
    return p[static_cast<std::size_t>(a)] +
           t * (p[static_cast<std::size_t>(b)] - p[static_cast<std::size_t>(a)]);
  };

  auto emitTri = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c) {
    Eigen::Vector3f n = (b - a).cross(c - a);
    const float nl = n.norm();
    if (nl < 1e-10f) {
      return;
    }
    n /= nl;
    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(a);
    mesh.vertices.push_back(b);
    mesh.vertices.push_back(c);
    mesh.normals.push_back(n);
    mesh.normals.push_back(n);
    mesh.normals.push_back(n);
    const Eigen::Vector3f col(0.68f, 0.76f, 0.84f);
    mesh.colors.push_back(col);
    mesh.colors.push_back(col);
    mesh.colors.push_back(col);
    mesh.indices.push_back(base);
    mesh.indices.push_back(base + 1);
    mesh.indices.push_back(base + 2);
  };

  // Collect inside (> iso) and outside (<= iso) vertices.
  int in_v[4], out_v[4];
  int nin = 0, nout = 0;
  for (int i = 0; i < 4; ++i) {
    if (idx & (1 << i)) {
      in_v[nin++] = i;
    } else {
      out_v[nout++] = i;
    }
  }

  // Orient triangles so normal points from inside (> iso) toward outside (<= iso).
  auto emitOriented = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b,
                          const Eigen::Vector3f& c, const Eigen::Vector3f& out_ref) {
    const Eigen::Vector3f n = (b - a).cross(c - a);
    if (n.dot(out_ref - a) >= 0.0f) {
      emitTri(a, b, c);
    } else {
      emitTri(a, c, b);
    }
  };

  if (nin == 1) {
    const int i0 = in_v[0];
    const Eigen::Vector3f a = interp(i0, out_v[0]);
    const Eigen::Vector3f b = interp(i0, out_v[1]);
    const Eigen::Vector3f c = interp(i0, out_v[2]);
    emitOriented(a, b, c, p[static_cast<std::size_t>(out_v[0])]);
  } else if (nin == 3) {
    const int o0 = out_v[0];
    const Eigen::Vector3f a = interp(o0, in_v[0]);
    const Eigen::Vector3f b = interp(o0, in_v[1]);
    const Eigen::Vector3f c = interp(o0, in_v[2]);
    emitOriented(a, b, c, p[static_cast<std::size_t>(o0)]);
  } else if (nin == 2) {
    const Eigen::Vector3f p00 = interp(in_v[0], out_v[0]);
    const Eigen::Vector3f p01 = interp(in_v[0], out_v[1]);
    const Eigen::Vector3f p10 = interp(in_v[1], out_v[0]);
    const Eigen::Vector3f p11 = interp(in_v[1], out_v[1]);
    const Eigen::Vector3f out_mid =
        0.5f * (p[static_cast<std::size_t>(out_v[0])] + p[static_cast<std::size_t>(out_v[1])]);
    emitOriented(p00, p01, p11, out_mid);
    emitOriented(p00, p11, p10, out_mid);
  }
}

Eigen::Vector3f elevationColor(float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  // Smooth terrain colormap (deep blue -> teal -> green -> yellow -> brown -> white).
  if (t < 0.25f) {
    const float u = t / 0.25f;
    return Eigen::Vector3f(0.15f * (1.0f - u) + 0.15f * u,
                           0.32f * (1.0f - u) + 0.65f * u,
                           0.70f * (1.0f - u) + 0.55f * u);
  }
  if (t < 0.55f) {
    const float u = (t - 0.25f) / 0.30f;
    return Eigen::Vector3f(0.15f * (1.0f - u) + 0.72f * u,
                           0.65f * (1.0f - u) + 0.78f * u,
                           0.55f * (1.0f - u) + 0.30f * u);
  }
  if (t < 0.85f) {
    const float u = (t - 0.55f) / 0.30f;
    return Eigen::Vector3f(0.72f * (1.0f - u) + 0.58f * u,
                           0.78f * (1.0f - u) + 0.42f * u,
                           0.30f * (1.0f - u) + 0.28f * u);
  }
  const float u = (t - 0.85f) / 0.15f;
  return Eigen::Vector3f(0.58f * (1.0f - u) + 0.92f * u,
                         0.42f * (1.0f - u) + 0.92f * u,
                         0.28f * (1.0f - u) + 0.94f * u);
}

}  // namespace

std::vector<OctreeVertex> voxelDownsample(
    const std::vector<OctreeVertex>& input,
    float voxel_size_m,
    VoxelMode mode) {
  if (input.empty() || !std::isfinite(voxel_size_m) || voxel_size_m <= 1e-6f) {
    return input;
  }

  const float inv_v = 1.0f / voxel_size_m;
  struct Accum {
    double x = 0, y = 0, z = 0;
    double r = 0, g = 0, b = 0, intensity = 0, scalar = 0;
    double nx = 0, ny = 0, nz = 0;
    std::uint32_t count = 0;
    std::uint8_t cls = 0;
    OctreeVertex lowest{};
    float min_z = std::numeric_limits<float>::infinity();
  };

  std::unordered_map<Int3, Accum, Int3Hash> map;
  map.reserve(input.size() / 2 + 16);

  for (const auto& v : input) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
      continue;
    }
    int kx = 0, ky = 0, kz = 0;
    if (!floorToIntSafe(static_cast<double>(v.x) * static_cast<double>(inv_v), kx) ||
        !floorToIntSafe(static_cast<double>(v.y) * static_cast<double>(inv_v), ky) ||
        !floorToIntSafe(static_cast<double>(v.z) * static_cast<double>(inv_v), kz)) {
      continue;
    }
    const Int3 key{kx, ky, kz};
    auto& acc = map[key];
    if (mode == VoxelMode::LowestZ) {
      if (v.z < acc.min_z) {
        acc.min_z = v.z;
        acc.lowest = v;
      }
      ++acc.count;
    } else {
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.r += v.r;
      acc.g += v.g;
      acc.b += v.b;
      acc.intensity += v.intensity;
      acc.scalar += v.scalar;
      acc.nx += static_cast<double>(v.nx);
      acc.ny += static_cast<double>(v.ny);
      acc.nz += static_cast<double>(v.nz);
      if (acc.count == 0u) {
        acc.cls = v.cls;
      }
      ++acc.count;
    }
  }

  std::vector<OctreeVertex> out;
  out.reserve(map.size());
  for (const auto& kv : map) {
    const auto& acc = kv.second;
    if (mode == VoxelMode::LowestZ) {
      out.push_back(acc.lowest);
    } else {
      const double inv_c = 1.0 / static_cast<double>(acc.count);
      OctreeVertex v;
      v.x = static_cast<float>(acc.x * inv_c);
      v.y = static_cast<float>(acc.y * inv_c);
      v.z = static_cast<float>(acc.z * inv_c);
      v.r = static_cast<std::uint8_t>(std::clamp(std::round(acc.r * inv_c), 0.0, 255.0));
      v.g = static_cast<std::uint8_t>(std::clamp(std::round(acc.g * inv_c), 0.0, 255.0));
      v.b = static_cast<std::uint8_t>(std::clamp(std::round(acc.b * inv_c), 0.0, 255.0));
      v.cls = acc.cls;
      v.intensity =
          static_cast<std::uint8_t>(std::clamp(std::round(acc.intensity * inv_c), 0.0, 255.0));
      v.scalar = static_cast<float>(acc.scalar * inv_c);
      packNormal(
          v,
          Eigen::Vector3f(
              static_cast<float>(acc.nx),
              static_cast<float>(acc.ny),
              static_cast<float>(acc.nz)));
      out.push_back(v);
    }
  }
  return out;
}

void estimateNormals3D(
    std::vector<OctreeVertex>& vertices,
    float search_radius_m,
    bool robust_lmeds,
    const std::function<void(float)>& progress_cb) {
  if (vertices.size() < 3 || !std::isfinite(search_radius_m) || search_radius_m <= 1e-5f) {
    return;
  }

  const float cell_sz = search_radius_m;
  const float inv_c = 1.0f / cell_sz;
  const float r_sq = search_radius_m * search_radius_m;

  std::unordered_map<Int3, std::vector<std::uint32_t>, Int3Hash> grid;
  grid.reserve(vertices.size() / 4 + 64);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    int kx = 0, ky = 0, kz = 0;
    if (!floorToIntSafe(static_cast<double>(v.x) * static_cast<double>(inv_c), kx) ||
        !floorToIntSafe(static_cast<double>(v.y) * static_cast<double>(inv_c), ky) ||
        !floorToIntSafe(static_cast<double>(v.z) * static_cast<double>(inv_c), kz)) {
      continue;
    }
    grid[Int3{kx, ky, kz}].push_back(static_cast<std::uint32_t>(i));
  }

  // Symmetric center-first 27-voxel offset order (center -> 6 faces -> 12 edges -> 8 corners).
  static constexpr int kNbOff27[27][3] = {
      {0, 0, 0},
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
      {1, 1, 0}, {1, -1, 0}, {-1, 1, 0}, {-1, -1, 0},
      {1, 0, 1}, {1, 0, -1}, {-1, 0, 1}, {-1, 0, -1},
      {0, 1, 1}, {0, 1, -1}, {0, -1, 1}, {0, -1, -1},
      {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1},
      {-1, 1, 1}, {-1, 1, -1}, {-1, -1, 1}, {-1, -1, -1}
  };

  auto fitPca = [](const std::vector<Eigen::Vector3d>& pts,
                   const std::vector<std::uint8_t>& mask,
                   Eigen::Vector3d& out_n,
                   double& out_rms) -> bool {
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    int cnt = 0;
    for (std::size_t k = 0; k < pts.size(); ++k) {
      if (mask[k]) {
        c += pts[k];
        ++cnt;
      }
    }
    if (cnt < 3) return false;
    c /= static_cast<double>(cnt);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t k = 0; k < pts.size(); ++k) {
      if (mask[k]) {
        const Eigen::Vector3d d = pts[k] - c;
        cov += d * d.transpose();
      }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.info() != Eigen::Success) return false;
    out_n = eig.eigenvectors().col(0);
    if (out_n.z() < 0.0) out_n = -out_n;
    double sq = 0.0;
    for (std::size_t k = 0; k < pts.size(); ++k) {
      if (mask[k]) {
        const double r = out_n.dot(pts[k] - c);
        sq += r * r;
      }
    }
    out_rms = std::sqrt(sq / static_cast<double>(cnt));
    return true;
  };

  const std::size_t n = vertices.size();
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<Eigen::Vector3d> nb;
    std::vector<std::uint8_t> mask;
    std::vector<double> res;
    std::vector<double> sorted;
    nb.reserve(64);
    mask.reserve(64);
    res.reserve(64);
    sorted.reserve(64);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 512)
#endif
    for (std::size_t i = 0; i < n; ++i) {
      const auto& vp = vertices[i];
      if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) {
        packNormal(vertices[i], Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        vertices[i].scalar = 0.0f;
        continue;
      }
      const Eigen::Vector3d p0(vp.x, vp.y, vp.z);
      int gx = 0, gy = 0, gz = 0;
      if (!floorToIntSafe(static_cast<double>(vp.x) * static_cast<double>(inv_c), gx) ||
          !floorToIntSafe(static_cast<double>(vp.y) * static_cast<double>(inv_c), gy) ||
          !floorToIntSafe(static_cast<double>(vp.z) * static_cast<double>(inv_c), gz)) {
        packNormal(vertices[i], Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        vertices[i].scalar = 0.0f;
        continue;
      }

      nb.clear();
      for (int oi = 0; oi < 27 && nb.size() < 64; ++oi) {
        const auto it = grid.find(Int3{gx + kNbOff27[oi][0], gy + kNbOff27[oi][1], gz + kNbOff27[oi][2]});
        if (it == grid.end()) {
          continue;
        }
        const auto& bin = it->second;
        const std::size_t stride = (bin.size() > 16) ? (bin.size() / 8) : 1;
        for (std::size_t k = 0; k < bin.size(); k += stride) {
          const auto& q = vertices[bin[k]];
          const float ddx = q.x - vp.x;
          const float ddy = q.y - vp.y;
          const float ddz = q.z - vp.z;
          if (ddx * ddx + ddy * ddy + ddz * ddz <= r_sq) {
            nb.emplace_back(q.x, q.y, q.z);
            if (nb.size() >= 64) {
              break;
            }
          }
        }
      }

      if (nb.size() < 3) {
        packNormal(vertices[i], Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        vertices[i].scalar = 0.0f;
        continue;
      }

      mask.assign(nb.size(), 1u);
      Eigen::Vector3d normal(0.0, 0.0, 1.0);
      double rms = 0.0;
      if (!fitPca(nb, mask, normal, rms)) {
        packNormal(vertices[i], Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        vertices[i].scalar = 0.0f;
        continue;
      }

      if (robust_lmeds && rms > 1e-5 && nb.size() >= 6) {
        res.resize(nb.size());
        for (std::size_t k = 0; k < nb.size(); ++k) {
          res[k] = std::abs(normal.dot(nb[k] - p0));
        }
        sorted.assign(res.begin(), res.end());
        const std::size_t mid = sorted.size() / 2;
        std::nth_element(
            sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
        const double med = sorted[mid];
        const double thresh = std::max(2.5 * med, 0.02);
        int kept = 0;
        for (std::size_t k = 0; k < nb.size(); ++k) {
          mask[k] = (res[k] <= thresh) ? 1u : 0u;
          kept += mask[k];
        }
        if (kept >= 3) {
          Eigen::Vector3d rn;
          double rrms = 0.0;
          if (fitPca(nb, mask, rn, rrms)) {
            normal = rn;
            rms = rrms;
          }
        }
      }

      packNormal(vertices[i], normal.cast<float>());
      const double slope_deg = std::acos(std::clamp(normal.z(), 0.0, 1.0)) * kRadToDeg;
      vertices[i].scalar = static_cast<float>(slope_deg);
    }
  }

  if (progress_cb) {
    progress_cb(1.0f);
  }
}

void segmentGroundAndObstacles(
    std::vector<OctreeVertex>& vertices,
    double grid_resolution_m,
    bool filter_disconnected_roofs,
    const std::function<void(float)>& progress_cb) {
  if (vertices.empty()) {
    return;
  }

  std::vector<TerrainPoint> tpts;
  tpts.reserve(vertices.size());
  for (const auto& v : vertices) {
    TerrainPoint p;
    p.x = static_cast<double>(v.x);
    p.y = static_cast<double>(v.y);
    p.z = static_cast<double>(v.z);
    p.surface = SurfaceClass::Unknown;
    p.is_last_return = (v.intensity >= 160);
    tpts.push_back(p);
  }

  TerrainBuildOptions opts;
  opts.resolution = grid_resolution_m;
  opts.patch_radius = std::max(0.75, 2.0 * grid_resolution_m);
  opts.filter_canopy_and_obstacles = true;
  opts.filter_disconnected_roofs = filter_disconnected_roofs;
  const TerrainMap map = TerrainMap::buildFromPointCloud(tpts, opts);

  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    auto& v = vertices[i];
    int ix = 0, iy = 0;
    if (!std::isfinite(v.z) || !map.worldToGrid(v.x, v.y, ix, iy)) {
      v.cls = 0;
      continue;
    }
    const auto& cell = map.at(ix, iy);
    if (!cell.valid) {
      v.cls = 0;
      continue;
    }
    const double dz = static_cast<double>(v.z) - cell.elevation;
    if (cell.has_vertical_obstacle || cell.surface == SurfaceClass::Obstacle) {
      v.cls = 6;  // Vertical obstacle / building / roof
    } else if (dz > 1.8) {
      v.cls = 4;  // Overhead tree canopy / overhang
    } else if (dz > 0.35) {
      v.cls = 6;  // Low obstacle / shrub / curb wall
    } else {
      v.cls = 1;  // Ground surface
      packNormal(v, cell.normal.cast<float>());
    }
    v.scalar = static_cast<float>(cell.slope_rad * kRadToDeg);
  }

  if (progress_cb) {
    progress_cb(1.0f);
  }
}

int segmentRansacPlanes(
    std::vector<OctreeVertex>& vertices,
    float distance_threshold_m,
    int max_planes,
    int iterations_per_plane,
    std::size_t min_inliers) {
  const std::size_t eff_min_inliers = std::max<std::size_t>(3, min_inliers);
  const std::size_t n = vertices.size();
  if (n < eff_min_inliers || max_planes <= 0 || iterations_per_plane <= 0 ||
      !std::isfinite(distance_threshold_m) || distance_threshold_m < 0.0f) {
    return 0;
  }

  std::vector<std::uint32_t> remaining;
  remaining.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    vertices[i].cls = 0;
    vertices[i].scalar = 0.0f;
    if (std::isfinite(vertices[i].x) && std::isfinite(vertices[i].y) && std::isfinite(vertices[i].z)) {
      remaining.push_back(static_cast<std::uint32_t>(i));
    }
  }

  std::mt19937 rng(42);
  int found_planes = 0;
  std::vector<Eigen::Vector3f> eval_pts;
  std::vector<std::array<std::size_t, 3>> triples(static_cast<std::size_t>(iterations_per_plane));
  std::vector<std::uint32_t> inliers;
  std::vector<std::uint32_t> next_remaining;

  for (int plane_id = 1; plane_id <= max_planes && remaining.size() >= eff_min_inliers; ++plane_id) {
    const std::size_t m = remaining.size();
    // Subsample evaluation pool into contiguous XYZ array for cache-local parallel scoring.
    const std::size_t eval_stride = std::max<std::size_t>(1, m / 25000);
    eval_pts.clear();
    eval_pts.reserve((m + eval_stride - 1u) / eval_stride);
    for (std::size_t k = 0; k < m; k += eval_stride) {
      const auto& v = vertices[remaining[k]];
      eval_pts.emplace_back(v.x, v.y, v.z);
    }

    std::uniform_int_distribution<std::size_t> dist(0, m - 1);
    for (int iter = 0; iter < iterations_per_plane; ++iter) {
      triples[static_cast<std::size_t>(iter)] = {dist(rng), dist(rng), dist(rng)};
    }

    Eigen::Vector3f best_n(0, 0, 1);
    float best_d = 0.0f;
    std::size_t best_score = 0;
    int best_iter = iterations_per_plane;

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      Eigen::Vector3f loc_n(0, 0, 1);
      float loc_d = 0.0f;
      std::size_t loc_score = 0;
      int loc_iter = iterations_per_plane;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int iter = 0; iter < iterations_per_plane; ++iter) {
        const auto& tr = triples[static_cast<std::size_t>(iter)];
        const std::size_t a = tr[0];
        const std::size_t b = tr[1];
        const std::size_t c = tr[2];
        if (a == b || b == c || a == c) continue;

        const auto& va = vertices[remaining[a]];
        const auto& vb = vertices[remaining[b]];
        const auto& vc = vertices[remaining[c]];
        const Eigen::Vector3f p0(va.x, va.y, va.z);
        const Eigen::Vector3f e1(vb.x - va.x, vb.y - va.y, vb.z - va.z);
        const Eigen::Vector3f e2(vc.x - va.x, vc.y - va.y, vc.z - va.z);
        Eigen::Vector3f norm = e1.cross(e2);
        const float nl = norm.norm();
        if (nl < 1e-6f) continue;
        norm /= nl;
        if (norm.z() < 0.0f) norm = -norm;
        const float d = -norm.dot(p0);
        const float nx = norm.x(), ny = norm.y(), nz = norm.z();

        std::size_t score = 0;
        for (const auto& ep : eval_pts) {
          const float err = std::abs(nx * ep.x() + ny * ep.y() + nz * ep.z() + d);
          if (err <= distance_threshold_m) {
            ++score;
          }
        }
        if (score > loc_score || (score == loc_score && score > 0 && iter < loc_iter)) {
          loc_score = score;
          loc_n = norm;
          loc_d = d;
          loc_iter = iter;
        }
      }

#ifdef _OPENMP
#pragma omp critical
#endif
      {
        if (loc_score > best_score || (loc_score == best_score && loc_score > 0 && loc_iter < best_iter)) {
          best_score = loc_score;
          best_n = loc_n;
          best_d = loc_d;
          best_iter = loc_iter;
        }
      }
    }

    if (best_score * eval_stride < eff_min_inliers) {
      break;
    }

    // Collect inliers before mutating vertices so rejected planes never leave phantom labels.
    inliers.clear();
    next_remaining.clear();
    inliers.reserve(m / 4u + 16u);
    next_remaining.reserve(m);
    for (const std::uint32_t idx : remaining) {
      const auto& v = vertices[idx];
      const float err = std::abs(best_n.x() * v.x + best_n.y() * v.y + best_n.z() * v.z + best_d);
      if (err <= distance_threshold_m) {
        inliers.push_back(idx);
      } else {
        next_remaining.push_back(idx);
      }
    }

    if (inliers.size() < eff_min_inliers) {
      break;
    }
    const std::uint8_t cls_u8 = static_cast<std::uint8_t>(std::min(plane_id, 255));
    const float plane_scalar = static_cast<float>(plane_id);
    for (const std::uint32_t idx : inliers) {
      vertices[idx].cls = cls_u8;
      vertices[idx].scalar = plane_scalar;
      packNormal(vertices[idx], best_n);
    }
    ++found_planes;
    remaining.swap(next_remaining);
  }
  return found_planes;
}

int segmentEuclideanClusters(
    std::vector<OctreeVertex>& vertices,
    float cluster_tolerance_m,
    std::size_t min_cluster_size,
    bool only_obstacles) {
  if (vertices.empty() || !std::isfinite(cluster_tolerance_m) || cluster_tolerance_m <= 1e-5f) {
    return 0;
  }

  const float inv_c = 1.0f / cluster_tolerance_m;
  const float r_sq = cluster_tolerance_m * cluster_tolerance_m;
  std::unordered_map<Int3, std::vector<std::uint32_t>, Int3Hash> grid;
  grid.reserve(vertices.size() / 4 + 64);

  std::vector<std::uint8_t> eligible(vertices.size(), 0u);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    if (only_obstacles && vertices[i].cls == 1) {
      continue;  // Keep ground untouched when clustering obstacles.
    }
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
      continue;
    }
    int kx = 0, ky = 0, kz = 0;
    if (!floorToIntSafe(static_cast<double>(v.x) * static_cast<double>(inv_c), kx) ||
        !floorToIntSafe(static_cast<double>(v.y) * static_cast<double>(inv_c), ky) ||
        !floorToIntSafe(static_cast<double>(v.z) * static_cast<double>(inv_c), kz)) {
      continue;
    }
    eligible[i] = 1u;
    grid[Int3{kx, ky, kz}].push_back(static_cast<std::uint32_t>(i));
  }

  std::vector<std::uint8_t> visited(vertices.size(), 0u);
  int cluster_id = 0;
  std::vector<std::uint32_t> comp;
  comp.reserve(256);

  for (std::size_t i = 0; i < vertices.size(); ++i) {
    if (!eligible[i] || visited[i]) {
      continue;
    }
    comp.clear();
    visited[i] = 1u;
    comp.push_back(static_cast<std::uint32_t>(i));

    for (std::size_t head = 0; head < comp.size(); ++head) {
      const std::uint32_t cur = comp[head];
      const auto& vp = vertices[cur];
      int gx = 0, gy = 0, gz = 0;
      if (!floorToIntSafe(static_cast<double>(vp.x) * static_cast<double>(inv_c), gx) ||
          !floorToIntSafe(static_cast<double>(vp.y) * static_cast<double>(inv_c), gy) ||
          !floorToIntSafe(static_cast<double>(vp.z) * static_cast<double>(inv_c), gz)) {
        continue;
      }

      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const auto it = grid.find(Int3{gx + dx, gy + dy, gz + dz});
            if (it == grid.end()) continue;
            for (const std::uint32_t nb : it->second) {
              if (visited[nb]) continue;
              const auto& vq = vertices[nb];
              const float ddx = vq.x - vp.x;
              const float ddy = vq.y - vp.y;
              const float ddz = vq.z - vp.z;
              if (ddx * ddx + ddy * ddy + ddz * ddz <= r_sq) {
                visited[nb] = 1u;
                comp.push_back(nb);
              }
            }
          }
        }
      }
    }

    if (comp.size() >= min_cluster_size) {
      ++cluster_id;
      // Avoid wrapping onto cls == 1 (ground) when clustering obstacles only.
      const std::uint8_t cid_u8 = only_obstacles
                                      ? static_cast<std::uint8_t>(((cluster_id - 1) % 250) + 2)
                                      : static_cast<std::uint8_t>(((cluster_id - 1) % 250) + 1);
      for (const std::uint32_t idx : comp) {
        vertices[idx].cls = cid_u8;
        vertices[idx].scalar = static_cast<float>(cluster_id);
      }
    } else if (!only_obstacles) {
      for (const std::uint32_t idx : comp) {
        vertices[idx].cls = 0;
        vertices[idx].scalar = 0.0f;
      }
    }
  }
  return cluster_id;
}

TriangleMesh reconstructTerrainMesh25D(
    const TerrainMap& terrain, double max_edge_jump_m) {
  TriangleMesh mesh;
  const int w = terrain.width();
  const int h = terrain.height();
  if (w < 2 || h < 2) {
    return mesh;
  }

  double zmin = std::numeric_limits<double>::infinity();
  double zmax = -std::numeric_limits<double>::infinity();
  std::vector<int> vid(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), -1);

  for (int iy = 0; iy < h; ++iy) {
    for (int ix = 0; ix < w; ++ix) {
      const auto& c = terrain.at(ix, iy);
      if (c.valid && !c.has_vertical_obstacle && c.surface != SurfaceClass::Obstacle) {
        zmin = std::min(zmin, c.elevation);
        zmax = std::max(zmax, c.elevation);
      }
    }
  }
  if (!(zmax > zmin)) {
    zmax = zmin + 1.0;
  }

  for (int iy = 0; iy < h; ++iy) {
    for (int ix = 0; ix < w; ++ix) {
      const auto& c = terrain.at(ix, iy);
      if (!c.valid || c.has_vertical_obstacle || c.surface == SurfaceClass::Obstacle) {
        continue;
      }
      const auto xy = terrain.gridToWorld(ix, iy);
      vid[static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
          static_cast<std::size_t>(ix)] = static_cast<int>(mesh.vertices.size());
      mesh.vertices.emplace_back(
          static_cast<float>(xy.x()),
          static_cast<float>(xy.y()),
          static_cast<float>(c.elevation));
      mesh.normals.push_back(c.normal.cast<float>().normalized());
      const float t = static_cast<float>((c.elevation - zmin) / (zmax - zmin));
      mesh.colors.push_back(elevationColor(t));
    }
  }

  auto jumpOk = [&](int a, int b) {
    return std::abs(mesh.vertices[static_cast<std::size_t>(a)].z() -
                    mesh.vertices[static_cast<std::size_t>(b)].z()) <=
           static_cast<float>(max_edge_jump_m);
  };

  for (int iy = 0; iy < h - 1; ++iy) {
    for (int ix = 0; ix < w - 1; ++ix) {
      const int v00 = vid[static_cast<std::size_t>(iy) * w + ix];
      const int v10 = vid[static_cast<std::size_t>(iy) * w + (ix + 1)];
      const int v01 = vid[static_cast<std::size_t>(iy + 1) * w + ix];
      const int v11 = vid[static_cast<std::size_t>(iy + 1) * w + (ix + 1)];
      if (v00 >= 0 && v10 >= 0 && v11 >= 0 && jumpOk(v00, v10) && jumpOk(v10, v11) && jumpOk(v00, v11)) {
        mesh.indices.push_back(static_cast<std::uint32_t>(v00));
        mesh.indices.push_back(static_cast<std::uint32_t>(v10));
        mesh.indices.push_back(static_cast<std::uint32_t>(v11));
      }
      if (v00 >= 0 && v11 >= 0 && v01 >= 0 && jumpOk(v00, v11) && jumpOk(v11, v01) && jumpOk(v00, v01)) {
        mesh.indices.push_back(static_cast<std::uint32_t>(v00));
        mesh.indices.push_back(static_cast<std::uint32_t>(v11));
        mesh.indices.push_back(static_cast<std::uint32_t>(v01));
      }
    }
  }
  return mesh;
}

TriangleMesh reconstructPoissonMesh3D(
    const std::vector<OctreeVertex>& oriented_vertices,
    int max_grid_dim,
    float screening_alpha,
    int band_voxels,
    const std::function<void(float)>& progress_cb) {
  TriangleMesh mesh;
  if (oriented_vertices.size() < 16 || max_grid_dim < 8) {
    return mesh;
  }

  // Ensure normals exist; filter points with valid unit normals.
  std::vector<Eigen::Vector3f> pts;
  std::vector<Eigen::Vector3f> norms;
  pts.reserve(oriented_vertices.size());
  norms.reserve(oriented_vertices.size());

  Eigen::Vector3f bmin(
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity());
  Eigen::Vector3f bmax(
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity());

  for (const auto& v : oriented_vertices) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    const Eigen::Vector3f n = unpackNormal(v);
    const float nl = n.norm();
    if (nl < 0.2f) continue;
    pts.emplace_back(v.x, v.y, v.z);
    norms.push_back(n / nl);
    bmin.x() = std::min(bmin.x(), v.x);
    bmin.y() = std::min(bmin.y(), v.y);
    bmin.z() = std::min(bmin.z(), v.z);
    bmax.x() = std::max(bmax.x(), v.x);
    bmax.y() = std::max(bmax.y(), v.y);
    bmax.z() = std::max(bmax.z(), v.z);
  }
  if (pts.size() < 16) {
    return mesh;
  }

  const Eigen::Vector3f span = bmax - bmin;
  const float max_span = std::max({span.x(), span.y(), span.z(), 1e-3f});
  const float pad = 0.12f * max_span;
  const Eigen::Vector3f gmin = bmin - Eigen::Vector3f::Constant(pad);
  const Eigen::Vector3f gmax = bmax + Eigen::Vector3f::Constant(pad);
  const Eigen::Vector3f gspan = gmax - gmin;

  const float h = std::max({gspan.x(), gspan.y(), gspan.z()}) / static_cast<float>(max_grid_dim - 1);
  const int nx = std::max(6, static_cast<int>(std::ceil(gspan.x() / h)) + 1);
  const int ny = std::max(6, static_cast<int>(std::ceil(gspan.y() / h)) + 1);
  const int nz = std::max(6, static_cast<int>(std::ceil(gspan.z() / h)) + 1);
  const std::size_t ntot =
      static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);

  auto gidx = [&](int ix, int iy, int iz) -> std::size_t {
    return (static_cast<std::size_t>(iz) * static_cast<std::size_t>(ny) +
            static_cast<std::size_t>(iy)) *
               static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(ix);
  };

  // Trilinear splatting of oriented normal vector field V and sample density weight W.
  std::vector<Eigen::Vector3d> V(ntot, Eigen::Vector3d::Zero());
  std::vector<double> W(ntot, 0.0);
  std::vector<std::uint8_t> seed_occ(ntot, 0u);

  const int band = std::max(2, band_voxels);
  for (std::size_t p = 0; p < pts.size(); ++p) {
    const float fx = (pts[p].x() - gmin.x()) / h;
    const float fy = (pts[p].y() - gmin.y()) / h;
    const float fz = (pts[p].z() - gmin.z()) / h;
    const int ix = std::clamp(static_cast<int>(std::floor(fx)), 1, nx - 3);
    const int iy = std::clamp(static_cast<int>(std::floor(fy)), 1, ny - 3);
    const int iz = std::clamp(static_cast<int>(std::floor(fz)), 1, nz - 3);
    const double tx = std::clamp(static_cast<double>(fx - ix), 0.0, 1.0);
    const double ty = std::clamp(static_cast<double>(fy - iy), 0.0, 1.0);
    const double tz = std::clamp(static_cast<double>(fz - iz), 0.0, 1.0);

    const Eigen::Vector3d nd = norms[p].cast<double>();
    for (int dz = 0; dz <= 1; ++dz) {
      const double wz = dz ? tz : (1.0 - tz);
      for (int dy = 0; dy <= 1; ++dy) {
        const double wy = dy ? ty : (1.0 - ty);
        for (int dx = 0; dx <= 1; ++dx) {
          const double wx = dx ? tx : (1.0 - tx);
          const double w = wx * wy * wz;
          const std::size_t id = gidx(ix + dx, iy + dy, iz + dz);
          V[id] += w * nd;
          W[id] += w;
        }
      }
    }
    seed_occ[gidx(ix, iy, iz)] = 1u;
  }

  // Exact separable 3D box dilation in O(nx*ny*nz) instead of O(N_pts * band^3):
  // dilates each seed voxel (ix,iy,iz) to [ix - r_neg, ix + r_pos] clamped to [1, n-2].
  auto dilate3DBox = [&](const std::vector<std::uint8_t>& src, int r_neg, int r_pos) {
    std::vector<std::uint8_t> tmp1(ntot, 0u);
    std::vector<std::uint8_t> tmp2(ntot, 0u);
    std::vector<std::uint8_t> dst(ntot, 0u);
    // Note: if output x receives from seed sx in [x - r_pos, x + r_neg], then sx <= x + r_neg and sx >= x - r_pos.
    for (int iz = 1; iz < nz - 1; ++iz) {
      for (int iy = 1; iy < ny - 1; ++iy) {
        int hits = 0;
        const int x_end0 = std::min(nx - 2, 1 + r_neg);
        for (int sx = 1; sx <= x_end0; ++sx) hits += src[gidx(sx, iy, iz)];
        for (int ix = 1; ix < nx - 1; ++ix) {
          if (hits > 0) tmp1[gidx(ix, iy, iz)] = 1u;
          const int rem = ix - r_pos;
          if (rem >= 1) hits -= src[gidx(rem, iy, iz)];
          const int add = ix + r_neg + 1;
          if (add <= nx - 2) hits += src[gidx(add, iy, iz)];
        }
      }
    }
    for (int iz = 1; iz < nz - 1; ++iz) {
      for (int ix = 1; ix < nx - 1; ++ix) {
        int hits = 0;
        const int y_end0 = std::min(ny - 2, 1 + r_neg);
        for (int sy = 1; sy <= y_end0; ++sy) hits += tmp1[gidx(ix, sy, iz)];
        for (int iy = 1; iy < ny - 1; ++iy) {
          if (hits > 0) tmp2[gidx(ix, iy, iz)] = 1u;
          const int rem = iy - r_pos;
          if (rem >= 1) hits -= tmp1[gidx(ix, rem, iz)];
          const int add = iy + r_neg + 1;
          if (add <= ny - 2) hits += tmp1[gidx(ix, add, iz)];
        }
      }
    }
    for (int iy = 1; iy < ny - 1; ++iy) {
      for (int ix = 1; ix < nx - 1; ++ix) {
        int hits = 0;
        const int z_end0 = std::min(nz - 2, 1 + r_neg);
        for (int sz = 1; sz <= z_end0; ++sz) hits += tmp2[gidx(ix, iy, sz)];
        for (int iz = 1; iz < nz - 1; ++iz) {
          if (hits > 0) dst[gidx(ix, iy, iz)] = 1u;
          const int rem = iz - r_pos;
          if (rem >= 1) hits -= tmp2[gidx(ix, iy, rem)];
          const int add = iz + r_neg + 1;
          if (add <= nz - 2) hits += tmp2[gidx(ix, iy, add)];
        }
      }
    }
    return dst;
  };
  const std::vector<std::uint8_t> active = dilate3DBox(seed_occ, band, band + 1);

  // Normalize V by local sample weight where dense so irregular sampling density does not distort div(V).
  for (std::size_t id = 0; id < ntot; ++id) {
    if (W[id] > 1e-6) {
      V[id] /= W[id];
    }
  }

  // Index active unknowns for sparse SPD Screened Poisson system: (-Delta + alpha*M) chi = +div(V).
  std::vector<int> var_id(ntot, -1);
  std::vector<Int3> var_coords;
  var_coords.reserve(ntot / 4);
  for (int iz = 1; iz < nz - 1; ++iz) {
    for (int iy = 1; iy < ny - 1; ++iy) {
      for (int ix = 1; ix < nx - 1; ++ix) {
        const std::size_t id = gidx(ix, iy, iz);
        if (active[id]) {
          var_id[id] = static_cast<int>(var_coords.size());
          var_coords.push_back(Int3{ix, iy, iz});
        }
      }
    }
  }

  const int nvars = static_cast<int>(var_coords.size());
  if (nvars < 8) {
    return mesh;
  }
  if (progress_cb) {
    progress_cb(0.25f);
  }

  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(static_cast<std::size_t>(nvars) * 7u);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nvars);
  const double alpha = static_cast<double>(std::max(0.0f, screening_alpha)) * 0.05;
  const double inv_2h = 0.5 / static_cast<double>(h);
  const double inv_h2 = 1.0 / (static_cast<double>(h) * static_cast<double>(h));

  static constexpr int kD6[6][3] = {
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

  for (int row = 0; row < nvars; ++row) {
    const int ix = var_coords[static_cast<std::size_t>(row)].x;
    const int iy = var_coords[static_cast<std::size_t>(row)].y;
    const int iz = var_coords[static_cast<std::size_t>(row)].z;
    const std::size_t id = gidx(ix, iy, iz);

    // Discrete divergence: div(V) = dVx/dx + dVy/dy + dVz/dz.
    const double div_v =
        (V[gidx(ix + 1, iy, iz)].x() - V[gidx(ix - 1, iy, iz)].x() +
         V[gidx(ix, iy + 1, iz)].y() - V[gidx(ix, iy - 1, iz)].y() +
         V[gidx(ix, iy, iz + 1)].z() - V[gidx(ix, iy, iz - 1)].z()) *
        inv_2h;
    rhs[row] = div_v;

    // 7-point SPD negative Laplacian + screening diagonal weight at sample locations.
    const double screen_diag = (W[id] > 1e-6) ? (alpha * inv_h2) : 0.0;
    triplets.emplace_back(row, row, 6.0 * inv_h2 + screen_diag);
    for (int d = 0; d < 6; ++d) {
      const int col = var_id[gidx(ix + kD6[d][0], iy + kD6[d][1], iz + kD6[d][2])];
      if (col >= 0) {
        triplets.emplace_back(row, col, -inv_h2);
      }
    }
  }

  Eigen::SparseMatrix<double> A(nvars, nvars);
  A.setFromTriplets(triplets.begin(), triplets.end());

  Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper> cg;
  cg.setMaxIterations(350);
  cg.setTolerance(1e-5);
  cg.compute(A);
  const Eigen::VectorXd sol = cg.solve(rhs);

  if (progress_cb) {
    progress_cb(0.75f);
  }

  std::vector<float> chi(ntot, 0.0f);
  for (int row = 0; row < nvars; ++row) {
    const auto& c = var_coords[static_cast<std::size_t>(row)];
    chi[gidx(c.x, c.y, c.z)] = static_cast<float>(sol[row]);
  }

  // Isovalue is the mean indicator value evaluated at input sample positions (Kazhdan 2006/2013).
  double iso_sum = 0.0;
  for (std::size_t p = 0; p < pts.size(); ++p) {
    const float fx = (pts[p].x() - gmin.x()) / h;
    const float fy = (pts[p].y() - gmin.y()) / h;
    const float fz = (pts[p].z() - gmin.z()) / h;
    const int ix = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 2);
    const int iy = std::clamp(static_cast<int>(std::floor(fy)), 0, ny - 2);
    const int iz = std::clamp(static_cast<int>(std::floor(fz)), 0, nz - 2);
    const float tx = std::clamp(fx - ix, 0.0f, 1.0f);
    const float ty = std::clamp(fy - iy, 0.0f, 1.0f);
    const float tz = std::clamp(fz - iz, 0.0f, 1.0f);
    double val = 0.0;
    for (int dz = 0; dz <= 1; ++dz) {
      const float wz = dz ? tz : (1.0f - tz);
      for (int dy = 0; dy <= 1; ++dy) {
        const float wy = dy ? ty : (1.0f - ty);
        for (int dx = 0; dx <= 1; ++dx) {
          const float wx = dx ? tx : (1.0f - tx);
          val += static_cast<double>(wx * wy * wz * chi[gidx(ix + dx, iy + dy, iz + dz)]);
        }
      }
    }
    iso_sum += val;
  }
  const float iso = static_cast<float>(iso_sum / static_cast<double>(pts.size()));

  // Extract isosurface only in cells near actual samples (suppresses outer boundary skirts).
  const std::vector<std::uint8_t> near_sample = dilate3DBox(seed_occ, 1, 1);

  for (int iz = 1; iz < nz - 2; ++iz) {
    for (int iy = 1; iy < ny - 2; ++iy) {
      for (int ix = 1; ix < nx - 2; ++ix) {
        if (!near_sample[gidx(ix, iy, iz)]) {
          continue;
        }
        std::array<Eigen::Vector3f, 8> cp;
        std::array<float, 8> cv;
        bool any_in = false, any_out = false;
        for (int k = 0; k < 8; ++k) {
          const int cx = ix + kCornerOffset[k][0];
          const int cy = iy + kCornerOffset[k][1];
          const int cz = iz + kCornerOffset[k][2];
          cp[static_cast<std::size_t>(k)] = Eigen::Vector3f(
              gmin.x() + static_cast<float>(cx) * h,
              gmin.y() + static_cast<float>(cy) * h,
              gmin.z() + static_cast<float>(cz) * h);
          const float v = chi[gidx(cx, cy, cz)];
          cv[static_cast<std::size_t>(k)] = v;
          if (v > iso) any_in = true;
          else any_out = true;
        }
        if (!any_in || !any_out) {
          continue;
        }
        for (int t = 0; t < 6; ++t) {
          std::array<Eigen::Vector3f, 4> tp;
          std::array<float, 4> tv;
          for (int k = 0; k < 4; ++k) {
            const int ci = kCubeTets[t][k];
            tp[static_cast<std::size_t>(k)] = cp[static_cast<std::size_t>(ci)];
            tv[static_cast<std::size_t>(k)] = cv[static_cast<std::size_t>(ci)];
          }
          polygonizeTet(tp, tv, iso, mesh);
        }
      }
    }
  }

  // Color mesh vertices by elevation for clear visual inspection.
  const float dz_span = std::max(bmax.z() - bmin.z(), 1e-3f);
  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    mesh.colors[i] = elevationColor((mesh.vertices[i].z() - bmin.z()) / dz_span);
  }

  if (progress_cb) {
    progress_cb(1.0f);
  }
  return mesh;
}

bool saveMeshObj(const TriangleMesh& mesh, const std::string& obj_path) {
  std::ofstream out(obj_path);
  if (!out) {
    return false;
  }
  out << "# TerraKin C++17 Triangle Mesh\n";
  out << std::fixed << std::setprecision(5);
  for (const auto& v : mesh.vertices) {
    out << "v " << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
  }
  const bool has_normals = (!mesh.normals.empty() && mesh.normals.size() == mesh.vertices.size());
  if (has_normals) {
    for (const auto& n : mesh.normals) {
      out << "vn " << n.x() << ' ' << n.y() << ' ' << n.z() << '\n';
    }
  }
  for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
    const std::uint32_t a = mesh.indices[i] + 1;
    const std::uint32_t b = mesh.indices[i + 1] + 1;
    const std::uint32_t c = mesh.indices[i + 2] + 1;
    if (has_normals) {
      out << "f " << a << "//" << a << ' ' << b << "//" << b << ' ' << c << "//" << c << '\n';
    } else {
      out << "f " << a << ' ' << b << ' ' << c << '\n';
    }
  }
  return static_cast<bool>(out);
}

namespace {

bool fitRobustPlane3D(
    const std::vector<Eigen::Vector3d>& pts,
    Eigen::Vector3d& out_centroid,
    Eigen::Vector3d& out_normal,
    double& out_rms) {
  if (pts.size() < 3) {
    return false;
  }

  auto fitMask = [&](const std::vector<std::uint8_t>& mask,
                     Eigen::Vector3d& c, Eigen::Vector3d& n, double& rms) -> bool {
    c = Eigen::Vector3d::Zero();
    int cnt = 0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (mask[i]) {
        c += pts[i];
        ++cnt;
      }
    }
    if (cnt < 3) return false;
    c /= static_cast<double>(cnt);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (mask[i]) {
        const Eigen::Vector3d d = pts[i] - c;
        cov += d * d.transpose();
      }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.info() != Eigen::Success) return false;
    n = eig.eigenvectors().col(0);
    if (n.z() < 0.0) n = -n;
    double sq = 0.0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (mask[i]) {
        const double r = n.dot(pts[i] - c);
        sq += r * r;
      }
    }
    rms = std::sqrt(sq / static_cast<double>(cnt));
    return true;
  };

  std::vector<std::uint8_t> mask(pts.size(), 1u);
  if (!fitMask(mask, out_centroid, out_normal, out_rms)) {
    return false;
  }

  // One LMedS outlier-rejection pass when enough points exist.
  if (pts.size() >= 6 && out_rms > 1e-4) {
    std::vector<double> res(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
      res[i] = std::abs(out_normal.dot(pts[i] - out_centroid));
    }
    std::vector<double> sorted = res;
    const std::size_t mid = sorted.size() / 2;
    std::nth_element(
        sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
    const double thresh = std::max(2.5 * sorted[mid], 0.025);
    int kept = 0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
      mask[i] = (res[i] <= thresh) ? 1u : 0u;
      kept += mask[i];
    }
    if (kept >= 3) {
      Eigen::Vector3d rc, rn;
      double rrms = 0.0;
      if (fitMask(mask, rc, rn, rrms)) {
        out_centroid = rc;
        out_normal = rn;
        out_rms = rrms;
      }
    }
  }
  return true;
}

struct Int2 {
  int x, y;
  bool operator==(const Int2& o) const { return x == o.x && y == o.y; }
};

struct Int2Hash {
  std::size_t operator()(const Int2& k) const noexcept {
    return (static_cast<std::size_t>(k.x) * 73856093u) ^
           (static_cast<std::size_t>(k.y) * 19349663u);
  }
};

}  // namespace

ConeLandingResult dropConstructionCone(
    const std::vector<OctreeVertex>& points,
    float click_x,
    float click_y,
    float click_z,
    const ConeDropOptions& opts) {
  ConeLandingResult res;
  if (!std::isfinite(click_x) || !std::isfinite(click_y) ||
      !std::isfinite(opts.cone_radius_m) || opts.cone_radius_m <= 0.0f) {
    return res;
  }
  const float r_sq = opts.cone_radius_m * opts.cone_radius_m;

  std::vector<Eigen::Vector3d> col_pts;
  col_pts.reserve(256);
  for (const auto& v : points) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    const float dx = v.x - click_x;
    const float dy = v.y - click_y;
    if (dx * dx + dy * dy <= r_sq) {
      col_pts.emplace_back(v.x, v.y, v.z);
    }
  }
  if (col_pts.size() < std::max<std::size_t>(3, opts.min_support_points)) {
    return res;
  }

  std::sort(col_pts.begin(), col_pts.end(),
            [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) { return a.z() < b.z(); });

  double z_anchor = static_cast<double>(click_z);
  const std::size_t min_k = std::max<std::size_t>(3, opts.min_support_points);
  const double band = static_cast<double>(std::max(0.10f, opts.vertical_band_m));

  if (opts.snap_to_lowest_ground) {
    // Drop downward from click_z (+1.2 m tolerance) and find the lowest dense support cluster,
    // automatically ignoring single/double underground noise spikes.
    std::vector<double> cand_z;
    cand_z.reserve(col_pts.size());
    for (const auto& p : col_pts) {
      if (!std::isfinite(click_z) || p.z() <= static_cast<double>(click_z) + 1.2) {
        cand_z.push_back(p.z());
      }
    }
    if (cand_z.size() < min_k) {
      cand_z.clear();
      for (const auto& p : col_pts) cand_z.push_back(p.z());
    }
    bool found_cluster = false;
    for (std::size_t i = 0; i + min_k <= cand_z.size(); ++i) {
      if (cand_z[i + min_k - 1] - cand_z[i] <= band) {
        z_anchor = cand_z[i];
        found_cluster = true;
        break;
      }
    }
    if (!found_cluster) {
      z_anchor = cand_z[std::min(cand_z.size() - 1, cand_z.size() / 10)];
    }
  } else if (std::isfinite(click_z)) {
    // Land directly on the clicked elevation layer (useful for bridges / upper decks).
    double best_dz = std::numeric_limits<double>::infinity();
    for (const auto& p : col_pts) {
      const double dz = std::abs(p.z() - static_cast<double>(click_z));
      if (dz < best_dz) {
        best_dz = dz;
        z_anchor = p.z();
      }
    }
  } else {
    z_anchor = col_pts[0].z();
  }

  std::vector<Eigen::Vector3d> support;
  support.reserve(col_pts.size());
  double z_min_sup = std::numeric_limits<double>::infinity();
  double z_max_sup = -std::numeric_limits<double>::infinity();
  for (const auto& p : col_pts) {
    const double lo = opts.snap_to_lowest_ground ? (z_anchor - 0.12) : (z_anchor - 0.65 * band);
    const double hi = opts.snap_to_lowest_ground ? (z_anchor + band) : (z_anchor + 0.65 * band);
    if (p.z() >= lo && p.z() <= hi) {
      support.push_back(p);
      z_min_sup = std::min(z_min_sup, p.z());
      z_max_sup = std::max(z_max_sup, p.z());
    }
  }
  if (support.size() < 3) {
    return res;
  }

  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  Eigen::Vector3d n(0.0, 0.0, 1.0);
  double rms = 0.0;
  if (!fitRobustPlane3D(support, c, n, rms)) {
    return res;
  }

  // Evaluate exact local tangent plane height at (click_x, click_y).
  double z_ground = c.z();
  if (n.z() > 0.25) {
    z_ground = c.z() - (n.x() * (static_cast<double>(click_x) - c.x()) +
                        n.y() * (static_cast<double>(click_y) - c.y())) /
                           n.z();
    z_ground = std::clamp(z_ground, z_min_sup - 0.10, z_max_sup + 0.10);
  }

  // Measure overhead clearance (e.g., tree canopy or bridge soffit) above landed cone.
  std::vector<double> overhead_dz;
  for (const auto& p : col_pts) {
    const double dz = p.z() - z_ground;
    if (dz >= static_cast<double>(opts.min_clearance_z_m) &&
        dz <= static_cast<double>(opts.max_clearance_z_m)) {
      overhead_dz.push_back(dz);
    }
  }
  float clearance = std::numeric_limits<float>::infinity();
  if (overhead_dz.size() >= 3) {
    const std::size_t k_idx = std::min<std::size_t>(2, overhead_dz.size() - 1);
    std::nth_element(
        overhead_dz.begin(),
        overhead_dz.begin() + static_cast<std::ptrdiff_t>(k_idx),
        overhead_dz.end());
    clearance = static_cast<float>(overhead_dz[k_idx]);
  }

  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
  res.landed = true;
  res.position = Eigen::Vector3f(click_x, click_y, static_cast<float>(z_ground));
  res.normal = n.cast<float>().normalized();
  res.slope_deg = static_cast<float>(std::acos(std::clamp(n.z(), 0.0, 1.0)) * kRadToDeg);
  res.roughness_m = static_cast<float>(rms);
  res.overhead_clearance_m = clearance;
  res.support_points = support.size();
  return res;
}

ConeLandingResult dropConstructionConeOnOctree(
    const OctreeStore& store,
    float click_x,
    float click_y,
    float click_z,
    const ConeDropOptions& opts) {
  if (!store.isOpen() || !std::isfinite(click_x) || !std::isfinite(click_y) ||
      !std::isfinite(opts.cone_radius_m) || opts.cone_radius_m <= 0.0f) {
    return ConeLandingResult{};
  }
  const auto& hdr = store.header();
  const float r = std::max(0.25f, opts.cone_radius_m) + 0.10f;
  const float max_clr = std::isfinite(opts.max_clearance_z_m) ? opts.max_clearance_z_m : 10.0f;
  const float z_lo = hdr.bbox_min[2] - 1.0f;
  const float z_hi = std::isfinite(click_z)
                         ? std::max(z_lo, std::min(hdr.bbox_max[2], click_z + max_clr + 1.0f))
                         : hdr.bbox_max[2];
  const Eigen::Vector3f qmin(click_x - r, click_y - r, z_lo);
  const Eigen::Vector3f qmax(click_x + r, click_y + r, z_hi);
  const auto col = store.extractRoiVertices(qmin, qmax, 60000);
  return dropConstructionCone(col, click_x, click_y, click_z, opts);
}

GroundGrowResult growDrivableGroundFromSeeds(
    std::vector<OctreeVertex>& vertices,
    const std::vector<Eigen::Vector3f>& seeds,
    bool has_goal,
    const Eigen::Vector3f& goal_pos,
    const GroundGrowOptions& opts,
    const std::function<void(float)>& progress_cb) {
  GroundGrowResult result;
  if (vertices.empty() || seeds.empty() ||
      !std::isfinite(opts.surfel_cell_m) || opts.surfel_cell_m <= 1e-4f) {
    return result;
  }

  const float cell_m = opts.surfel_cell_m;
  const float inv_c = 1.0f / cell_m;

  // Step 1: Bin all finite vertices into 2D XY columns.
  std::unordered_map<Int2, std::vector<std::uint32_t>, Int2Hash> cols;
  cols.reserve(vertices.size() / 8 + 256);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    int kx = 0, ky = 0;
    if (!floorToIntSafe(static_cast<double>(v.x) * static_cast<double>(inv_c), kx) ||
        !floorToIntSafe(static_cast<double>(v.y) * static_cast<double>(inv_c), ky)) {
      continue;
    }
    cols[Int2{kx, ky}].push_back(static_cast<std::uint32_t>(i));
  }

  struct Surfel {
    int ix = 0;
    int iy = 0;
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    Eigen::Vector3f normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    float roughness = 0.0f;
    float slope_deg = 0.0f;
    bool valid_surface = false;
    std::vector<std::uint32_t> point_indices;
  };

  // Step 2: Split each XY column into vertical Z-layers (true 3D multi-level surfels!).
  std::vector<Surfel> surfels;
  surfels.reserve(cols.size() * 2);
  std::unordered_map<Int2, std::vector<std::uint32_t>, Int2Hash> col_surfels;
  col_surfels.reserve(cols.size());

  const float z_gap = std::max(0.35f, opts.layer_z_gap_m);
  const std::size_t min_pts = std::max<std::size_t>(3, opts.min_surfel_points);

  for (auto& kv : cols) {
    auto& idxs = kv.second;
    if (idxs.size() < min_pts) continue;
    std::sort(idxs.begin(), idxs.end(), [&](std::uint32_t a, std::uint32_t b) {
      return vertices[a].z < vertices[b].z;
    });

    std::size_t start = 0;
    while (start < idxs.size()) {
      std::size_t end = start + 1;
      while (end < idxs.size() &&
             (vertices[idxs[end]].z - vertices[idxs[end - 1]].z) <= z_gap) {
        ++end;
      }
      if (end - start >= min_pts) {
        Surfel sf;
        sf.ix = kv.first.x;
        sf.iy = kv.first.y;
        sf.point_indices.assign(idxs.begin() + static_cast<std::ptrdiff_t>(start),
                                idxs.begin() + static_cast<std::ptrdiff_t>(end));
        // Initial centroid for fast neighborhood lookups during plane fitting.
        Eigen::Vector3d csum = Eigen::Vector3d::Zero();
        for (const std::uint32_t pi : sf.point_indices) {
          csum += Eigen::Vector3d(vertices[pi].x, vertices[pi].y, vertices[pi].z);
        }
        sf.centroid = (csum / static_cast<double>(sf.point_indices.size())).cast<float>();

        const std::uint32_t sid = static_cast<std::uint32_t>(surfels.size());
        col_surfels[kv.first].push_back(sid);
        surfels.push_back(std::move(sf));
      }
      start = end;
    }
  }

  result.total_surfels = surfels.size();
  if (surfels.empty()) {
    return result;
  }
  if (progress_cb) progress_cb(0.25f);

  // Step 3: OpenMP-parallel robust LMedS/PCA plane fitting per surfel.
  // When a surfel has few points (< 10), augment with nearby same-elevation neighbors for stable normal.
  constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(64);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 128)
#endif
    for (std::size_t s = 0; s < surfels.size(); ++s) {
      auto& sf = surfels[s];
      pts.clear();
      const std::size_t stride = (sf.point_indices.size() > 64) ? (sf.point_indices.size() / 48) : 1;
      for (std::size_t k = 0; k < sf.point_indices.size(); k += stride) {
        const auto& v = vertices[sf.point_indices[k]];
        pts.emplace_back(v.x, v.y, v.z);
      }

      if (pts.size() < 10) {
        const float z_ref = sf.centroid.z();
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const auto it = col_surfels.find(Int2{sf.ix + dx, sf.iy + dy});
            if (it == col_surfels.end()) continue;
            for (const std::uint32_t nsid : it->second) {
              if (std::abs(surfels[nsid].centroid.z() - z_ref) <= 0.45f) {
                const auto& npts = surfels[nsid].point_indices;
                const std::size_t nst = (npts.size() > 8) ? (npts.size() / 6) : 1;
                for (std::size_t k = 0; k < npts.size() && pts.size() < 48; k += nst) {
                  const auto& v = vertices[npts[k]];
                  pts.emplace_back(v.x, v.y, v.z);
                }
              }
            }
          }
        }
      }

      Eigen::Vector3d c = Eigen::Vector3d::Zero();
      Eigen::Vector3d n(0.0, 0.0, 1.0);
      double rms = 0.0;
      if (fitRobustPlane3D(pts, c, n, rms)) {
        sf.normal = n.cast<float>().normalized();
        sf.roughness = static_cast<float>(rms);
        sf.slope_deg = static_cast<float>(std::acos(std::clamp(n.z(), 0.0, 1.0)) * kRadToDeg);
        sf.valid_surface =
            (sf.slope_deg <= opts.max_slope_deg) && (sf.roughness <= opts.max_roughness_m);
      }
    }
  }
  if (progress_cb) progress_cb(0.60f);

  // Step 4: Locate seed surfels and run geodesic Dijkstra region growing with tangent-plane continuity.
  const std::size_t ns = surfels.size();
  std::vector<float> dist(ns, std::numeric_limits<float>::infinity());
  std::vector<std::uint8_t> reached(ns, 0u);

  using QItem = std::pair<float, std::uint32_t>;
  std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

  const int seed_ring = static_cast<int>(std::clamp(std::ceil(1.5 / static_cast<double>(cell_m)), 2.0, 256.0));
  for (const auto& seed : seeds) {
    if (!seed.allFinite()) continue;
    int six = 0, siy = 0;
    if (!floorToIntSafe(static_cast<double>(seed.x()) * static_cast<double>(inv_c), six) ||
        !floorToIntSafe(static_cast<double>(seed.y()) * static_cast<double>(inv_c), siy)) {
      continue;
    }
    std::int32_t best_sid = -1;
    float best_d2 = std::numeric_limits<float>::infinity();
    for (int dy = -seed_ring; dy <= seed_ring; ++dy) {
      for (int dx = -seed_ring; dx <= seed_ring; ++dx) {
        const auto it = col_surfels.find(Int2{six + dx, siy + dy});
        if (it == col_surfels.end()) continue;
        for (const std::uint32_t sid : it->second) {
          if (!surfels[sid].valid_surface) continue;
          const Eigen::Vector3f d = surfels[sid].centroid - seed;
          if (std::abs(d.z()) > 1.25f) continue;
          const float d2 = d.squaredNorm();
          if (d2 < best_d2) {
            best_d2 = d2;
            best_sid = static_cast<std::int32_t>(sid);
          }
        }
      }
    }
    if (best_sid >= 0) {
      const std::uint32_t sid = static_cast<std::uint32_t>(best_sid);
      dist[sid] = 0.0f;
      pq.emplace(0.0f, sid);
    }
  }

  const float min_cos_ndiff =
      static_cast<float>(std::cos(static_cast<double>(opts.max_normal_diff_deg) * kDegToRad));
  const float tan_max_slope =
      static_cast<float>(std::tan(static_cast<double>(std::min(opts.max_slope_deg, 75.0f)) * kDegToRad));
  const int ring = std::clamp(opts.gap_bridge_cells, 1, 2);

  while (!pq.empty()) {
    const auto [d_cur, cur_id] = pq.top();
    pq.pop();
    if (reached[cur_id]) continue;
    reached[cur_id] = 1u;

    const auto& p = surfels[cur_id];
    for (int dy = -ring; dy <= ring; ++dy) {
      for (int dx = -ring; dx <= ring; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const auto it = col_surfels.find(Int2{p.ix + dx, p.iy + dy});
        if (it == col_surfels.end()) continue;

        const bool is_bridge = (std::max(std::abs(dx), std::abs(dy)) > 1);
        const float step_limit = is_bridge ? (opts.max_step_m * 1.35f) : opts.max_step_m;

        for (const std::uint32_t nid : it->second) {
          if (reached[nid]) continue;
          const auto& q = surfels[nid];
          if (!q.valid_surface) continue;

          // 1. Normal smoothness check.
          if (p.normal.dot(q.normal) < min_cos_ndiff) continue;

          // 2. Symmetric tangent-plane step continuity check (invariant to smooth ramps!).
          const Eigen::Vector3f delta = q.centroid - p.centroid;
          const float d_pq = std::abs(p.normal.dot(delta));
          const float d_qp = std::abs(q.normal.dot(delta));
          if (d_pq > step_limit || d_qp > step_limit) continue;

          // 3. Sanity bound on vertical jump across gap bridges.
          const float d_xy = std::hypot(delta.x(), delta.y());
          if (std::abs(delta.z()) > d_xy * tan_max_slope + step_limit) continue;

          const float nd = d_cur + delta.norm();
          if (nd < dist[nid]) {
            dist[nid] = nd;
            pq.emplace(nd, nid);
          }
        }
      }
    }
  }

  // Step 5: Label all vertices and evaluate Goal connectivity.
  float max_geo_dist = 1.0f;
  std::unordered_map<Int2, float, Int2Hash> reached_col_z;
  reached_col_z.reserve(ns / 2 + 16);

  for (std::size_t s = 0; s < ns; ++s) {
    if (reached[s]) {
      ++result.reachable_surfels;
      result.reachable_points += surfels[s].point_indices.size();
      max_geo_dist = std::max(max_geo_dist, dist[s]);
      const Int2 key{surfels[s].ix, surfels[s].iy};
      auto it = reached_col_z.find(key);
      if (it == reached_col_z.end() || surfels[s].centroid.z() < it->second) {
        reached_col_z[key] = surfels[s].centroid.z();
      }
    }
  }
  result.grown_area_m2 = static_cast<float>(result.reachable_surfels) * cell_m * cell_m;

  // Reset all vertices to unreachable obstacle (cls=6) first.
  for (auto& v : vertices) {
    v.cls = 6;
    v.scalar = max_geo_dist;
  }

  // Paint reached ground surfels (cls=1, normal packed, scalar=geodesic dist).
  for (std::size_t s = 0; s < ns; ++s) {
    if (!reached[s]) continue;
    const auto& sf = surfels[s];
    const float gd = dist[s];
    for (const std::uint32_t pi : sf.point_indices) {
      vertices[pi].cls = 1;
      vertices[pi].scalar = gd;
      packNormal(vertices[pi], sf.normal);
    }
  }

  // Mark overhead canopy points above reached ground columns as cls=4 (canopy/overhang).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    if (vertices[i].cls == 1) continue;
    if (!std::isfinite(vertices[i].x) || !std::isfinite(vertices[i].y) || !std::isfinite(vertices[i].z)) {
      continue;
    }
    int kx = 0, ky = 0;
    if (!floorToIntSafe(static_cast<double>(vertices[i].x) * static_cast<double>(inv_c), kx) ||
        !floorToIntSafe(static_cast<double>(vertices[i].y) * static_cast<double>(inv_c), ky)) {
      continue;
    }
    const auto it = reached_col_z.find(Int2{kx, ky});
    if (it != reached_col_z.end()) {
      const float dz = vertices[i].z - it->second;
      if (dz > 1.85f) {
        vertices[i].cls = 4;  // Overhead canopy / bridge deck above reached road
      }
    }
  }

  // Check if Goal pose was reached by the grown manifold.
  if (has_goal && goal_pos.allFinite()) {
    const float goal_tol = std::max(1.5f * cell_m, 1.25f);
    int gix = 0, giy = 0;
    const bool goal_in_range =
        floorToIntSafe(static_cast<double>(goal_pos.x()) * static_cast<double>(inv_c), gix) &&
        floorToIntSafe(static_cast<double>(goal_pos.y()) * static_cast<double>(inv_c), giy);
    const int gr = static_cast<int>(
        std::clamp(std::ceil(static_cast<double>(goal_tol) / static_cast<double>(cell_m)), 2.0, 256.0));
    for (int dy = -gr; goal_in_range && dy <= gr && !result.goal_reached; ++dy) {
      for (int dx = -gr; dx <= gr && !result.goal_reached; ++dx) {
        const auto it = col_surfels.find(Int2{gix + dx, giy + dy});
        if (it == col_surfels.end()) continue;
        for (const std::uint32_t sid : it->second) {
          if (!reached[sid]) continue;
          const Eigen::Vector3f d = surfels[sid].centroid - goal_pos;
          if (std::hypot(d.x(), d.y()) <= goal_tol && std::abs(d.z()) <= 1.25f) {
            result.goal_reached = true;
            break;
          }
        }
      }
    }
  }

  // Step 6: Optional 3D triangle mesh of ONLY the grown drivable manifold!
  if (opts.export_surfel_mesh && result.reachable_surfels > 3) {
    std::vector<std::int32_t> surfel_vid(ns, -1);
    float zmin = std::numeric_limits<float>::infinity();
    float zmax = -std::numeric_limits<float>::infinity();
    for (std::size_t s = 0; s < ns; ++s) {
      if (!reached[s]) continue;
      zmin = std::min(zmin, surfels[s].centroid.z());
      zmax = std::max(zmax, surfels[s].centroid.z());
    }
    if (!(zmax > zmin)) zmax = zmin + 1.0f;

    auto& mesh = result.manifold_mesh;
    mesh.vertices.reserve(result.reachable_surfels);
    mesh.normals.reserve(result.reachable_surfels);
    mesh.colors.reserve(result.reachable_surfels);

    for (std::size_t s = 0; s < ns; ++s) {
      if (!reached[s]) continue;
      surfel_vid[s] = static_cast<std::int32_t>(mesh.vertices.size());
      mesh.vertices.push_back(surfels[s].centroid);
      mesh.normals.push_back(surfels[s].normal);
      mesh.colors.push_back(elevationColor((surfels[s].centroid.z() - zmin) / (zmax - zmin)));
    }

    auto findMatchingNeighbor = [&](std::uint32_t ref_sid, int tx, int ty) -> std::int32_t {
      const auto it = col_surfels.find(Int2{tx, ty});
      if (it == col_surfels.end()) return -1;
      const auto& p = surfels[ref_sid];
      std::int32_t best = -1;
      float best_err = opts.max_step_m * 2.0f;
      for (const std::uint32_t nid : it->second) {
        if (!reached[nid]) continue;
        const float err = std::abs(p.normal.dot(surfels[nid].centroid - p.centroid));
        if (err <= best_err) {
          best_err = err;
          best = static_cast<std::int32_t>(nid);
        }
      }
      return best;
    };

    for (std::size_t s = 0; s < ns; ++s) {
      if (!reached[s]) continue;
      const std::uint32_t s00 = static_cast<std::uint32_t>(s);
      const int ix = surfels[s].ix;
      const int iy = surfels[s].iy;
      const std::int32_t s10 = findMatchingNeighbor(s00, ix + 1, iy);
      const std::int32_t s01 = findMatchingNeighbor(s00, ix, iy + 1);
      const std::int32_t s11 = findMatchingNeighbor(s00, ix + 1, iy + 1);
      if (s10 >= 0 && s11 >= 0) {
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[s00]));
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[static_cast<std::size_t>(s10)]));
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[static_cast<std::size_t>(s11)]));
      }
      if (s11 >= 0 && s01 >= 0) {
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[s00]));
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[static_cast<std::size_t>(s11)]));
        mesh.indices.push_back(static_cast<std::uint32_t>(surfel_vid[static_cast<std::size_t>(s01)]));
      }
    }
  }

  if (progress_cb) progress_cb(1.0f);
  return result;
}

}  // namespace tkp

