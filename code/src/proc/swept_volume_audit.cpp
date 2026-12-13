#include "tkp/proc/swept_volume_audit.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tkp {

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapAnglePi(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

struct VehicleOBB {
  Eigen::Vector3d origin;  // Ground contact point P
  Eigen::Vector3d fwd;     // Unit forward axis F (projected onto terrain tangent plane)
  Eigen::Vector3d left;    // Unit left axis L = U x F
  Eigen::Vector3d up;      // Unit terrain normal U
  double half_l = 0.0;
  double half_w = 0.0;
  double z_min = 0.0;
  double z_max = 0.0;
  Eigen::Vector3d aabb_min = Eigen::Vector3d::Zero();
  Eigen::Vector3d aabb_max = Eigen::Vector3d::Zero();

  static VehicleOBB fromPose(
      const VehiclePose3D& pose,
      double half_length,
      double half_width,
      double z0,
      double z1) {
    VehicleOBB obb;
    obb.origin = pose.ground_pos.cast<double>();
    Eigen::Vector3d U = pose.ground_normal.cast<double>();
    const double un = U.norm();
    U = (un > 1e-6 && std::isfinite(un)) ? (U / un) : Eigen::Vector3d(0.0, 0.0, 1.0);
    if (U.z() < 0.0) U = -U;

    Eigen::Vector3d F(std::cos(static_cast<double>(pose.yaw_rad)),
                      std::sin(static_cast<double>(pose.yaw_rad)),
                      0.0);
    F = F - F.dot(U) * U;
    if (F.norm() < 1e-5) {
      F = Eigen::Vector3d(1.0, 0.0, 0.0) - U.x() * U;
    }
    F.normalize();
    const Eigen::Vector3d L = U.cross(F).normalized();

    obb.fwd = F;
    obb.left = L;
    obb.up = U;
    obb.half_l = half_length;
    obb.half_w = half_width;
    obb.z_min = z0;
    obb.z_max = z1;

    // Exact tight world-space AABB from center + projected extents along world axes.
    const double z_mid = 0.5 * (z0 + z1);
    const double half_h = 0.5 * (z1 - z0);
    const Eigen::Vector3d center = obb.origin + z_mid * U;
    const Eigen::Vector3d ext(
        half_length * std::abs(F.x()) + half_width * std::abs(L.x()) + half_h * std::abs(U.x()),
        half_length * std::abs(F.y()) + half_width * std::abs(L.y()) + half_h * std::abs(U.y()),
        half_length * std::abs(F.z()) + half_width * std::abs(L.z()) + half_h * std::abs(U.z()));
    obb.aabb_min = center - ext;
    obb.aabb_max = center + ext;
    return obb;
  }

  inline bool containsPoint(const Eigen::Vector3d& q, double* out_penetration = nullptr) const {
    if (q.x() < aabb_min.x() || q.x() > aabb_max.x() ||
        q.y() < aabb_min.y() || q.y() > aabb_max.y() ||
        q.z() < aabb_min.z() || q.z() > aabb_max.z()) {
      return false;
    }
    const Eigen::Vector3d d = q - origin;
    const double lx = d.dot(fwd);
    if (std::abs(lx) > half_l) return false;
    const double ly = d.dot(left);
    if (std::abs(ly) > half_w) return false;
    const double lz = d.dot(up);
    if (lz < z_min || lz > z_max) return false;

    if (out_penetration != nullptr) {
      const double dx_in = half_l - std::abs(lx);
      const double dy_in = half_w - std::abs(ly);
      const double dz_in = std::min(lz - z_min, z_max - lz);
      *out_penetration = std::max(0.0, std::min({dx_in, dy_in, dz_in}));
    }
    return true;
  }
};

struct VoxelKey {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t z = 0;

  bool operator==(const VoxelKey& o) const {
    return x == o.x && y == o.y && z == o.z;
  }
};

struct VoxelKeyHash {
  std::size_t operator()(const VoxelKey& k) const noexcept {
    // 64-bit spatial hash combining signed voxel coordinates with large primes.
    const std::uint64_t hx = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.x)) * 73856093ULL;
    const std::uint64_t hy = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.y)) * 19349663ULL;
    const std::uint64_t hz = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.z)) * 83492791ULL;
    return static_cast<std::size_t>(hx ^ hy ^ hz);
  }
};

struct Cell2DKey {
  std::int32_t x = 0;
  std::int32_t y = 0;
  bool operator==(const Cell2DKey& o) const { return x == o.x && y == o.y; }
};

struct Cell2DKeyHash {
  std::size_t operator()(const Cell2DKey& k) const noexcept {
    return (static_cast<std::size_t>(static_cast<std::uint32_t>(k.x)) << 32) ^
           static_cast<std::size_t>(static_cast<std::uint32_t>(k.y));
  }
};

std::vector<VehiclePose3D> densifyPoses(
    const std::vector<VehiclePose3D>& input,
    double max_step_m,
    double max_yaw_deg,
    double& out_path_len) {
  out_path_len = 0.0;
  std::vector<VehiclePose3D> dense;
  if (input.empty()) return dense;

  const double step_m = std::max(0.05, max_step_m);
  const double step_yaw = std::max(1.0, max_yaw_deg) * kPi / 180.0;
  constexpr std::size_t kMaxDensePoses = 12000u;

  dense.reserve(std::min<std::size_t>(kMaxDensePoses, input.size() * 4u + 1u));
  dense.push_back(input.front());

  for (std::size_t i = 1u; i < input.size() && dense.size() < kMaxDensePoses; ++i) {
    const auto& a = input[i - 1u];
    const auto& b = input[i];
    if (!a.ground_pos.allFinite() || !b.ground_pos.allFinite()) continue;

    const Eigen::Vector3f dp = b.ground_pos - a.ground_pos;
    const double ds = static_cast<double>(dp.norm());
    const double dyaw = wrapAnglePi(static_cast<double>(b.yaw_rad) - static_cast<double>(a.yaw_rad));
    out_path_len += ds;

    const int n_dist = static_cast<int>(std::ceil(ds / step_m));
    const int n_yaw = static_cast<int>(std::ceil(std::abs(dyaw) / step_yaw));
    const int n = std::clamp(std::max({1, n_dist, n_yaw}), 1, 128);

    for (int k = 1; k <= n && dense.size() < kMaxDensePoses; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(n);
      VehiclePose3D p;
      p.ground_pos = a.ground_pos + t * dp;
      Eigen::Vector3f nrm = (1.0f - t) * a.ground_normal + t * b.ground_normal;
      const float nl = nrm.norm();
      p.ground_normal = (nl > 1e-5f && std::isfinite(nl)) ? (nrm / nl) : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
      p.yaw_rad = static_cast<float>(wrapAnglePi(static_cast<double>(a.yaw_rad) + static_cast<double>(t) * dyaw));
      dense.push_back(p);
    }
  }
  return dense;
}

void appendExposedVoxelMesh(
    const std::unordered_map<VoxelKey, std::uint32_t, VoxelKeyHash>& voxels,
    bool colliding_only,
    const Eigen::Vector3d& grid_origin,
    double h,
    const Eigen::Vector3f& free_col,
    const Eigen::Vector3f& hit_col,
    TriangleMesh& out_mesh) {
  out_mesh = TriangleMesh{};
  if (voxels.empty()) return;

  struct FaceDef {
    std::int32_t dx, dy, dz;
    Eigen::Vector3f normal;
    std::array<std::array<double, 3>, 4> corners;
    float shade;
  };
  static const std::array<FaceDef, 6> kFaces = {{
      // +X
      {1, 0, 0, Eigen::Vector3f(1, 0, 0),
       {{{{1, 0, 0}}, {{1, 1, 0}}, {{1, 1, 1}}, {{1, 0, 1}}}}, 0.94f},
      // -X
      {-1, 0, 0, Eigen::Vector3f(-1, 0, 0),
       {{{{0, 0, 0}}, {{0, 0, 1}}, {{0, 1, 1}}, {{0, 1, 0}}}}, 0.86f},
      // +Y
      {0, 1, 0, Eigen::Vector3f(0, 1, 0),
       {{{{0, 1, 0}}, {{0, 1, 1}}, {{1, 1, 1}}, {{1, 1, 0}}}}, 0.92f},
      // -Y
      {0, -1, 0, Eigen::Vector3f(0, -1, 0),
       {{{{0, 0, 0}}, {{1, 0, 0}}, {{1, 0, 1}}, {{0, 0, 1}}}}, 0.88f},
      // +Z (top)
      {0, 0, 1, Eigen::Vector3f(0, 0, 1),
       {{{{0, 0, 1}}, {{1, 0, 1}}, {{1, 1, 1}}, {{0, 1, 1}}}}, 1.00f},
      // -Z (bottom)
      {0, 0, -1, Eigen::Vector3f(0, 0, -1),
       {{{{0, 0, 0}}, {{0, 1, 0}}, {{1, 1, 0}}, {{1, 0, 0}}}}, 0.76f},
  }};

  // Rough preallocation to minimize reallocations during hull extraction.
  const std::size_t est_faces = voxels.size() * 2u;
  out_mesh.vertices.reserve(est_faces * 4u);
  out_mesh.normals.reserve(est_faces * 4u);
  out_mesh.colors.reserve(est_faces * 4u);
  out_mesh.indices.reserve(est_faces * 6u);

  for (const auto& [vk, hit_cnt] : voxels) {
    const bool is_hit = (hit_cnt > 0u);
    if (colliding_only && !is_hit) continue;

    const Eigen::Vector3f base_c = is_hit ? hit_col : free_col;
    const double vx = grid_origin.x() + static_cast<double>(vk.x) * h;
    const double vy = grid_origin.y() + static_cast<double>(vk.y) * h;
    const double vz = grid_origin.z() + static_cast<double>(vk.z) * h;

    for (const auto& fd : kFaces) {
      const VoxelKey nk{vk.x + fd.dx, vk.y + fd.dy, vk.z + fd.dz};
      const auto nit = voxels.find(nk);
      const bool neighbor_present =
          (nit != voxels.end()) && (!colliding_only || nit->second > 0u);
      // In full volume mode, also emit the internal face separating a colliding voxel
      // from a clean voxel so collision clusters remain crisply visible inside the tunnel.
      const bool boundary_between_hit_and_free =
          (!colliding_only && is_hit && nit != voxels.end() && nit->second == 0u);
      if (neighbor_present && !boundary_between_hit_and_free) {
        continue;
      }

      const std::uint32_t base_idx = static_cast<std::uint32_t>(out_mesh.vertices.size());
      const Eigen::Vector3f fc = (base_c * fd.shade).cwiseMin(Eigen::Vector3f::Ones());
      for (int c = 0; c < 4; ++c) {
        out_mesh.vertices.emplace_back(
            static_cast<float>(vx + fd.corners[c][0] * h),
            static_cast<float>(vy + fd.corners[c][1] * h),
            static_cast<float>(vz + fd.corners[c][2] * h));
        out_mesh.normals.push_back(fd.normal);
        out_mesh.colors.push_back(fc);
      }
      out_mesh.indices.push_back(base_idx + 0u);
      out_mesh.indices.push_back(base_idx + 1u);
      out_mesh.indices.push_back(base_idx + 2u);
      out_mesh.indices.push_back(base_idx + 0u);
      out_mesh.indices.push_back(base_idx + 2u);
      out_mesh.indices.push_back(base_idx + 3u);
    }
  }
}

}  // namespace

SweptVolumeAuditResult analyzeRouteSweptVolume(
    const VehicleModel& vehicle,
    const std::vector<VehiclePose3D>& poses,
    const std::vector<OctreeVertex>& cloud,
    const SweptVolumeAuditOptions& options,
    const std::string& label) {
  SweptVolumeAuditResult res;
  res.label = label.empty() ? vehicle.name : label;

  const double h = std::clamp(options.voxel_size_m, 0.05, 1.00);
  res.voxel_size_m = h;

  const double L = std::max(0.10, vehicle.length) + 2.0 * std::max(0.0, options.body_padding_m);
  const double W = std::max(0.10, vehicle.width) + 2.0 * std::max(0.0, options.body_padding_m);
  const double H = std::max(0.20, vehicle.height) + std::max(0.0, options.body_padding_m);
  const double z_min = options.use_ground_clearance
                           ? std::clamp(std::max(0.0, vehicle.ground_clearance) +
                                            std::max(0.0, options.bottom_clearance_margin_m),
                                        0.0, std::max(0.0, H - 0.05))
                           : 0.0;
  const double z_max = std::max(z_min + 0.05, H);
  res.z_min_local_m = z_min;
  res.z_max_local_m = z_max;

  if (poses.empty()) {
    return res;
  }

  // 1) Densify poses along arc length and yaw so adjacent vehicle OBBs overlap seamlessly.
  const double max_step = std::min(std::max(0.05, options.pose_step_m), 0.35 * L);
  const std::vector<VehiclePose3D> dense =
      densifyPoses(poses, max_step, options.yaw_step_deg, res.path_length_m);
  res.dense_pose_count = dense.size();
  if (dense.empty()) {
    return res;
  }

  // 2) Build tilted 3D OBBs in the exact terrain surface frame (F, L, U) and global AABB.
  std::vector<VehicleOBB> obbs;
  obbs.reserve(dense.size());
  Eigen::Vector3d glob_min(std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity());
  Eigen::Vector3d glob_max(-std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity());

  for (const auto& p : dense) {
    if (!p.ground_pos.allFinite()) continue;
    VehicleOBB obb = VehicleOBB::fromPose(p, 0.5 * L, 0.5 * W, z_min, z_max);
    glob_min = glob_min.cwiseMin(obb.aabb_min);
    glob_max = glob_max.cwiseMax(obb.aabb_max);
    obbs.push_back(std::move(obb));
  }
  if (obbs.empty() || !glob_min.allFinite() || !glob_max.allFinite()) {
    return res;
  }

  // Anchor voxel grid at glob_min - h so voxel integer coordinates stay small & exact even on UTM maps.
  const Eigen::Vector3d grid_origin = glob_min - Eigen::Vector3d(h, h, h);
  const double inv_h = 1.0 / h;

  // 3) Voxelize the union of all placed vehicle OBBs (exact non-double-counted swept volume).
  //    Value stores count of intruding point-cloud points inside that voxel (initially 0).
  std::unordered_map<VoxelKey, std::uint32_t, VoxelKeyHash> occupied_voxels;
  {
    const std::size_t n_obbs = obbs.size();
#ifdef _OPENMP
    const int n_threads = std::max(1, omp_get_max_threads());
#else
    const int n_threads = 1;
#endif
    std::vector<std::unordered_set<VoxelKey, VoxelKeyHash>> tl_sets(
        static_cast<std::size_t>(n_threads));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int idx = 0; idx < static_cast<int>(n_obbs); ++idx) {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      auto& local_set = tl_sets[static_cast<std::size_t>(tid)];
      const auto& obb = obbs[static_cast<std::size_t>(idx)];

      const int ix0 = static_cast<int>(std::floor((obb.aabb_min.x() - grid_origin.x()) * inv_h));
      const int ix1 = static_cast<int>(std::floor((obb.aabb_max.x() - grid_origin.x()) * inv_h));
      const int iy0 = static_cast<int>(std::floor((obb.aabb_min.y() - grid_origin.y()) * inv_h));
      const int iy1 = static_cast<int>(std::floor((obb.aabb_max.y() - grid_origin.y()) * inv_h));
      const int iz0 = static_cast<int>(std::floor((obb.aabb_min.z() - grid_origin.z()) * inv_h));
      const int iz1 = static_cast<int>(std::floor((obb.aabb_max.z() - grid_origin.z()) * inv_h));

      for (int iz = iz0; iz <= iz1; ++iz) {
        const double cz = grid_origin.z() + (static_cast<double>(iz) + 0.5) * h;
        for (int iy = iy0; iy <= iy1; ++iy) {
          const double cy = grid_origin.y() + (static_cast<double>(iy) + 0.5) * h;
          for (int ix = ix0; ix <= ix1; ++ix) {
            const double cx = grid_origin.x() + (static_cast<double>(ix) + 0.5) * h;
            if (obb.containsPoint(Eigen::Vector3d(cx, cy, cz))) {
              local_set.insert(VoxelKey{ix, iy, iz});
            }
          }
        }
      }
    }

    std::size_t est_total = 0u;
    for (const auto& s : tl_sets) est_total += s.size();
    occupied_voxels.reserve(est_total);
    for (const auto& s : tl_sets) {
      for (const auto& k : s) {
        occupied_voxels.emplace(k, 0u);
      }
    }
  }

  const double voxel_vol = h * h * h;
  res.occupied_voxel_count = occupied_voxels.size();
  res.occupied_volume_m3 = static_cast<double>(res.occupied_voxel_count) * voxel_vol;

  // 4) Build a fast 2D spatial grid indexing all OBBs covering each XY cell for O(1) exact point tests.
  const double cell2d = std::max(0.50, 0.5 * std::min(L, W));
  const double inv_cell2d = 1.0 / cell2d;
  std::unordered_map<Cell2DKey, std::vector<std::uint32_t>, Cell2DKeyHash> pose_grid;
  pose_grid.reserve(obbs.size() * 8u);
  for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(obbs.size()); ++k) {
    const auto& obb = obbs[k];
    const int cx0 = static_cast<int>(std::floor((obb.aabb_min.x() - grid_origin.x()) * inv_cell2d));
    const int cx1 = static_cast<int>(std::floor((obb.aabb_max.x() - grid_origin.x()) * inv_cell2d));
    const int cy0 = static_cast<int>(std::floor((obb.aabb_min.y() - grid_origin.y()) * inv_cell2d));
    const int cy1 = static_cast<int>(std::floor((obb.aabb_max.y() - grid_origin.y()) * inv_cell2d));
    for (int cy = cy0; cy <= cy1; ++cy) {
      for (int cx = cx0; cx <= cx1; ++cx) {
        pose_grid[Cell2DKey{cx, cy}].push_back(k);
      }
    }
  }

  // 5) OpenMP-parallel exact continuous OBB inclusion test across every point in the point cloud.
  if (!cloud.empty()) {
#ifdef _OPENMP
    const int n_threads = std::max(1, omp_get_max_threads());
#else
    const int n_threads = 1;
#endif
    struct ThreadHitAccum {
      std::vector<OctreeVertex> pts;
      std::vector<VoxelKey> hit_voxels;
      std::vector<std::uint8_t> pose_hit;
      double sum_pen = 0.0;
      double max_pen = 0.0;
      std::size_t n_ground = 0;
      std::size_t n_low_veg = 0;
      std::size_t n_canopy = 0;
      std::size_t n_obs = 0;
      std::size_t n_unlabeled = 0;
      std::size_t n_other = 0;
    };
    std::vector<ThreadHitAccum> tl_hits(static_cast<std::size_t>(n_threads));
    for (auto& acc : tl_hits) {
      acc.pose_hit.assign(obbs.size(), 0u);
    }

    const std::size_t n_pts = cloud.size();
    const double pen_scale = std::max(0.15, 0.35 * std::min(W, z_max - z_min));

#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096)
#endif
    for (std::int64_t pi = 0; pi < static_cast<std::int64_t>(n_pts); ++pi) {
      const auto& v = cloud[static_cast<std::size_t>(pi)];
      if (options.ignore_ground_class && v.cls == 1u) continue;
      if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;

      const double px = static_cast<double>(v.x);
      const double py = static_cast<double>(v.y);
      const double pz = static_cast<double>(v.z);
      if (px < glob_min.x() || px > glob_max.x() ||
          py < glob_min.y() || py > glob_max.y() ||
          pz < glob_min.z() || pz > glob_max.z()) {
        continue;
      }

      const int cx = static_cast<int>(std::floor((px - grid_origin.x()) * inv_cell2d));
      const int cy = static_cast<int>(std::floor((py - grid_origin.y()) * inv_cell2d));
      const auto git = pose_grid.find(Cell2DKey{cx, cy});
      if (git == pose_grid.end()) continue;

      const Eigen::Vector3d q(px, py, pz);
      bool inside_any = false;
      double best_pen = 0.0;

#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      auto& acc = tl_hits[static_cast<std::size_t>(tid)];

      for (const std::uint32_t k : git->second) {
        double pen = 0.0;
        if (obbs[k].containsPoint(q, &pen)) {
          inside_any = true;
          acc.pose_hit[k] = 1u;
          if (pen > best_pen) best_pen = pen;
        }
      }

      if (inside_any) {
        OctreeVertex hv = v;
        hv.scalar = static_cast<float>(best_pen);
        // High-contrast warning color ramp: vivid neon orange-red (grazing) -> intense magenta-crimson (deep).
        const float u = static_cast<float>(std::clamp(best_pen / pen_scale, 0.0, 1.0));
        hv.r = 255u;
        hv.g = static_cast<std::uint8_t>(std::lround(115.0f * (1.0f - u) + 18.0f * u));
        hv.b = static_cast<std::uint8_t>(std::lround(20.0f * (1.0f - u) + 128.0f * u));
        acc.pts.push_back(hv);

        const int ix = static_cast<int>(std::floor((px - grid_origin.x()) * inv_h));
        const int iy = static_cast<int>(std::floor((py - grid_origin.y()) * inv_h));
        const int iz = static_cast<int>(std::floor((pz - grid_origin.z()) * inv_h));
        acc.hit_voxels.push_back(VoxelKey{ix, iy, iz});

        acc.sum_pen += best_pen;
        if (best_pen > acc.max_pen) acc.max_pen = best_pen;
        if (v.cls == 1u) {
          ++acc.n_ground;
        } else if (v.cls == 2u) {
          ++acc.n_low_veg;
          ++acc.n_other;
        } else if (v.cls == 4u) {
          ++acc.n_canopy;
        } else if (v.cls == 6u) {
          ++acc.n_obs;
        } else {
          ++acc.n_unlabeled;
          ++acc.n_other;
        }
      }
    }

    // Merge thread-local intrusion results deterministically.
    std::size_t total_hits = 0u;
    for (const auto& acc : tl_hits) total_hits += acc.pts.size();
    res.intruding_points.reserve(total_hits);

    std::vector<std::uint8_t> any_pose_hit(obbs.size(), 0u);
    double sum_pen = 0.0;
    for (const auto& acc : tl_hits) {
      res.intruding_points.insert(res.intruding_points.end(), acc.pts.begin(), acc.pts.end());
      sum_pen += acc.sum_pen;
      if (acc.max_pen > res.max_penetration_m) res.max_penetration_m = acc.max_pen;
      res.intruding_ground_cls += acc.n_ground;
      res.intruding_low_veg_cls += acc.n_low_veg;
      res.intruding_canopy_cls += acc.n_canopy;
      res.intruding_obstacle_cls += acc.n_obs;
      res.intruding_unlabeled_cls += acc.n_unlabeled;
      res.intruding_other_cls += acc.n_other;
      for (std::size_t k = 0; k < obbs.size(); ++k) {
        if (acc.pose_hit[k]) any_pose_hit[k] = 1u;
      }
      for (const auto& vk : acc.hit_voxels) {
        // Ensure a point strictly inside the continuous OBB near a voxel edge still maps to
        // a valid colliding occupied voxel so intersected_volume_m3 > 0 whenever points intrude.
        auto it = occupied_voxels.find(vk);
        if (it != occupied_voxels.end()) {
          ++(it->second);
        } else {
          occupied_voxels.emplace(vk, 1u);
        }
      }
    }

    // Re-sync occupied_voxel_count in case a boundary intruding point added a boundary voxel.
    res.occupied_voxel_count = occupied_voxels.size();
    res.occupied_volume_m3 = static_cast<double>(res.occupied_voxel_count) * voxel_vol;

    res.intruding_point_count = res.intruding_points.size();
    res.intersects = (res.intruding_point_count > 0u);
    if (res.intruding_point_count > 0u) {
      res.mean_penetration_m = sum_pen / static_cast<double>(res.intruding_point_count);
    }

    std::size_t hit_vox = 0u;
    for (const auto& [vk, cnt] : occupied_voxels) {
      (void)vk;
      if (cnt > 0u) ++hit_vox;
    }
    res.colliding_voxel_count = hit_vox;
    res.intersected_volume_m3 = static_cast<double>(hit_vox) * voxel_vol;
    if (res.occupied_volume_m3 > 1e-12) {
      res.intersection_ratio_pct = 100.0 * res.intersected_volume_m3 / res.occupied_volume_m3;
    }

    std::size_t aff_poses = 0u;
    for (const std::uint8_t hflag : any_pose_hit) {
      if (hflag) ++aff_poses;
    }
    res.affected_pose_count = aff_poses;
    res.affected_pose_ratio_pct =
        100.0 * static_cast<double>(aff_poses) / static_cast<double>(obbs.size());
  }

  // 6) Extract clean exposed-face 3D meshes for occupied volume and intersecting sub-volume.
  if (options.build_volume_mesh) {
    appendExposedVoxelMesh(
        occupied_voxels, /*colliding_only=*/false, grid_origin, h,
        options.free_voxel_color, options.hit_voxel_color, res.occupied_volume_mesh);
    if (res.colliding_voxel_count > 0u) {
      appendExposedVoxelMesh(
          occupied_voxels, /*colliding_only=*/true, grid_origin, h,
          options.free_voxel_color, options.hit_voxel_color, res.intersection_volume_mesh);
    }
  }

  return res;
}

}  // namespace tkp
