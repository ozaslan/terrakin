#include "tkp/terrain/terrain_map.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace tkp {

std::string toString(SurfaceClass surface) {
  switch (surface) {
    case SurfaceClass::Asphalt:
      return "asphalt";
    case SurfaceClass::Gravel:
      return "gravel";
    case SurfaceClass::Soil:
      return "soil";
    case SurfaceClass::LowVegetation:
      return "low_vegetation";
    case SurfaceClass::Rock:
      return "rock";
    case SurfaceClass::Obstacle:
      return "obstacle";
    case SurfaceClass::Unknown:
    default:
      return "unknown";
  }
}

SurfaceClass surfaceClassFromString(const std::string& name) {
  if (name == "asphalt") return SurfaceClass::Asphalt;
  if (name == "gravel") return SurfaceClass::Gravel;
  if (name == "soil") return SurfaceClass::Soil;
  if (name == "low_vegetation") return SurfaceClass::LowVegetation;
  if (name == "rock") return SurfaceClass::Rock;
  if (name == "obstacle") return SurfaceClass::Obstacle;
  return SurfaceClass::Unknown;
}

TerrainMap::TerrainMap(
    int width, int height, double resolution, double origin_x, double origin_y)
    : width_(width),
      height_(height),
      resolution_(resolution),
      origin_x_(origin_x),
      origin_y_(origin_y) {
  if (width < 0 || height < 0) {
    throw std::invalid_argument("TerrainMap dimensions must be non-negative.");
  }
  cells_.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
}

bool TerrainMap::worldToGrid(double x, double y, int& ix, int& iy) const {
  if (width_ <= 0 || height_ <= 0 || !std::isfinite(resolution_) || resolution_ <= 0.0 ||
      !std::isfinite(origin_x_) || !std::isfinite(origin_y_) ||
      !std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }
  const double fx = std::floor((x - origin_x_) / resolution_);
  const double fy = std::floor((y - origin_y_) / resolution_);
  if (!(fx >= 0.0 && fx < static_cast<double>(width_) &&
        fy >= 0.0 && fy < static_cast<double>(height_))) {
    return false;
  }
  ix = static_cast<int>(fx);
  iy = static_cast<int>(fy);
  return true;
}

Eigen::Vector2d TerrainMap::gridToWorld(int ix, int iy) const {
  return Eigen::Vector2d(
      origin_x_ + (static_cast<double>(ix) + 0.5) * resolution_,
      origin_y_ + (static_cast<double>(iy) + 0.5) * resolution_);
}

namespace {

struct PlaneFitResult {
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d(0.0, 0.0, 1.0);
  double rms_residual = 0.0;
  bool ok = false;
};

PlaneFitResult fitPcaPlane(
    const std::vector<Eigen::Vector3d>& pts,
    const std::vector<double>& weights) {
  PlaneFitResult res;
  double w_sum = 0.0;
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (weights[i] <= 0.0) {
      continue;
    }
    centroid += weights[i] * pts[i];
    w_sum += weights[i];
  }
  if (w_sum <= 1e-12) {
    return res;
  }
  centroid /= w_sum;

  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (weights[i] <= 0.0) {
      continue;
    }
    const Eigen::Vector3d d = pts[i] - centroid;
    cov += weights[i] * (d * d.transpose());
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
  if (solver.info() != Eigen::Success) {
    return res;
  }

  Eigen::Vector3d normal = solver.eigenvectors().col(0);
  if (normal.z() < 0.0) {
    normal = -normal;
  }

  double sq_err = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (weights[i] <= 0.0) {
      continue;
    }
    const double r = normal.dot(pts[i] - centroid);
    sq_err += weights[i] * r * r;
  }

  res.centroid = centroid;
  res.normal = normal;
  res.rms_residual = std::sqrt(sq_err / w_sum);
  res.ok = true;
  return res;
}

struct PlaneFitScratch {
  std::vector<double> weights;
  std::vector<double> residuals;
  std::vector<double> sorted_res;
  std::vector<double> abs_dev;
};

PlaneFitResult fitRobustPlane(
    const std::vector<Eigen::Vector3d>& patch_points,
    int irls_iterations,
    double outlier_mad_scale,
    PlaneFitScratch& scratch) {
  if (patch_points.size() < 3) {
    return PlaneFitResult{};
  }

  const std::size_t n = patch_points.size();
  scratch.weights.assign(n, 1.0);
  PlaneFitResult best = fitPcaPlane(patch_points, scratch.weights);
  if (!best.ok || best.rms_residual < 1e-12 || irls_iterations <= 0) {
    return best;
  }

  // Deterministic LMedS initializer prevents step-edge contamination from tilting initial PCA.
  double best_med_res = std::numeric_limits<double>::infinity();
  Eigen::Vector3d init_centroid = best.centroid;
  Eigen::Vector3d init_normal = best.normal;

  scratch.residuals.resize(n);
  auto evalCandidate = [&](const Eigen::Vector3d& c, const Eigen::Vector3d& normal) {
    for (std::size_t i = 0; i < n; ++i) {
      scratch.residuals[i] = std::abs(normal.dot(patch_points[i] - c));
    }
    const std::size_t mid = n / 2;
    std::nth_element(
        scratch.residuals.begin(),
        scratch.residuals.begin() + static_cast<std::ptrdiff_t>(mid),
        scratch.residuals.end());
    if (scratch.residuals[mid] < best_med_res) {
      best_med_res = scratch.residuals[mid];
      init_centroid = c;
      init_normal = normal;
    }
  };

  evalCandidate(best.centroid, best.normal);

  const std::size_t max_trials = 32;
  const std::size_t stride1 = std::max<std::size_t>(1, n / 7);
  const std::size_t stride2 = std::max<std::size_t>(1, n / 5);
  for (std::size_t t = 0; t < max_trials; ++t) {
    const std::size_t i0 = (t * stride1) % n;
    const std::size_t i1 = (i0 + stride2 + t) % n;
    const std::size_t i2 = (i1 + stride1 + 2 * t + 1) % n;
    if (i0 == i1 || i1 == i2 || i0 == i2) {
      continue;
    }
    const Eigen::Vector3d e1 = patch_points[i1] - patch_points[i0];
    const Eigen::Vector3d e2 = patch_points[i2] - patch_points[i0];
    Eigen::Vector3d cross = e1.cross(e2);
    const double norm = cross.norm();
    if (norm < 1e-9) {
      continue;
    }
    cross /= norm;
    if (cross.z() < 0.0) {
      cross = -cross;
    }
    if (cross.z() < 0.2) {
      continue;
    }
    evalCandidate(patch_points[i0], cross);
  }

  Eigen::Vector3d cur_centroid = init_centroid;
  Eigen::Vector3d cur_normal = init_normal;
  scratch.sorted_res.resize(n);
  scratch.abs_dev.resize(n);

  for (int iter = 0; iter < irls_iterations; ++iter) {
    for (std::size_t i = 0; i < n; ++i) {
      scratch.residuals[i] = std::abs(cur_normal.dot(patch_points[i] - cur_centroid));
    }
    scratch.sorted_res.assign(scratch.residuals.begin(), scratch.residuals.end());
    const std::size_t mid = n / 2;
    std::nth_element(
        scratch.sorted_res.begin(),
        scratch.sorted_res.begin() + static_cast<std::ptrdiff_t>(mid),
        scratch.sorted_res.end());
    const double med = scratch.sorted_res[mid];

    for (std::size_t i = 0; i < n; ++i) {
      scratch.abs_dev[i] = std::abs(scratch.residuals[i] - med);
    }
    std::nth_element(
        scratch.abs_dev.begin(),
        scratch.abs_dev.begin() + static_cast<std::ptrdiff_t>(mid),
        scratch.abs_dev.end());
    const double mad = 1.4826 * scratch.abs_dev[mid];
    const double threshold = std::max(outlier_mad_scale * mad, 1e-3);

    std::size_t kept = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (scratch.residuals[i] <= med + threshold) {
        scratch.weights[i] = 1.0;
        ++kept;
      } else {
        scratch.weights[i] = 0.0;
      }
    }
    if (kept < 3) {
      break;
    }

    const PlaneFitResult refined = fitPcaPlane(patch_points, scratch.weights);
    if (!refined.ok) {
      break;
    }
    best = refined;
    cur_centroid = refined.centroid;
    cur_normal = refined.normal;
  }

  return best;
}

}  // namespace

TerrainMap TerrainMap::buildFromPointCloud(
    const std::vector<TerrainPoint>& points,
    const TerrainBuildOptions& options) {
  if (points.empty()) {
    throw std::invalid_argument("Cannot build TerrainMap from an empty point cloud.");
  }
  if (!std::isfinite(options.resolution) || options.resolution <= 0.0) {
    throw std::invalid_argument("TerrainBuildOptions::resolution must be positive.");
  }

  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();

  for (const auto& p : points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      continue;
    }
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  if (!std::isfinite(min_x) || !std::isfinite(min_y)) {
    throw std::invalid_argument("Cannot build TerrainMap from a cloud with no finite points.");
  }

  const double w_d = std::floor((max_x - min_x) / options.resolution) + 1.0;
  const double h_d = std::floor((max_y - min_y) / options.resolution) + 1.0;
  constexpr double kMaxGridDim = static_cast<double>(std::numeric_limits<int>::max());
  if (!(w_d >= 1.0 && w_d <= kMaxGridDim && h_d >= 1.0 && h_d <= kMaxGridDim)) {
    throw std::invalid_argument("TerrainMap grid dimensions exceed integer bounds.");
  }
  const int width = static_cast<int>(w_d);
  const int height = static_cast<int>(h_d);
  TerrainMap map(width, height, options.resolution, min_x, min_y);

  const std::size_t total_cells =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  std::vector<std::vector<std::size_t>> bins(total_cells);

  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!std::isfinite(points[i].x) || !std::isfinite(points[i].y) || !std::isfinite(points[i].z)) {
      continue;
    }
    int ix = 0;
    int iy = 0;
    if (map.worldToGrid(points[i].x, points[i].y, ix, iy)) {
      bins[static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(ix)]
          .push_back(i);
    }
  }

  // Per-cell ground floor and canopy/vertical obstacle separation when enabled.
  std::vector<std::vector<std::size_t>> ground_bins;
  std::vector<double> cell_obstacle_height(total_cells, 0.0);
  std::vector<double> cell_overhead_clearance(
      total_cells, std::numeric_limits<double>::infinity());
  std::vector<std::uint8_t> cell_has_vertical_obstacle(total_cells, 0u);

  if (options.filter_canopy_and_obstacles) {
    ground_bins.resize(total_cells);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<double> z_last;
      z_last.reserve(64);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 256)
#endif
      for (std::size_t cidx = 0; cidx < total_cells; ++cidx) {
        const auto& bin = bins[cidx];
        if (bin.empty()) {
          continue;
        }

        z_last.clear();
        for (const std::size_t idx : bin) {
          if (points[idx].is_last_return) {
            z_last.push_back(points[idx].z);
          }
        }
        if (z_last.size() < 2) {
          z_last.clear();
          for (const std::size_t idx : bin) {
            z_last.push_back(points[idx].z);
          }
        }

        // Use 15th percentile as ground floor estimate (robust against single low LiDAR outliers).
        const std::size_t q_idx = static_cast<std::size_t>(0.15 * static_cast<double>(z_last.size() - 1));
        std::nth_element(
            z_last.begin(), z_last.begin() + static_cast<std::ptrdiff_t>(q_idx), z_last.end());
        const double z_floor = z_last[q_idx];

        auto& gbin = ground_bins[cidx];
        std::uint32_t vert_obs_count = 0;
        std::uint32_t overhang_count = 0;
        double max_obs_h = 0.0;
        double min_overhang_h = std::numeric_limits<double>::infinity();

        for (const std::size_t idx : bin) {
          const double dz = points[idx].z - z_floor;
          if (dz >= -0.35 && dz <= options.ground_band_height) {
            gbin.push_back(idx);
          }
          if (dz > options.obstacle_min_z && dz <= options.max_check_height) {
            max_obs_h = std::max(max_obs_h, dz);
            if (dz <= options.vertical_obstacle_max_z) {
              ++vert_obs_count;
            } else {
              ++overhang_count;
              min_overhang_h = std::min(min_overhang_h, dz);
            }
          }
        }

        if (gbin.empty()) {
          gbin = bin;
        }
        cell_obstacle_height[cidx] = max_obs_h;
        if (vert_obs_count >= options.min_obstacle_points) {
          cell_has_vertical_obstacle[cidx] = 1u;
          cell_overhead_clearance[cidx] = 0.0;
        } else if (overhang_count >= options.min_obstacle_points) {
          cell_overhead_clearance[cidx] = min_overhang_h;
        }
      }
    }
  }

  const auto& plane_bins = options.filter_canopy_and_obstacles ? ground_bins : bins;

  const double rc_d = (std::isfinite(options.patch_radius) && options.patch_radius > 0.0)
                          ? std::ceil(options.patch_radius / options.resolution)
                          : 1.0;
  const int radius_cells =
      std::max(1, static_cast<int>(std::min(rc_d, static_cast<double>(std::max(width, height)))));
  const double radius_sq = options.patch_radius * options.patch_radius;

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<Eigen::Vector3d> patch_points;
    std::vector<Eigen::Vector3d> capped;
    PlaneFitScratch fit_scratch;
    patch_points.reserve(options.max_patch_points * 2);
    capped.reserve(options.max_patch_points);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
    for (int iy = 0; iy < height; ++iy) {
      for (int ix = 0; ix < width; ++ix) {
        const std::size_t cidx =
            static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(ix);
        const auto& center_bin = plane_bins[cidx];
        if (center_bin.empty()) {
          continue;
        }

        const Eigen::Vector2d center_xy = map.gridToWorld(ix, iy);
        patch_points.clear();
        std::array<std::uint32_t, 7> class_hist{};

        double center_z_sum = 0.0;
        for (const std::size_t idx : center_bin) {
          center_z_sum += points[idx].z;
          const auto c = static_cast<std::size_t>(points[idx].surface);
          if (c < class_hist.size()) {
            ++class_hist[c];
          }
        }
        const double center_z_mean = center_z_sum / static_cast<double>(center_bin.size());

        for (int dy = -radius_cells; dy <= radius_cells; ++dy) {
          for (int dx = -radius_cells; dx <= radius_cells; ++dx) {
            const int nx = ix + dx;
            const int ny = iy + dy;
            if (!map.inBounds(nx, ny)) {
              continue;
            }
            const auto& bin =
                plane_bins[static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) +
                           static_cast<std::size_t>(nx)];
            if (bin.empty()) {
              continue;
            }
            const std::size_t stride =
                (options.filter_canopy_and_obstacles && bin.size() > 8) ? (bin.size() / 4) : 1;
            for (std::size_t k = 0; k < bin.size(); k += stride) {
              const std::size_t idx = bin[k];
              const double px = points[idx].x - center_xy.x();
              const double py = points[idx].y - center_xy.y();
              if (px * px + py * py <= radius_sq) {
                if (!options.filter_canopy_and_obstacles ||
                    std::abs(points[idx].z - center_z_mean) <= 1.2) {
                  patch_points.emplace_back(points[idx].x, points[idx].y, points[idx].z);
                }
              }
            }
          }
        }

        // Deterministic strided capping preserves full spatial spread while bounding O(N) runtime.
        if (options.max_patch_points > 0 && patch_points.size() > options.max_patch_points) {
          capped.clear();
          const double step = static_cast<double>(patch_points.size()) /
                              static_cast<double>(options.max_patch_points);
          for (std::size_t k = 0; k < options.max_patch_points; ++k) {
            capped.push_back(patch_points[static_cast<std::size_t>(static_cast<double>(k) * step)]);
          }
          patch_points.swap(capped);
        }

        TerrainCell& cell = map.at(ix, iy);
        cell.point_count = static_cast<std::uint32_t>(bins[cidx].size());
        cell.obstacle_height = cell_obstacle_height[cidx];
        cell.overhead_clearance = cell_overhead_clearance[cidx];
        cell.has_vertical_obstacle = (cell_has_vertical_obstacle[cidx] != 0u);

        std::size_t best_class = 0;
        for (std::size_t c = 1; c < class_hist.size(); ++c) {
          if (class_hist[c] > class_hist[best_class]) {
            best_class = c;
          }
        }
        cell.surface = static_cast<SurfaceClass>(best_class);

        if (patch_points.size() >= options.min_points_for_plane) {
          const PlaneFitResult fit = fitRobustPlane(
              patch_points, options.irls_iterations, options.outlier_mad_scale, fit_scratch);
          if (fit.ok && fit.normal.z() > 1e-3) {
            cell.normal = fit.normal;
            cell.slope_rad = std::acos(std::clamp(fit.normal.z(), 0.0, 1.0));
            cell.elevation =
                fit.centroid.z() -
                (fit.normal.x() * (center_xy.x() - fit.centroid.x()) +
                 fit.normal.y() * (center_xy.y() - fit.centroid.y())) /
                    fit.normal.z();
            cell.roughness = fit.rms_residual;
            cell.uncertainty = 1.0 / std::sqrt(static_cast<double>(patch_points.size()));
            cell.valid = true;
            continue;
          }
        }

        cell.elevation = center_z_mean;
        cell.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
        cell.slope_rad = 0.0;
        cell.roughness = 0.0;
        cell.uncertainty = 1.0 / std::sqrt(static_cast<double>(center_bin.size()));
        cell.valid = true;
      }
    }
  }

  // Estimate discontinuity step height as the maximum off-plane vertical jump to valid neighbors.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int iy = 0; iy < height; ++iy) {
    for (int ix = 0; ix < width; ++ix) {
      TerrainCell& cell = map.at(ix, iy);
      if (!cell.valid || cell.normal.z() <= 1e-3) {
        continue;
      }
      const Eigen::Vector2d c_xy = map.gridToWorld(ix, iy);
      double max_step = 0.0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0) {
            continue;
          }
          const int nx = ix + dx;
          const int ny = iy + dy;
          if (!map.inBounds(nx, ny)) {
            continue;
          }
          const TerrainCell& nb = map.at(nx, ny);
          if (!nb.valid) {
            continue;
          }
          const Eigen::Vector2d n_xy = map.gridToWorld(nx, ny);
          const double expected_z =
              cell.elevation -
              (cell.normal.x() * (n_xy.x() - c_xy.x()) +
               cell.normal.y() * (n_xy.y() - c_xy.y())) /
                  cell.normal.z();
          max_step = std::max(max_step, std::abs(nb.elevation - expected_z));
        }
      }
      cell.step_height = max_step;
    }
  }

  // Filter elevated disconnected roof islands via step-continuous BFS without removing real hills.
  if (options.filter_disconnected_roofs) {
    std::vector<int> comp_id(total_cells, -1);
    std::vector<std::size_t> comp_size;
    std::vector<double> comp_min_z;

    static constexpr int kDx[4] = {1, -1, 0, 0};
    static constexpr int kDy[4] = {0, 0, 1, -1};

    for (int iy = 0; iy < height; ++iy) {
      for (int ix = 0; ix < width; ++ix) {
        const std::size_t start_idx =
            static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(ix);
        if (comp_id[start_idx] != -1) {
          continue;
        }
        const auto& sc = map.at(ix, iy);
        if (!sc.valid || sc.has_vertical_obstacle || sc.surface == SurfaceClass::Obstacle) {
          continue;
        }

        const int cid = static_cast<int>(comp_size.size());
        std::size_t count = 0;
        double min_z = sc.elevation;
        std::queue<std::pair<int, int>> q;
        q.push({ix, iy});
        comp_id[start_idx] = cid;

        while (!q.empty()) {
          const auto [cx, cy] = q.front();
          q.pop();
          ++count;
          const auto& cc = map.at(cx, cy);
          min_z = std::min(min_z, cc.elevation);

          for (int d = 0; d < 4; ++d) {
            const int nx = cx + kDx[d];
            const int ny = cy + kDy[d];
            if (!map.inBounds(nx, ny)) {
              continue;
            }
            const std::size_t nidx =
                static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(nx);
            if (comp_id[nidx] != -1) {
              continue;
            }
            const auto& nc = map.at(nx, ny);
            if (!nc.valid || nc.has_vertical_obstacle || nc.surface == SurfaceClass::Obstacle) {
              continue;
            }
            if (std::abs(nc.elevation - cc.elevation) <= options.roof_step_connectivity_m) {
              comp_id[nidx] = cid;
              q.push({nx, ny});
            }
          }
        }

        comp_size.push_back(count);
        comp_min_z.push_back(min_z);
      }
    }

    if (!comp_size.empty()) {
      // Identify largest continuous ground component and check elevated islands against it.
      const int main_cid = static_cast<int>(
          std::max_element(comp_size.begin(), comp_size.end()) - comp_size.begin());

      std::vector<bool> comp_is_roof(comp_size.size(), false);
      std::vector<double> comp_drop_sum(comp_size.size(), 0.0);
      std::vector<std::size_t> comp_drop_cnt(comp_size.size(), 0);

      for (int iy = 0; iy < height; ++iy) {
        for (int ix = 0; ix < width; ++ix) {
          const std::size_t idx =
              static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
              static_cast<std::size_t>(ix);
          const int cid = comp_id[idx];
          if (cid < 0 || cid == main_cid) {
            continue;
          }
          const double cz = map.at(ix, iy).elevation;
          for (int dy = -6; dy <= 6; dy += 2) {
            for (int dx = -6; dx <= 6; dx += 2) {
              const int nx = ix + dx;
              const int ny = iy + dy;
              if (!map.inBounds(nx, ny)) {
                continue;
              }
              const std::size_t nidx =
                  static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) +
                  static_cast<std::size_t>(nx);
              if (comp_id[nidx] >= 0 && comp_id[nidx] != cid) {
                comp_drop_sum[static_cast<std::size_t>(cid)] += (cz - map.at(nx, ny).elevation);
                ++comp_drop_cnt[static_cast<std::size_t>(cid)];
              }
            }
          }
        }
      }

      for (std::size_t cid = 0; cid < comp_size.size(); ++cid) {
        if (static_cast<int>(cid) == main_cid) {
          continue;
        }
        if (comp_drop_cnt[cid] > 0) {
          const double mean_drop =
              comp_drop_sum[cid] / static_cast<double>(comp_drop_cnt[cid]);
          if (mean_drop >= options.roof_drop_threshold_m) {
            comp_is_roof[cid] = true;
          }
        } else if (comp_min_z[cid] > comp_min_z[static_cast<std::size_t>(main_cid)] +
                                         options.roof_drop_threshold_m &&
                   comp_size[cid] * 4 < comp_size[static_cast<std::size_t>(main_cid)]) {
          comp_is_roof[cid] = true;
        }
      }

      for (int iy = 0; iy < height; ++iy) {
        for (int ix = 0; ix < width; ++ix) {
          const std::size_t idx =
              static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
              static_cast<std::size_t>(ix);
          const int cid = comp_id[idx];
          if (cid >= 0 && comp_is_roof[static_cast<std::size_t>(cid)]) {
            auto& cell = map.at(ix, iy);
            cell.has_vertical_obstacle = true;
            cell.surface = SurfaceClass::Obstacle;
          }
        }
      }
    }
  }

  return map;
}

}  // namespace tkp
