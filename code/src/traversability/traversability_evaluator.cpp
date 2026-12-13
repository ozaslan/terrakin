#include "tkp/traversability/traversability_evaluator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace tkp {

namespace {
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

void edt1DExact(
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
    while (z[static_cast<std::size_t>(k + 1)] < dq) ++k;
    const int vk = v[static_cast<std::size_t>(k)];
    const double diff = dq - static_cast<double>(vk);
    d[q] = diff * diff + f[vk];
  }
}

void inflateInfeasibleCells(TraversabilityMap& map, double inflation_radius_m) {
  const int w = map.width();
  const int h = map.height();
  if (!std::isfinite(inflation_radius_m) || inflation_radius_m <= 0.0 ||
      w <= 0 || h <= 0 || !std::isfinite(map.resolution()) || map.resolution() <= 0.0) {
    return;
  }

  // Exact O(W * H) Euclidean inflation via separable 2D Felzenszwalb-Huttenlocher EDT.
  constexpr double kInf = 1e30;
  const double res = map.resolution();
  const double r_sq_px = (inflation_radius_m / res) * (inflation_radius_m / res) + 1e-12;
  const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  std::vector<double> tmp(n, kInf);

  {
    std::vector<double> f(static_cast<std::size_t>(h));
    std::vector<double> d(static_cast<std::size_t>(h));
    std::vector<int> v(static_cast<std::size_t>(h + 1));
    std::vector<double> z(static_cast<std::size_t>(h + 2));
    for (int ix = 0; ix < w; ++ix) {
      for (int iy = 0; iy < h; ++iy) {
        f[static_cast<std::size_t>(iy)] = map.at(ix, iy).feasible ? kInf : 0.0;
      }
      edt1DExact(f.data(), d.data(), h, v, z);
      for (int iy = 0; iy < h; ++iy) {
        tmp[static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
            static_cast<std::size_t>(ix)] = d[static_cast<std::size_t>(iy)];
      }
    }
  }

  {
    std::vector<double> d(static_cast<std::size_t>(w));
    std::vector<int> v(static_cast<std::size_t>(w + 1));
    std::vector<double> z(static_cast<std::size_t>(w + 2));
    for (int iy = 0; iy < h; ++iy) {
      const double* row_f = tmp.data() + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w);
      edt1DExact(row_f, d.data(), w, v, z);
      for (int ix = 0; ix < w; ++ix) {
        if (d[static_cast<std::size_t>(ix)] <= r_sq_px) {
          auto& c = map.at(ix, iy);
          if (c.feasible) {
            c.feasible = false;
            c.cost = std::numeric_limits<double>::infinity();
            c.limiting_factor = LimitingFactor::VerticalObstacle;
          }
        }
      }
    }
  }
}

}  // namespace

std::string toString(LimitingFactor factor) {
  switch (factor) {
    case LimitingFactor::None:
      return "none";
    case LimitingFactor::InvalidTerrain:
      return "invalid_terrain";
    case LimitingFactor::ObstacleSurface:
      return "obstacle_surface";
    case LimitingFactor::SlopeExceeded:
      return "slope_exceeded";
    case LimitingFactor::StepExceeded:
      return "step_exceeded";
    case LimitingFactor::RoughnessExceeded:
      return "roughness_exceeded";
    case LimitingFactor::SurfaceForbidden:
      return "surface_forbidden";
    case LimitingFactor::VerticalObstacle:
      return "vertical_obstacle";
    case LimitingFactor::OverheadClearanceExceeded:
      return "overhead_clearance_exceeded";
    case LimitingFactor::PitchExceeded:
      return "pitch_exceeded";
    case LimitingFactor::RollExceeded:
      return "roll_exceeded";
    case LimitingFactor::BellyClearanceExceeded:
      return "belly_clearance_exceeded";
  }
  return "unknown";
}

TraversabilityMap::TraversabilityMap(
    int width, int height, double resolution, double origin_x, double origin_y)
    : width_(width),
      height_(height),
      resolution_(resolution),
      origin_x_(origin_x),
      origin_y_(origin_y) {
  if (width < 0 || height < 0) {
    throw std::invalid_argument("TraversabilityMap dimensions must be non-negative.");
  }
  cells_.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
}

bool TraversabilityMap::worldToGrid(double x, double y, int& ix, int& iy) const {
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

std::size_t TraversabilityMap::feasibleCount() const {
  std::size_t count = 0;
  for (const auto& c : cells_) {
    if (c.feasible) {
      ++count;
    }
  }
  return count;
}

double TraversabilityMap::meanFeasibleCost() const {
  double sum = 0.0;
  std::size_t count = 0;
  for (const auto& c : cells_) {
    if (c.feasible && std::isfinite(c.cost)) {
      sum += c.cost;
      ++count;
    }
  }
  return (count > 0) ? (sum / static_cast<double>(count))
                     : std::numeric_limits<double>::infinity();
}

TraversabilityEvaluator::TraversabilityEvaluator(TraversabilityWeights weights)
    : weights_(weights) {}

TraversabilityMap TraversabilityEvaluator::evaluate(
    const TerrainMap& terrain, const VehicleModel& vehicle) const {
  TraversabilityMap result(
      terrain.width(), terrain.height(), terrain.resolution(),
      terrain.originX(), terrain.originY());

  // Conservative isotropic slope bound uses the tighter of pitch and effective roll limits.
  const double max_slope_rad = std::min(vehicle.maxPitchRad(), vehicle.effectiveRollLimitRad());
  const double max_step = std::min(vehicle.max_step_height, vehicle.ground_clearance);
  std::array<double, 7> surf_mult_lut{};
  for (int sc = 0; sc < 7; ++sc) {
    surf_mult_lut[static_cast<std::size_t>(sc)] =
        vehicle.surfaceMultiplier(static_cast<SurfaceClass>(sc));
  }

  for (int iy = 0; iy < terrain.height(); ++iy) {
    for (int ix = 0; ix < terrain.width(); ++ix) {
      const TerrainCell& tc = terrain.at(ix, iy);
      TraversabilityCell& out = result.at(ix, iy);

      if (!tc.valid) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::InvalidTerrain;
        continue;
      }
      if (tc.has_vertical_obstacle) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::VerticalObstacle;
        continue;
      }
      if (tc.surface == SurfaceClass::Obstacle) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::ObstacleSurface;
        continue;
      }
      if (tc.overhead_clearance < vehicle.height) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::OverheadClearanceExceeded;
        continue;
      }

      const int sc_idx = static_cast<int>(tc.surface);
      const double surface_mult = (sc_idx >= 0 && sc_idx < 7)
                                      ? surf_mult_lut[static_cast<std::size_t>(sc_idx)]
                                      : vehicle.surfaceMultiplier(tc.surface);
      if (surface_mult >= weights_.forbidden_surface_threshold) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::SurfaceForbidden;
        continue;
      }
      if (tc.slope_rad > max_slope_rad) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::SlopeExceeded;
        continue;
      }
      if (tc.step_height > max_step) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::StepExceeded;
        continue;
      }
      if (tc.roughness > vehicle.max_roughness) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::RoughnessExceeded;
        continue;
      }

      const double slope_ratio = (max_slope_rad > 1e-9) ? (tc.slope_rad / max_slope_rad) : 0.0;
      const double step_ratio = (max_step > 1e-9) ? (tc.step_height / max_step) : 0.0;
      const double rough_ratio =
          (vehicle.max_roughness > 1e-9) ? (tc.roughness / vehicle.max_roughness) : 0.0;

      const double geometric_cost =
          1.0 +
          weights_.slope_weight * slope_ratio * slope_ratio +
          weights_.roughness_weight * rough_ratio * rough_ratio +
          weights_.step_weight * step_ratio * step_ratio +
          weights_.uncertainty_weight * tc.uncertainty;

      out.cost = surface_mult * geometric_cost;
      out.feasible = true;
      out.limiting_factor = LimitingFactor::None;
    }
  }

  return result;
}

TraversabilityMap TraversabilityEvaluator::evaluateBinaryObstacle(
    const TerrainMap& terrain, double inflation_radius_m) const {
  TraversabilityMap result(
      terrain.width(), terrain.height(), terrain.resolution(),
      terrain.originX(), terrain.originY());

  for (int iy = 0; iy < terrain.height(); ++iy) {
    for (int ix = 0; ix < terrain.width(); ++ix) {
      const TerrainCell& tc = terrain.at(ix, iy);
      TraversabilityCell& out = result.at(ix, iy);
      if (!tc.valid) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::InvalidTerrain;
      } else if (tc.has_vertical_obstacle || tc.surface == SurfaceClass::Obstacle ||
                 tc.step_height > 0.65 || tc.slope_rad > 45.0 * kDegToRad) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::VerticalObstacle;
      } else {
        out.feasible = true;
        out.cost = 1.0;
        out.limiting_factor = LimitingFactor::None;
      }
    }
  }

  inflateInfeasibleCells(result, inflation_radius_m);
  return result;
}

TraversabilityMap TraversabilityEvaluator::evaluateReferenceIsotropic(
    const TerrainMap& terrain,
    const ReferenceIsotropicOptions& options) const {
  TraversabilityMap result(
      terrain.width(), terrain.height(), terrain.resolution(),
      terrain.originX(), terrain.originY());

  const double max_slope_rad = options.ref_max_slope_deg * kDegToRad;

  for (int iy = 0; iy < terrain.height(); ++iy) {
    for (int ix = 0; ix < terrain.width(); ++ix) {
      const TerrainCell& tc = terrain.at(ix, iy);
      TraversabilityCell& out = result.at(ix, iy);
      if (!tc.valid) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::InvalidTerrain;
        continue;
      }
      if (tc.has_vertical_obstacle || tc.surface == SurfaceClass::Obstacle) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::VerticalObstacle;
        continue;
      }
      if (tc.slope_rad > max_slope_rad) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::SlopeExceeded;
        continue;
      }
      if (tc.step_height > options.ref_max_step_m) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::StepExceeded;
        continue;
      }
      if (tc.roughness > options.ref_max_roughness_m) {
        out.feasible = false;
        out.limiting_factor = LimitingFactor::RoughnessExceeded;
        continue;
      }

      const double s_norm = std::clamp(tc.slope_rad / std::max(max_slope_rad, 1e-6), 0.0, 1.0);
      const double r_norm =
          std::clamp(tc.roughness / std::max(options.ref_max_roughness_m, 1e-6), 0.0, 1.0);
      const double h_norm =
          std::clamp(tc.step_height / std::max(options.ref_max_step_m, 1e-6), 0.0, 1.0);
      const double trav_score = std::clamp(0.5 * s_norm + 0.3 * r_norm + 0.2 * h_norm, 0.0, 1.0);

      // Thoresen et al. (2021) linear cost scaling: C = 1.0 + (C_max - 1.0) * T.
      out.cost = 1.0 + (options.c_max - 1.0) * trav_score;
      out.feasible = true;
      out.limiting_factor = LimitingFactor::None;
    }
  }

  inflateInfeasibleCells(result, options.inflation_radius_m);
  return result;
}

TraversabilityMap TraversabilityEvaluator::evaluateVehicleScaledIsotropic(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    double inflation_radius_m) const {
  TraversabilityMap result = evaluate(terrain, vehicle);
  inflateInfeasibleCells(result, inflation_radius_m);
  return result;
}

void TraversabilityEvaluator::computeFootprintLattice(
    double length,
    double width,
    double res_m,
    int& out_nl,
    int& out_nw,
    double& out_dl,
    double& out_dw) {
  const double safe_res = (std::isfinite(res_m) && res_m > 0.0) ? res_m : 0.50;
  const double ds = std::max(0.15, safe_res / std::sqrt(2.0));
  const double clean_l = std::isfinite(length) ? std::max(0.0, length) : 0.0;
  const double clean_w = std::isfinite(width) ? std::max(0.0, width) : 0.0;
  out_nl = static_cast<int>(std::clamp(std::ceil(clean_l / ds) + 1.0, 3.0, 29.0));
  out_nw = static_cast<int>(std::clamp(std::ceil(clean_w / ds) + 1.0, 3.0, 13.0));
  out_dl = clean_l / static_cast<double>(out_nl - 1);
  out_dw = clean_w / static_cast<double>(out_nw - 1);
}

PoseTraversability TraversabilityEvaluator::evaluateSinglePlanePose(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    double x,
    double y,
    double yaw) const {
  PoseTraversability res;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw) ||
      terrain.width() <= 0 || terrain.height() <= 0 ||
      !std::isfinite(terrain.resolution()) || terrain.resolution() <= 0.0 ||
      !std::isfinite(terrain.originX()) || !std::isfinite(terrain.originY()) ||
      !std::isfinite(vehicle.length) || !std::isfinite(vehicle.width)) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::InvalidTerrain;
    return res;
  }

  const double res_m = terrain.resolution();
  const double inv_res = 1.0 / res_m;
  const double ox = terrain.originX();
  const double oy = terrain.originY();
  const int tw = terrain.width();
  const int th = terrain.height();
  const double tw_d = static_cast<double>(tw);
  const double th_d = static_cast<double>(th);

  {
    const double cfx = std::floor((x - ox) * inv_res);
    const double cfy = std::floor((y - oy) * inv_res);
    if (!(cfx >= 0.0 && cfx < tw_d && cfy >= 0.0 && cfy < th_d)) {
      res.feasible = false;
      res.limiting_factor = LimitingFactor::InvalidTerrain;
      return res;
    }
    const TerrainCell& cc = terrain.at(static_cast<int>(cfx), static_cast<int>(cfy));
    if (!cc.valid || cc.has_vertical_obstacle || cc.surface == SurfaceClass::Obstacle) {
      res.feasible = false;
      res.limiting_factor = !cc.valid ? LimitingFactor::InvalidTerrain
                            : cc.has_vertical_obstacle ? LimitingFactor::VerticalObstacle
                                                       : LimitingFactor::ObstacleSurface;
      return res;
    }
  }

  const double c_yaw = std::cos(yaw);
  const double s_yaw = std::sin(yaw);
  const double half_l = std::max(0.05, 0.5 * vehicle.length);
  const double half_w = std::max(0.05, 0.5 * vehicle.width);
  int n_l = 3;
  int n_w = 3;
  double dl = 0.0;
  double dw = 0.0;
  computeFootprintLattice(vehicle.length, vehicle.width, res_m, n_l, n_w, dl, dw);

  std::array<double, 7> surf_mult_cache = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0};
  auto cachedSurfaceMult = [&](SurfaceClass sc) -> double {
    const int idx = static_cast<int>(sc);
    if (idx >= 0 && idx < 7) {
      double& cached = surf_mult_cache[static_cast<std::size_t>(idx)];
      if (cached < 0.0) cached = vehicle.surfaceMultiplier(sc);
      return cached;
    }
    return vehicle.surfaceMultiplier(sc);
  };
  auto sampleElevationAt = [&](int ix, int iy, double wx, double wy) -> double {
    const TerrainCell& tc = terrain.at(ix, iy);
    if (tc.normal.z() > 1e-3 &&
        (std::abs(tc.normal.x()) > 1e-12 || std::abs(tc.normal.y()) > 1e-12)) {
      const double cx = ox + (static_cast<double>(ix) + 0.5) * res_m;
      const double cy = oy + (static_cast<double>(iy) + 0.5) * res_m;
      return tc.elevation -
             (tc.normal.x() * (wx - cx) + tc.normal.y() * (wy - cy)) / tc.normal.z();
    }
    return tc.elevation;
  };

  struct EllipseSample {
    double lx;
    double ly;
    double z;
  };
  EllipseSample samples[384];
  std::size_t sample_count = 0;

  double sum_z = 0.0;
  double sum_lx2 = 0.0;
  double sum_ly2 = 0.0;
  double sum_lxz = 0.0;
  double sum_lyz = 0.0;
  double rough_sum = 0.0;
  double max_surface_mult = 1.0;

  const double inv_hl = 1.0 / half_l;
  const double inv_hw = 1.0 / half_w;
  const double step_wx = -s_yaw * dw;
  const double step_wy = c_yaw * dw;
  const TerrainCell* tcells = terrain.cells().data();

  // Perimeter-first O(1) early rejection on the 4 axial extreme tips of the oriented ellipse
  // whenever (n_l - 1) / (n_w - 1) are even (or interior axial samples nearest tips).
  {
    const int ml = (n_l - 1) / 2;
    const int mw = (n_w - 1) / 2;
    const std::array<std::pair<int, int>, 4> tips = {{{0, mw}, {n_l - 1, mw}, {ml, 0}, {ml, n_w - 1}}};
    for (const auto& [bil, biw] : tips) {
      const double plx = -half_l + static_cast<double>(bil) * dl;
      const double ply = -half_w + static_cast<double>(biw) * dw;
      if ((plx * inv_hl) * (plx * inv_hl) + (ply * inv_hw) * (ply * inv_hw) > 1.0 + 1e-9) continue;
      const double pwx = x + c_yaw * plx - s_yaw * ply;
      const double pwy = y + s_yaw * plx + c_yaw * ply;
      const double pfx = std::floor((pwx - ox) * inv_res);
      const double pfy = std::floor((pwy - oy) * inv_res);
      if (!(pfx >= 0.0 && pfx < tw_d && pfy >= 0.0 && pfy < th_d)) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      const TerrainCell& ptc =
          tcells[static_cast<std::size_t>(static_cast<int>(pfy)) * static_cast<std::size_t>(tw) +
                 static_cast<std::size_t>(static_cast<int>(pfx))];
      if (!ptc.valid) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      if (ptc.has_vertical_obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::VerticalObstacle;
        return res;
      }
      if (ptc.surface == SurfaceClass::Obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::ObstacleSurface;
        return res;
      }
      if (cachedSurfaceMult(ptc.surface) >= weights_.forbidden_surface_threshold) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::SurfaceForbidden;
        return res;
      }
    }
  }

  for (int il = 0; il < n_l; ++il) {
    const double lx = -half_l + static_cast<double>(il) * dl;
    const double nlx = lx * inv_hl;
    double ly = -half_w;
    double wx = x + c_yaw * lx - s_yaw * ly;
    double wy = y + s_yaw * lx + c_yaw * ly;
    for (int iw = 0; iw < n_w; ++iw, ly += dw, wx += step_wx, wy += step_wy) {
      const double nly = ly * inv_hw;
      if (nlx * nlx + nly * nly > 1.0 + 1e-9) {
        continue;
      }
      const double fx = std::floor((wx - ox) * inv_res);
      const double fy = std::floor((wy - oy) * inv_res);
      if (!(fx >= 0.0 && fx < tw_d && fy >= 0.0 && fy < th_d)) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      const int ix = static_cast<int>(fx);
      const int iy = static_cast<int>(fy);
      const TerrainCell& tc = terrain.at(ix, iy);
      if (!tc.valid) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      if (tc.has_vertical_obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::VerticalObstacle;
        return res;
      }
      if (tc.surface == SurfaceClass::Obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::ObstacleSurface;
        return res;
      }
      const double sm = cachedSurfaceMult(tc.surface);
      if (sm >= weights_.forbidden_surface_threshold) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::SurfaceForbidden;
        return res;
      }
      max_surface_mult = std::max(max_surface_mult, sm);
      rough_sum += tc.roughness;
      const double z_val = sampleElevationAt(ix, iy, wx, wy);
      sum_z += z_val;
      sum_lx2 += lx * lx;
      sum_ly2 += ly * ly;
      sum_lxz += lx * z_val;
      sum_lyz += ly * z_val;
      if (sample_count < 384u) {
        samples[sample_count++] = {lx, ly, z_val};
      }
    }
  }

  if (sample_count < 3u) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::InvalidTerrain;
    return res;
  }

  const double inv_n = 1.0 / static_cast<double>(sample_count);
  const double z0 = sum_z * inv_n;
  const double ax = (sum_lx2 > 1e-9) ? (sum_lxz / sum_lx2) : 0.0;
  const double ay = (sum_ly2 > 1e-9) ? (sum_lyz / sum_ly2) : 0.0;

  double res_sq_sum = 0.0;
  for (std::size_t k = 0; k < sample_count; ++k) {
    const double dz = samples[k].z - (z0 + ax * samples[k].lx + ay * samples[k].ly);
    res_sq_sum += dz * dz;
  }
  const double plane_rms = std::sqrt(res_sq_sum * inv_n);
  const double mean_rough = rough_sum * inv_n;
  const double eff_rough = std::hypot(plane_rms, mean_rough);

  const double pitch_rad = std::atan(ax);
  const double roll_rad = std::atan(ay);
  res.pitch_rad = pitch_rad;
  res.roll_rad = roll_rad;
  res.max_roughness = eff_rough;

  const double max_pitch = vehicle.maxPitchRad();
  const double max_roll = vehicle.effectiveRollLimitRad();
  if (std::abs(pitch_rad) > max_pitch) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::PitchExceeded;
    return res;
  }
  if (std::abs(roll_rad) > max_roll) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::RollExceeded;
    return res;
  }
  if (eff_rough > vehicle.max_roughness) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::RoughnessExceeded;
    return res;
  }

  const double pitch_ratio = (max_pitch > 1e-9) ? (std::abs(pitch_rad) / max_pitch) : 0.0;
  const double roll_ratio = (max_roll > 1e-9) ? (std::abs(roll_rad) / max_roll) : 0.0;
  const double rough_ratio =
      (vehicle.max_roughness > 1e-9) ? (eff_rough / vehicle.max_roughness) : 0.0;

  const double geom_cost =
      1.0 +
      weights_.slope_weight * (0.5 * pitch_ratio * pitch_ratio + 0.8 * roll_ratio * roll_ratio) +
      weights_.roughness_weight * rough_ratio * rough_ratio;

  res.cost = max_surface_mult * geom_cost;
  res.feasible = true;
  res.limiting_factor = LimitingFactor::None;
  return res;
}

PoseTraversability TraversabilityEvaluator::evaluatePose(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    double x,
    double y,
    double yaw,
    bool check_belly_clearance,
    bool check_overhead_clearance) const {
  PoseTraversability res;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw) ||
      terrain.width() <= 0 || terrain.height() <= 0 ||
      !std::isfinite(terrain.resolution()) || terrain.resolution() <= 0.0 ||
      !std::isfinite(terrain.originX()) || !std::isfinite(terrain.originY()) ||
      !std::isfinite(vehicle.length) || !std::isfinite(vehicle.width)) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::InvalidTerrain;
    return res;
  }

  const double res_m = terrain.resolution();
  const double inv_res = 1.0 / res_m;
  const double ox = terrain.originX();
  const double oy = terrain.originY();
  const int tw = terrain.width();
  const int th = terrain.height();
  const double tw_d = static_cast<double>(tw);
  const double th_d = static_cast<double>(th);

  // Fast 2-stage check: reject center cell immediately before full footprint scan.
  double center_step = 0.0;
  double center_rough = 0.0;
  {
    const double cfx = std::floor((x - ox) * inv_res);
    const double cfy = std::floor((y - oy) * inv_res);
    if (!(cfx >= 0.0 && cfx < tw_d && cfy >= 0.0 && cfy < th_d)) {
      res.feasible = false;
      res.limiting_factor = LimitingFactor::InvalidTerrain;
      return res;
    }
    const int cix = static_cast<int>(cfx);
    const int ciy = static_cast<int>(cfy);
    const TerrainCell& cc = terrain.at(cix, ciy);
    const double center_sm = vehicle.surfaceMultiplier(cc.surface);
    if (!cc.valid || cc.has_vertical_obstacle || cc.surface == SurfaceClass::Obstacle ||
        center_sm >= weights_.forbidden_surface_threshold ||
        (check_overhead_clearance && cc.overhead_clearance < vehicle.height)) {
      res.feasible = false;
      if (cc.valid && !cc.has_vertical_obstacle && cc.surface != SurfaceClass::Obstacle &&
          center_sm < weights_.forbidden_surface_threshold) {
        res.min_overhead_clearance = cc.overhead_clearance;
      }
      res.limiting_factor = !cc.valid ? LimitingFactor::InvalidTerrain
                            : cc.has_vertical_obstacle ? LimitingFactor::VerticalObstacle
                            : (cc.surface == SurfaceClass::Obstacle)
                                ? LimitingFactor::ObstacleSurface
                            : (center_sm >= weights_.forbidden_surface_threshold)
                                ? LimitingFactor::SurfaceForbidden
                                : LimitingFactor::OverheadClearanceExceeded;
      return res;
    }
    center_step = cc.step_height;
    center_rough = cc.roughness;
  }

  const double c_yaw = std::cos(yaw);
  const double s_yaw = std::sin(yaw);
  const double half_l = 0.5 * vehicle.length;
  const double half_w = 0.5 * vehicle.width;

  // Sample oriented rectangular footprint at spacing dl, dw <= res_m / sqrt(2) (no heap alloc).
  int n_l = 3;
  int n_w = 3;
  double dl = 0.0;
  double dw = 0.0;
  computeFootprintLattice(vehicle.length, vehicle.width, res_m, n_l, n_w, dl, dw);

  Eigen::Vector3d normal_sum = Eigen::Vector3d::Zero();
  double max_step = center_step;
  double max_rough = center_rough;
  double step_sum = 0.0;
  double rough_sum = 0.0;
  double max_surface_mult = 1.0;
  double uncertainty_sum = 0.0;
  double min_overhead = std::numeric_limits<double>::infinity();
  int sample_count = 0;

  // Per-pose stack cache avoids up to 77 unordered_map lookups per Hybrid A* state check.
  std::array<double, 7> surf_mult_cache = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0};
  auto cachedSurfaceMult = [&](SurfaceClass sc) -> double {
    const int idx = static_cast<int>(sc);
    if (idx >= 0 && idx < 7) {
      double& cached = surf_mult_cache[static_cast<std::size_t>(idx)];
      if (cached < 0.0) {
        cached = vehicle.surfaceMultiplier(sc);
      }
      return cached;
    }
    return vehicle.surfaceMultiplier(sc);
  };

  struct FootCellRef {
    int ix;
    int iy;
    double lx;
    double ly;
    double wx;
    double wy;
  };
  auto sampleElevationAt = [&](int ix, int iy, double wx, double wy) -> double {
    const TerrainCell& tc = terrain.at(ix, iy);
    if (tc.normal.z() > 1e-3 &&
        (std::abs(tc.normal.x()) > 1e-12 || std::abs(tc.normal.y()) > 1e-12)) {
      const double cx = ox + (static_cast<double>(ix) + 0.5) * res_m;
      const double cy = oy + (static_cast<double>(iy) + 0.5) * res_m;
      return tc.elevation -
             (tc.normal.x() * (wx - cx) + tc.normal.y() * (wy - cy)) / tc.normal.z();
    }
    return tc.elevation;
  };

  // Uninitialized stack array (zero heap alloc, zero 9-KB memset overhead on early-rejected poses).
  FootCellRef foot_samples[384];
  std::size_t foot_count = 0;

  const double step_wx = -s_yaw * dw;
  const double step_wy = c_yaw * dw;
  const TerrainCell* tcells = terrain.cells().data();

  // Perimeter-first O(1) early rejection: check 4 corners + 4 mid-edges (8 boundary lattice points)
  // before scanning all n_l * n_w (up to 351) interior footprint samples.
  {
    const int ml = n_l / 2;
    const int mw = n_w / 2;
    const std::array<std::pair<int, int>, 8> boundary_ij = {{
        {0, 0}, {0, n_w - 1}, {n_l - 1, 0}, {n_l - 1, n_w - 1},
        {0, mw}, {n_l - 1, mw}, {ml, 0}, {ml, n_w - 1}}};
    for (const auto& [bil, biw] : boundary_ij) {
      const double blx = -half_l + static_cast<double>(bil) * dl;
      const double bly = -half_w + static_cast<double>(biw) * dw;
      const double bwx = x + c_yaw * blx - s_yaw * bly;
      const double bwy = y + s_yaw * blx + c_yaw * bly;
      const double bfx = std::floor((bwx - ox) * inv_res);
      const double bfy = std::floor((bwy - oy) * inv_res);
      if (!(bfx >= 0.0 && bfx < tw_d && bfy >= 0.0 && bfy < th_d)) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      const TerrainCell& btc =
          tcells[static_cast<std::size_t>(static_cast<int>(bfy)) * static_cast<std::size_t>(tw) +
                 static_cast<std::size_t>(static_cast<int>(bfx))];
      if (!btc.valid) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      if (btc.has_vertical_obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::VerticalObstacle;
        return res;
      }
      if (btc.surface == SurfaceClass::Obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::ObstacleSurface;
        return res;
      }
      if (check_overhead_clearance && btc.overhead_clearance < vehicle.height) {
        res.feasible = false;
        res.min_overhead_clearance = std::min(min_overhead, btc.overhead_clearance);
        res.limiting_factor = LimitingFactor::OverheadClearanceExceeded;
        return res;
      }
      if (cachedSurfaceMult(btc.surface) >= weights_.forbidden_surface_threshold) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::SurfaceForbidden;
        return res;
      }
    }
  }

  for (int il = 0; il < n_l; ++il) {
    const double lx = -half_l + static_cast<double>(il) * dl;
    double ly = -half_w;
    double wx = x + c_yaw * lx - s_yaw * ly;
    double wy = y + s_yaw * lx + c_yaw * ly;
    for (int iw = 0; iw < n_w; ++iw, ly += dw, wx += step_wx, wy += step_wy) {
      const double fx = std::floor((wx - ox) * inv_res);
      const double fy = std::floor((wy - oy) * inv_res);
      if (!(fx >= 0.0 && fx < tw_d && fy >= 0.0 && fy < th_d)) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      const int ix = static_cast<int>(fx);
      const int iy = static_cast<int>(fy);

      const TerrainCell& tc = terrain.at(ix, iy);
      if (!tc.valid) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::InvalidTerrain;
        return res;
      }
      if (tc.has_vertical_obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::VerticalObstacle;
        return res;
      }
      if (tc.surface == SurfaceClass::Obstacle) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::ObstacleSurface;
        return res;
      }
      min_overhead = std::min(min_overhead, tc.overhead_clearance);
      if (check_overhead_clearance && tc.overhead_clearance < vehicle.height) {
        res.feasible = false;
        res.min_overhead_clearance = min_overhead;
        res.limiting_factor = LimitingFactor::OverheadClearanceExceeded;
        return res;
      }

      const double sm = cachedSurfaceMult(tc.surface);
      if (sm >= weights_.forbidden_surface_threshold) {
        res.feasible = false;
        res.limiting_factor = LimitingFactor::SurfaceForbidden;
        return res;
      }

      max_surface_mult = std::max(max_surface_mult, sm);
      max_step = std::max(max_step, tc.step_height);
      max_rough = std::max(max_rough, tc.roughness);
      step_sum += tc.step_height;
      rough_sum += tc.roughness;
      normal_sum += tc.normal;
      uncertainty_sum += tc.uncertainty;
      if (foot_count < 384u) {
        foot_samples[foot_count++] = {ix, iy, lx, ly, wx, wy};
      }
      ++sample_count;
    }
  }

  if (sample_count == 0 || normal_sum.norm() < 1e-9) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::InvalidTerrain;
    return res;
  }

  Eigen::Vector3d n_avg = normal_sum.normalized();
  if (n_avg.z() < 0.0) {
    n_avg = -n_avg;
  }
  if (n_avg.z() < 1e-3) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::SlopeExceeded;
    return res;
  }

  // Exact directional longitudinal pitch and cross-track lateral roll at heading yaw.
  const double tan_pitch = -(n_avg.x() * c_yaw + n_avg.y() * s_yaw) / n_avg.z();
  const double tan_roll = -(-n_avg.x() * s_yaw + n_avg.y() * c_yaw) / n_avg.z();
  const double pitch_rad = std::atan(tan_pitch);
  const double roll_rad = std::atan(tan_roll);

  res.pitch_rad = pitch_rad;
  res.roll_rad = roll_rad;
  res.max_step = max_step;
  res.max_roughness = max_rough;
  res.min_overhead_clearance = min_overhead;

  const double max_pitch = vehicle.maxPitchRad();
  const double max_roll = vehicle.effectiveRollLimitRad();

  if (std::abs(pitch_rad) > max_pitch) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::PitchExceeded;
    return res;
  }
  if (std::abs(roll_rad) > max_roll) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::RollExceeded;
    return res;
  }
  if (max_step > vehicle.max_step_height) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::StepExceeded;
    return res;
  }
  if (max_rough > vehicle.max_roughness) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::RoughnessExceeded;
    return res;
  }

  // 4-wheel contact support plane for undercarriage belly / high-centering clearance check.
  const double wb_half = 0.5 * std::min(vehicle.wheelbase, vehicle.length);
  const double tw_half = 0.5 * std::min(vehicle.track_width, vehicle.width);
  const std::array<std::pair<double, double>, 4> wheel_local = {{
      {+wb_half, +tw_half},  // FL
      {+wb_half, -tw_half},  // FR
      {-wb_half, +tw_half},  // RL
      {-wb_half, -tw_half}   // RR
  }};

  std::array<double, 4> wz{};
  bool wheels_ok = true;
  for (std::size_t k = 0; k < 4; ++k) {
    const double wx = x + c_yaw * wheel_local[k].first - s_yaw * wheel_local[k].second;
    const double wy = y + s_yaw * wheel_local[k].first + c_yaw * wheel_local[k].second;
    int ix = 0;
    int iy = 0;
    if (!terrain.worldToGrid(wx, wy, ix, iy) || !terrain.at(ix, iy).valid) {
      wheels_ok = false;
      break;
    }
    wz[k] = sampleElevationAt(ix, iy, wx, wy);
  }

  double min_belly = vehicle.ground_clearance;
  if (check_belly_clearance && wheels_ok) {
    // Least-squares support plane z_support(lx, ly) = z0 + ax * lx + ay * ly from symmetric wheels.
    const double z0 = 0.25 * (wz[0] + wz[1] + wz[2] + wz[3]);
    const double ax =
        (wb_half > 1e-6) ? ((0.5 * (wz[0] + wz[1]) - 0.5 * (wz[2] + wz[3])) / (2.0 * wb_half))
                         : 0.0;
    const double ay =
        (tw_half > 1e-6) ? ((0.5 * (wz[0] + wz[2]) - 0.5 * (wz[1] + wz[3])) / (2.0 * tw_half))
                         : 0.0;

    for (std::size_t k = 0; k < foot_count; ++k) {
      const auto& fs = foot_samples[k];
      const double z_sample = sampleElevationAt(fs.ix, fs.iy, fs.wx, fs.wy);
      const double z_support = z0 + ax * fs.lx + ay * fs.ly;
      const double protrusion = z_sample - z_support;
      const double clearance = vehicle.ground_clearance - protrusion;
      min_belly = std::min(min_belly, clearance);
    }
  }

  res.min_belly_clearance = min_belly;
  if (check_belly_clearance && min_belly < 0.0) {
    res.feasible = false;
    res.limiting_factor = LimitingFactor::BellyClearanceExceeded;
    return res;
  }

  const double pitch_ratio = (max_pitch > 1e-9) ? (std::abs(pitch_rad) / max_pitch) : 0.0;
  const double roll_ratio = (max_roll > 1e-9) ? (std::abs(roll_rad) / max_roll) : 0.0;
  const double mean_step = step_sum / static_cast<double>(sample_count);
  const double mean_rough = rough_sum / static_cast<double>(sample_count);
  const double step_ratio =
      (vehicle.max_step_height > 1e-9) ? (mean_step / vehicle.max_step_height) : 0.0;
  const double rough_ratio =
      (vehicle.max_roughness > 1e-9) ? (mean_rough / vehicle.max_roughness) : 0.0;
  const double belly_ratio =
      (check_belly_clearance && vehicle.ground_clearance > 1e-9)
          ? std::clamp(1.0 - min_belly / vehicle.ground_clearance, 0.0, 1.0)
          : 0.0;
  const double mean_unc = uncertainty_sum / static_cast<double>(sample_count);

  const double geom_cost =
      1.0 +
      weights_.slope_weight * (0.5 * pitch_ratio * pitch_ratio + 0.8 * roll_ratio * roll_ratio) +
      weights_.roughness_weight * rough_ratio * rough_ratio +
      weights_.step_weight * step_ratio * step_ratio +
      0.35 * weights_.belly_clearance_weight * belly_ratio * belly_ratio +
      weights_.uncertainty_weight * mean_unc;

  res.cost = max_surface_mult * geom_cost;
  res.feasible = true;
  res.limiting_factor = LimitingFactor::None;
  return res;
}

}  // namespace tkp
