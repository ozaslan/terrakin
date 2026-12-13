#include "tkp/proc/rising_plane_ground.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tkp {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double smoothstep01(double t) {
  t = std::clamp(t, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// Smooth C1 unilateral capped contact potential Phi_delta(d):
//   d <= 0        : 0
//   0 < d < delta : d^2 / (2 * delta)
//   d >= delta    : d - delta / 2
// Derivative Phi'_delta(d) = clip(d / delta, 0, 1) is the downward support reaction force.
inline double contactPotential(double d, double delta) {
  if (d <= 0.0) return 0.0;
  if (d < delta) return 0.5 * d * d / delta;
  return d - 0.5 * delta;
}

inline double contactForce(double d, double delta) {
  if (d <= 0.0) return 0.0;
  if (d < delta) return d / delta;
  return 1.0;
}

inline void clampSlopeDisk(double& a, double& b, double max_tan) {
  const double mag = std::hypot(a, b);
  if (mag > max_tan && mag > 1e-15) {
    const double s = max_tan / mag;
    a *= s;
    b *= s;
  }
}

// Fast UB-free covering tile index range computation without libm floor/ceil PLT calls.
// Returns false if (x, y) is outside the valid tile grid coverage.
inline bool computeTileRange(
    double x, double y,
    double gx0, double gy0, double L, double inv_stride,
    int tiles_x, int tiles_y,
    int& tx_min, int& tx_max, int& ty_min, int& ty_max) {
  if (tiles_x <= 0 || tiles_y <= 0) return false;
  const double fx_lo = (x - gx0 - L) * inv_stride - 1e-9;
  const double fx_hi = (x - gx0) * inv_stride + 1e-9;
  const double max_tx_d = static_cast<double>(tiles_x - 1);
  if (!(fx_hi >= 0.0 && fx_lo <= max_tx_d)) return false;
  const double fy_lo = (y - gy0 - L) * inv_stride - 1e-9;
  const double fy_hi = (y - gy0) * inv_stride + 1e-9;
  const double max_ty_d = static_cast<double>(tiles_y - 1);
  if (!(fy_hi >= 0.0 && fy_lo <= max_ty_d)) return false;

  if (fx_lo <= 0.0) {
    tx_min = 0;
  } else {
    const int iv = static_cast<int>(fx_lo);
    tx_min = (fx_lo > static_cast<double>(iv)) ? (iv + 1) : iv;
  }
  tx_max = (fx_hi >= max_tx_d) ? (tiles_x - 1) : static_cast<int>(fx_hi);
  if (tx_min > tx_max) return false;

  if (fy_lo <= 0.0) {
    ty_min = 0;
  } else {
    const int iv = static_cast<int>(fy_lo);
    ty_min = (fy_lo > static_cast<double>(iv)) ? (iv + 1) : iv;
  }
  ty_max = (fy_hi >= max_ty_d) ? (tiles_y - 1) : static_cast<int>(fy_hi);
  return ty_min <= ty_max;
}

// Fast inline exp(-arg) for arg in (0, 36] with < 1e-11 relative error (Cody-Waite range reduction
// + degree-9 Horner polynomial + exact IEEE-754 2^-k scaling). Eliminates libm exp() PLT calls in
// multi-million-point loops while remaining strictly UB-free and deterministic.
inline double fastExpNeg(double arg) {
  if constexpr (std::numeric_limits<double>::is_iec559 && sizeof(double) == 8) {
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi  = 0.69314718036912381649;
    constexpr double kLn2Lo  = 1.90821492927058770002e-10;
    const int k = static_cast<int>(arg * kInvLn2 + 0.5);
    const double r = (arg - static_cast<double>(k) * kLn2Hi) - static_cast<double>(k) * kLn2Lo;
    const double x = -r;
    const double p = 1.0 + x * (1.0 + x * (0.5 + x * (1.66666666666666657415e-1 +
                     x * (4.16666666666666643537e-2 + x * (8.33333333333333321769e-3 +
                     x * (1.38888888888888894190e-3 + x * (1.98412698412698412528e-4 +
                     x * (2.48015873015873015660e-5 + x * 2.75573192239858925126e-6))))))));
    const std::uint64_t pow2_bits = static_cast<std::uint64_t>(1023 - k) << 52;
    double pow2 = 0.0;
    std::memcpy(&pow2, &pow2_bits, sizeof(pow2));
    return p * pow2;
  } else {
    return std::exp(-arg);
  }
}

// Compact cache-friendly tile evaluation table (56 bytes/tile vs 120 bytes for RisingTilePlane)
// with precomputed quality weights and reliability flags for multi-million-point passes.
struct EvalTile {
  double cx = 0.0;
  double cy = 0.0;
  double a = 0.0;
  double b = 0.0;
  double c = 0.0;
  double q = 0.0;
  std::uint8_t valid = 0u;
  std::uint8_t reliable = 0u;
  std::uint8_t bridged = 0u;
  std::uint8_t pad[5] = {};
};

struct EvalTileTable {
  double grid_x0 = 0.0;
  double grid_y0 = 0.0;
  double tile_size_m = 4.0;
  double stride_m = 2.0;
  double half_L = 2.0;
  double inv_half_L = 0.5;
  double inv_stride = 0.5;
  double inv_2sig2 = 8.0;
  int tiles_x = 0;
  int tiles_y = 0;
  bool uniform_centers = true;
  std::vector<EvalTile> tiles;

  bool empty() const { return tiles.empty() || tiles_x <= 0 || tiles_y <= 0; }

  static EvalTileTable build(const RisingPlaneResult& res) {
    EvalTileTable tab;
    if (res.tiles.empty() || res.tiles_x <= 0 || res.tiles_y <= 0 ||
        !std::isfinite(res.stride_m) || res.stride_m <= 1e-9 ||
        res.tiles.size() < static_cast<std::size_t>(res.tiles_x) * static_cast<std::size_t>(res.tiles_y)) {
      return tab;
    }
    tab.grid_x0 = res.grid_x0;
    tab.grid_y0 = res.grid_y0;
    tab.tile_size_m = res.tile_size_m;
    tab.stride_m = res.stride_m;
    tab.half_L = 0.5 * res.tile_size_m;
    tab.inv_half_L = 1.0 / std::max(1e-6, tab.half_L);
    tab.inv_stride = 1.0 / res.stride_m;
    const double raw_sigma = static_cast<double>(res.options.blend_lower_sigma_m);
    const double sigma = std::isfinite(raw_sigma) ? std::max(0.05, raw_sigma) : 0.25;
    tab.inv_2sig2 = 0.5 / (sigma * sigma);
    tab.tiles_x = res.tiles_x;
    tab.tiles_y = res.tiles_y;

    const float raw_slope = res.options.max_slope_deg;
    const float safe_slope = std::isfinite(raw_slope) ? std::clamp(raw_slope, 2.0f, 75.0f) : 30.0f;
    const float slope_clamp_thr = safe_slope - 1.5f;
    tab.tiles.resize(res.tiles.size());
    for (int ty = 0; ty < res.tiles_y; ++ty) {
      const double exp_cy = res.grid_y0 + tab.half_L + static_cast<double>(ty) * res.stride_m;
      const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(res.tiles_x);
      for (int tx = 0; tx < res.tiles_x; ++tx) {
        const std::size_t i = row_off + static_cast<std::size_t>(tx);
        const auto& t = res.tiles[i];
        if (!t.valid) continue;
        const double exp_cx = res.grid_x0 + tab.half_L + static_cast<double>(tx) * res.stride_m;
        if (std::abs(t.cx - exp_cx) > 1e-6 || std::abs(t.cy - exp_cy) > 1e-6) {
          tab.uniform_centers = false;
        }
        const bool slope_clamped = (t.slope_deg >= slope_clamp_thr);
        const bool reliable = !t.was_bridged && !slope_clamped && (t.support_ratio >= 0.35f);
        double q = t.was_bridged ? 0.25 : std::clamp<double>(t.support_ratio, 0.15, 1.0);
        if (slope_clamped) q *= 0.20;
        auto& et = tab.tiles[i];
        et.cx = t.cx;
        et.cy = t.cy;
        et.a = t.a;
        et.b = t.b;
        et.c = t.c;
        et.q = q;
        et.valid = 1u;
        et.reliable = reliable ? 1u : 0u;
        et.bridged = t.was_bridged ? 1u : 0u;
      }
    }
    return tab;
  }

  inline bool evalZOnly(double x, double y, double& out_z) const {
    if (empty() || !std::isfinite(x) || !std::isfinite(y)) return false;

    int tx_min, tx_max, ty_min, ty_max;
    if (!computeTileRange(x, y, grid_x0, grid_y0, tile_size_m, inv_stride,
                          tiles_x, tiles_y, tx_min, tx_max, ty_min, ty_max)) {
      return false;
    }

    struct CandZ {
      double z;
      double wq;
      std::uint8_t reliable;
    };
    CandZ cands[25];
    int n_cands = 0;
    double z_min_reliable = std::numeric_limits<double>::infinity();
    double z_min_any = std::numeric_limits<double>::infinity();

    if (uniform_centers) {
      const int ntx = std::min(5, tx_max - tx_min + 1);
      const int nty = std::min(5, ty_max - ty_min + 1);
      double wx_s[5];
      double wy_s[5];
      for (int ix = 0; ix < ntx; ++ix) {
        const double cx = grid_x0 + half_L + static_cast<double>(tx_min + ix) * stride_m;
        const double ux = 1.0 - std::abs(x - cx) * inv_half_L;
        wx_s[ix] = (ux < -1e-6) ? -1.0 : smoothstep01(ux);
      }
      for (int iy = 0; iy < nty; ++iy) {
        const double cy = grid_y0 + half_L + static_cast<double>(ty_min + iy) * stride_m;
        const double uy = 1.0 - std::abs(y - cy) * inv_half_L;
        wy_s[iy] = (uy < -1e-6) ? -1.0 : smoothstep01(uy);
      }
      for (int iy = 0; iy < nty; ++iy) {
        const double wy = wy_s[iy];
        if (wy < 0.0) continue;
        const std::size_t row_off =
            static_cast<std::size_t>(ty_min + iy) * static_cast<std::size_t>(tiles_x);
        for (int ix = 0; ix < ntx; ++ix) {
          const double wx = wx_s[ix];
          if (wx < 0.0) continue;
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx_min + ix)];
          if (!t.valid) continue;
          const double ws = std::max(1e-5, wx * wy);
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          cands[n_cands++] = CandZ{z_val, ws * t.q, t.reliable};
          if (z_val < z_min_any) z_min_any = z_val;
          if (t.reliable && z_val < z_min_reliable) z_min_reliable = z_val;
        }
      }
    } else {
      for (int ty = ty_min; ty <= ty_max; ++ty) {
        const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x);
        for (int tx = tx_min; tx <= tx_max; ++tx) {
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx)];
          if (!t.valid) continue;
          const double ux = 1.0 - std::abs(x - t.cx) * inv_half_L;
          const double uy = 1.0 - std::abs(y - t.cy) * inv_half_L;
          if (ux < -1e-6 || uy < -1e-6) continue;
          const double ws = std::max(1e-5, smoothstep01(ux) * smoothstep01(uy));
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          if (n_cands < 25) {
            cands[n_cands++] = CandZ{z_val, ws * t.q, t.reliable};
            if (z_val < z_min_any) z_min_any = z_val;
            if (t.reliable && z_val < z_min_reliable) z_min_reliable = z_val;
          }
        }
      }
    }

    if (n_cands == 0) return false;
    if (n_cands == 1) {
      out_z = cands[0].z;
      return true;
    }

    const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
    double w_tot = 0.0;
    double z_acc = 0.0;
    for (int i = 0; i < n_cands; ++i) {
      const auto& c = cands[i];
      const double dz = c.z - z_ref;
      const double dz_pen = (dz >= 0.0) ? dz : (c.reliable ? 0.0 : -dz);
      double w_cons = 1.0;
      if (dz_pen > 0.0) {
        const double arg = dz_pen * dz_pen * inv_2sig2;
        if (arg > 36.0) continue;
        w_cons = fastExpNeg(arg);
      }
      const double w = c.wq * w_cons;
      w_tot += w;
      z_acc += w * c.z;
    }
    if (w_tot <= 1e-12) return false;
    out_z = z_acc / w_tot;
    return true;
  }

  // Exact corridor rejection test equivalent to:
  //   double zp; return evalZOnly(x, y, zp) && (z < zp - corridor_down_m || z > zp + corridor_up_m);
  // Uses the convex-hull property of evalZOnly (out_z in [z_min_any, z_max_any], always w_tot >= 3e-7)
  // to skip smoothstep01 + fastExpNeg + division for ~99% of points with 0.00% deviation.
  inline bool rejectsCorridor(
      double x, double y, double z,
      double corridor_down_m, double corridor_up_m) const {
    if (empty() || !std::isfinite(x) || !std::isfinite(y)) return false;

    int tx_min, tx_max, ty_min, ty_max;
    if (!computeTileRange(x, y, grid_x0, grid_y0, tile_size_m, inv_stride,
                          tiles_x, tiles_y, tx_min, tx_max, ty_min, ty_max)) {
      return false;
    }

    int n_cands = 0;
    double z_min_any = std::numeric_limits<double>::infinity();
    double z_max_any = -std::numeric_limits<double>::infinity();

    if (uniform_centers) {
      const int ntx = std::min(5, tx_max - tx_min + 1);
      const int nty = std::min(5, ty_max - ty_min + 1);
      std::uint8_t x_ok[5];
      std::uint8_t y_ok[5];
      for (int ix = 0; ix < ntx; ++ix) {
        const double cx = grid_x0 + half_L + static_cast<double>(tx_min + ix) * stride_m;
        x_ok[ix] = ((1.0 - std::abs(x - cx) * inv_half_L) >= -1e-6) ? 1u : 0u;
      }
      for (int iy = 0; iy < nty; ++iy) {
        const double cy = grid_y0 + half_L + static_cast<double>(ty_min + iy) * stride_m;
        y_ok[iy] = ((1.0 - std::abs(y - cy) * inv_half_L) >= -1e-6) ? 1u : 0u;
      }
      for (int iy = 0; iy < nty; ++iy) {
        if (!y_ok[iy]) continue;
        const std::size_t row_off =
            static_cast<std::size_t>(ty_min + iy) * static_cast<std::size_t>(tiles_x);
        for (int ix = 0; ix < ntx; ++ix) {
          if (!x_ok[ix]) continue;
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx_min + ix)];
          if (!t.valid) continue;
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          ++n_cands;
          if (z_val < z_min_any) z_min_any = z_val;
          if (z_val > z_max_any) z_max_any = z_val;
        }
      }
    } else {
      for (int ty = ty_min; ty <= ty_max; ++ty) {
        const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x);
        for (int tx = tx_min; tx <= tx_max; ++tx) {
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx)];
          if (!t.valid) continue;
          if ((1.0 - std::abs(x - t.cx) * inv_half_L) < -1e-6 ||
              (1.0 - std::abs(y - t.cy) * inv_half_L) < -1e-6) {
            continue;
          }
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          if (n_cands < 25) {
            ++n_cands;
            if (z_val < z_min_any) z_min_any = z_val;
            if (z_val > z_max_any) z_max_any = z_val;
          }
        }
      }
    }

    if (n_cands == 0) return false;
    if (n_cands == 1) {
      return (z < z_min_any - corridor_down_m || z > z_min_any + corridor_up_m);
    }
    if (z > z_max_any + corridor_up_m + 1e-9 || z < z_min_any - corridor_down_m - 1e-9) {
      return true;
    }
    if (z >= z_max_any - corridor_down_m + 1e-9 && z <= z_min_any + corridor_up_m - 1e-9) {
      return false;
    }
    double zp = 0.0;
    return evalZOnly(x, y, zp) && (z < zp - corridor_down_m || z > zp + corridor_up_m);
  }

  inline bool evalZAndSlope(
      double x, double y, double& out_z, double& out_a, double& out_b) const {
    if (empty() || !std::isfinite(x) || !std::isfinite(y)) return false;

    int tx_min, tx_max, ty_min, ty_max;
    if (!computeTileRange(x, y, grid_x0, grid_y0, tile_size_m, inv_stride,
                          tiles_x, tiles_y, tx_min, tx_max, ty_min, ty_max)) {
      return false;
    }

    struct CandZS {
      double z;
      double a;
      double b;
      double wq;
      std::uint8_t reliable;
    };
    CandZS cands[25];
    int n_cands = 0;
    double z_min_reliable = std::numeric_limits<double>::infinity();
    double z_min_any = std::numeric_limits<double>::infinity();

    if (uniform_centers) {
      const int ntx = std::min(5, tx_max - tx_min + 1);
      const int nty = std::min(5, ty_max - ty_min + 1);
      double wx_s[5];
      double wy_s[5];
      for (int ix = 0; ix < ntx; ++ix) {
        const double cx = grid_x0 + half_L + static_cast<double>(tx_min + ix) * stride_m;
        const double ux = 1.0 - std::abs(x - cx) * inv_half_L;
        wx_s[ix] = (ux < -1e-6) ? -1.0 : smoothstep01(ux);
      }
      for (int iy = 0; iy < nty; ++iy) {
        const double cy = grid_y0 + half_L + static_cast<double>(ty_min + iy) * stride_m;
        const double uy = 1.0 - std::abs(y - cy) * inv_half_L;
        wy_s[iy] = (uy < -1e-6) ? -1.0 : smoothstep01(uy);
      }
      for (int iy = 0; iy < nty; ++iy) {
        const double wy = wy_s[iy];
        if (wy < 0.0) continue;
        const std::size_t row_off =
            static_cast<std::size_t>(ty_min + iy) * static_cast<std::size_t>(tiles_x);
        for (int ix = 0; ix < ntx; ++ix) {
          const double wx = wx_s[ix];
          if (wx < 0.0) continue;
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx_min + ix)];
          if (!t.valid) continue;
          const double ws = std::max(1e-5, wx * wy);
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          cands[n_cands++] = CandZS{z_val, t.a, t.b, ws * t.q, t.reliable};
          if (z_val < z_min_any) z_min_any = z_val;
          if (t.reliable && z_val < z_min_reliable) z_min_reliable = z_val;
        }
      }
    } else {
      for (int ty = ty_min; ty <= ty_max; ++ty) {
        const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x);
        for (int tx = tx_min; tx <= tx_max; ++tx) {
          const auto& t = tiles[row_off + static_cast<std::size_t>(tx)];
          if (!t.valid) continue;
          const double ux = 1.0 - std::abs(x - t.cx) * inv_half_L;
          const double uy = 1.0 - std::abs(y - t.cy) * inv_half_L;
          if (ux < -1e-6 || uy < -1e-6) continue;
          const double ws = std::max(1e-5, smoothstep01(ux) * smoothstep01(uy));
          const double z_val = t.c + t.a * (x - t.cx) + t.b * (y - t.cy);
          if (n_cands < 25) {
            cands[n_cands++] = CandZS{z_val, t.a, t.b, ws * t.q, t.reliable};
            if (z_val < z_min_any) z_min_any = z_val;
            if (t.reliable && z_val < z_min_reliable) z_min_reliable = z_val;
          }
        }
      }
    }

    if (n_cands == 0) return false;
    if (n_cands == 1) {
      out_z = cands[0].z;
      out_a = cands[0].a;
      out_b = cands[0].b;
      return true;
    }

    const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
    double w_tot = 0.0;
    double z_acc = 0.0;
    double a_acc = 0.0;
    double b_acc = 0.0;
    for (int i = 0; i < n_cands; ++i) {
      const auto& c = cands[i];
      const double dz = c.z - z_ref;
      const double dz_pen = (dz >= 0.0) ? dz : (c.reliable ? 0.0 : -dz);
      double w_cons = 1.0;
      if (dz_pen > 0.0) {
        const double arg = dz_pen * dz_pen * inv_2sig2;
        if (arg > 36.0) continue;
        w_cons = fastExpNeg(arg);
      }
      const double w = c.wq * w_cons;
      w_tot += w;
      z_acc += w * c.z;
      a_acc += w * c.a;
      b_acc += w * c.b;
    }
    if (w_tot <= 1e-12) return false;
    const double inv_w = 1.0 / w_tot;
    out_z = z_acc * inv_w;
    out_a = a_acc * inv_w;
    out_b = b_acc * inv_w;
    return true;
  }
};

// Fast Z-only C1-blended ground query (for ad-hoc single queries without a prebuilt EvalTileTable).
inline bool evaluateGroundZOnly(
    const RisingPlaneResult& res, double x, double y, double& out_z) {
  if (res.tiles.empty() || res.tiles_x <= 0 || res.tiles_y <= 0 ||
      !std::isfinite(res.stride_m) || res.stride_m <= 1e-9 ||
      !std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }

  const double inv_stride = 1.0 / res.stride_m;
  const double half_L = 0.5 * res.tile_size_m;
  const double inv_half_L = 1.0 / std::max(1e-6, half_L);

  int tx_min, tx_max, ty_min, ty_max;
  if (!computeTileRange(x, y, res.grid_x0, res.grid_y0, res.tile_size_m, inv_stride,
                        res.tiles_x, res.tiles_y, tx_min, tx_max, ty_min, ty_max)) {
    return false;
  }

  struct CandZ {
    double z;
    double wq;
    bool reliable;
  };
  CandZ cands[25];
  int n_cands = 0;
  double z_min_reliable = std::numeric_limits<double>::infinity();
  double z_min_any = std::numeric_limits<double>::infinity();
  const float slope_clamp_thr = res.options.max_slope_deg - 1.5f;

  for (int ty = ty_min; ty <= ty_max; ++ty) {
    const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(res.tiles_x);
    for (int tx = tx_min; tx <= tx_max; ++tx) {
      const auto& t = res.tiles[row_off + static_cast<std::size_t>(tx)];
      if (!t.valid) continue;
      const double ux = 1.0 - std::abs(x - t.cx) * inv_half_L;
      const double uy = 1.0 - std::abs(y - t.cy) * inv_half_L;
      if (ux < -1e-6 || uy < -1e-6) continue;

      const double ws = std::max(1e-5, smoothstep01(ux) * smoothstep01(uy));
      const bool slope_clamped = (t.slope_deg >= slope_clamp_thr);
      const bool reliable = !t.was_bridged && !slope_clamped && (t.support_ratio >= 0.35f);
      double q = t.was_bridged ? 0.25 : std::clamp<double>(t.support_ratio, 0.15, 1.0);
      if (slope_clamped) q *= 0.20;

      const double z_val = t.evalZ(x, y);
      if (n_cands < 25) {
        cands[n_cands++] = CandZ{z_val, ws * q, reliable};
        if (z_val < z_min_any) z_min_any = z_val;
        if (reliable && z_val < z_min_reliable) z_min_reliable = z_val;
      }
    }
  }

  if (n_cands == 0) return false;
  if (n_cands == 1) {
    out_z = cands[0].z;
    return true;
  }

  const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
  const double sigma = std::max(0.05, static_cast<double>(res.options.blend_lower_sigma_m));
  const double inv_2sig2 = 0.5 / (sigma * sigma);

  double w_tot = 0.0;
  double z_acc = 0.0;
  for (int i = 0; i < n_cands; ++i) {
    const auto& c = cands[static_cast<std::size_t>(i)];
    const double dz = c.z - z_ref;
    const double dz_pen = (dz >= 0.0) ? dz : (c.reliable ? 0.0 : -dz);
    double w_cons = 1.0;
    if (dz_pen > 0.0) {
      const double arg = dz_pen * dz_pen * inv_2sig2;
      if (arg > 36.0) continue;
      w_cons = fastExpNeg(arg);
    }
    const double w = c.wq * w_cons;
    w_tot += w;
    z_acc += w * c.z;
  }

  if (w_tot <= 1e-12) return false;
  out_z = z_acc / w_tot;
  return true;
}

// Fast Z + raw slope (a, b) query avoiding sqrt normalization until needed.
inline bool evaluateGroundZAndSlope(
    const RisingPlaneResult& res, double x, double y,
    double& out_z, double& out_a, double& out_b) {
  if (res.tiles.empty() || res.tiles_x <= 0 || res.tiles_y <= 0 ||
      !std::isfinite(res.stride_m) || res.stride_m <= 1e-9 ||
      !std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }

  const double inv_stride = 1.0 / res.stride_m;
  const double half_L = 0.5 * res.tile_size_m;
  const double inv_half_L = 1.0 / std::max(1e-6, half_L);

  int tx_min, tx_max, ty_min, ty_max;
  if (!computeTileRange(x, y, res.grid_x0, res.grid_y0, res.tile_size_m, inv_stride,
                        res.tiles_x, res.tiles_y, tx_min, tx_max, ty_min, ty_max)) {
    return false;
  }

  struct CandZS {
    double z;
    double a;
    double b;
    double wq;
    bool reliable;
  };
  CandZS cands[25];
  int n_cands = 0;
  double z_min_reliable = std::numeric_limits<double>::infinity();
  double z_min_any = std::numeric_limits<double>::infinity();
  const float slope_clamp_thr = res.options.max_slope_deg - 1.5f;

  for (int ty = ty_min; ty <= ty_max; ++ty) {
    const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(res.tiles_x);
    for (int tx = tx_min; tx <= tx_max; ++tx) {
      const auto& t = res.tiles[row_off + static_cast<std::size_t>(tx)];
      if (!t.valid) continue;
      const double ux = 1.0 - std::abs(x - t.cx) * inv_half_L;
      const double uy = 1.0 - std::abs(y - t.cy) * inv_half_L;
      if (ux < -1e-6 || uy < -1e-6) continue;

      const double ws = std::max(1e-5, smoothstep01(ux) * smoothstep01(uy));
      const bool slope_clamped = (t.slope_deg >= slope_clamp_thr);
      const bool reliable = !t.was_bridged && !slope_clamped && (t.support_ratio >= 0.35f);
      double q = t.was_bridged ? 0.25 : std::clamp<double>(t.support_ratio, 0.15, 1.0);
      if (slope_clamped) q *= 0.20;

      const double z_val = t.evalZ(x, y);
      if (n_cands < 25) {
        cands[n_cands++] = CandZS{z_val, t.a, t.b, ws * q, reliable};
        if (z_val < z_min_any) z_min_any = z_val;
        if (reliable && z_val < z_min_reliable) z_min_reliable = z_val;
      }
    }
  }

  if (n_cands == 0) return false;
  if (n_cands == 1) {
    out_z = cands[0].z;
    out_a = cands[0].a;
    out_b = cands[0].b;
    return true;
  }

  const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
  const double sigma = std::max(0.05, static_cast<double>(res.options.blend_lower_sigma_m));
  const double inv_2sig2 = 0.5 / (sigma * sigma);

  double w_tot = 0.0;
  double z_acc = 0.0;
  double a_acc = 0.0;
  double b_acc = 0.0;
  for (int i = 0; i < n_cands; ++i) {
    const auto& c = cands[static_cast<std::size_t>(i)];
    const double dz = c.z - z_ref;
    const double dz_pen = (dz >= 0.0) ? dz : (c.reliable ? 0.0 : -dz);
    double w_cons = 1.0;
    if (dz_pen > 0.0) {
      const double arg = dz_pen * dz_pen * inv_2sig2;
      if (arg > 36.0) continue;
      w_cons = fastExpNeg(arg);
    }
    const double w = c.wq * w_cons;
    w_tot += w;
    z_acc += w * c.z;
    a_acc += w * c.a;
    b_acc += w * c.b;
  }

  if (w_tot <= 1e-12) return false;
  const double inv_w = 1.0 / w_tot;
  out_z = z_acc * inv_w;
  out_a = a_acc * inv_w;
  out_b = b_acc * inv_w;
  return true;
}

struct RisingTileScratch {
  std::vector<double> cell_z_low;
  std::vector<double> cell_z_any;
  std::vector<double> sorted_cell_z;
  std::vector<std::uint8_t> cell_used;
  std::vector<double> cu;
  std::vector<double> cv;
  std::vector<double> cz;
  std::vector<double> cw;
  std::vector<std::uint32_t> cids;
  std::vector<std::uint8_t> cell_supported;
};

RisingTilePlane solveSingleRisingTileWithScratch(
    double tile_cx,
    double tile_cy,
    double half_size,
    const std::vector<RisingActiveCell>& active_cells,
    const std::vector<RisingSupportContact>& contacts,
    const RisingPlaneOptions& opts,
    bool has_warm_start,
    double warm_c_at_center,
    double warm_a,
    double warm_b,
    RisingTileScratch& sc);

// Color ramp for slope angle in [0, 30 deg]: emerald green -> amber -> crimson.
Eigen::Vector3f slopeColor(float slope_deg, bool was_bridged) {
  if (was_bridged) {
    return Eigen::Vector3f(0.20f, 0.76f, 0.90f);
  }
  const float t = std::clamp(slope_deg / 28.0f, 0.0f, 1.0f);
  const Eigen::Vector3f c0(0.18f, 0.78f, 0.46f);  // 0 deg: emerald
  const Eigen::Vector3f c1(0.95f, 0.76f, 0.20f);  // 14 deg: amber
  const Eigen::Vector3f c2(0.90f, 0.28f, 0.24f);  // 28+ deg: crimson
  if (t < 0.5f) {
    return c0 + (c1 - c0) * (t * 2.0f);
  }
  return c1 + (c2 - c1) * ((t - 0.5f) * 2.0f);
}

struct SubCellStratum {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  float weight = 0.0f;
};

struct SubCellRecord {
  double mean_x = 0.0;
  double mean_y = 0.0;
  float lift_weight = 0.0f;
  std::uint8_t num_strata = 0;
  std::array<SubCellStratum, 4> strata{};
};

struct SubCellGrid {
  double x_min = 0.0;
  double y_min = 0.0;
  double x_max = 0.0;
  double y_max = 0.0;
  double h = 0.50;
  int gw = 0;
  int gh = 0;
  std::size_t accepted_points = 0;
  std::vector<std::uint32_t> cell_point_counts;
  std::vector<std::int32_t> cell_record_idx;  // -1 = empty cell, >= 0 = index into compact cells
  std::vector<SubCellRecord> cells;           // Compact occupied cells only
};

struct CloudBounds2D {
  double x_min = 0.0;
  double x_max = 0.0;
  double y_min = 0.0;
  double y_max = 0.0;
};

CloudBounds2D computeBounds2D(const std::vector<Eigen::Vector3f>& coords) {
  CloudBounds2D b;
  double xmin = std::numeric_limits<double>::infinity();
  double xmax = -std::numeric_limits<double>::infinity();
  double ymin = std::numeric_limits<double>::infinity();
  double ymax = -std::numeric_limits<double>::infinity();

#ifdef _OPENMP
#pragma omp parallel for reduction(min : xmin, ymin) reduction(max : xmax, ymax) schedule(static)
#endif
  for (std::size_t i = 0; i < coords.size(); ++i) {
    const double x = static_cast<double>(coords[i].x());
    const double y = static_cast<double>(coords[i].y());
    const double z = static_cast<double>(coords[i].z());
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  b.x_min = xmin;
  b.x_max = xmax;
  b.y_min = ymin;
  b.y_max = ymax;
  return b;
}

SubCellRecord extractSubCellRecord(
    Eigen::Vector3f* pts_beg,
    Eigen::Vector3f* pts_end,
    double band,
    double sat_pts) {
  const std::size_t n = static_cast<std::size_t>(pts_end - pts_beg);
  if (n > 1u) {
    std::sort(pts_beg, pts_end,
              [](const Eigen::Vector3f& a, const Eigen::Vector3f& b) { return a.z() < b.z(); });
  }

  SubCellRecord rec;
  double cum_w = 0.0;
  double max_w = 0.0;
  double best_x = 0.0;
  double best_y = 0.0;

  std::size_t k = 0u;
  std::size_t j045 = 0u;
  std::size_t j350 = 0u;
  const double z_first = static_cast<double>(pts_beg[0].z());
  while (k < n) {
    const double z_base = static_cast<double>(pts_beg[k].z());
    if (rec.num_strata >= 4u && (z_base - z_first) > 6.0) {
      break;
    }
    // O(n_cell) monotone two-pointer counts in the 0.45 m surface slab and 3.5 m near-ground column
    // (prevents dense bottom-noise tails and <7% sub-surface glass reflections from saturating early
    // while leaving >3.5 m forest tree crowns completely excluded).
    if (j045 < k) j045 = k;
    while (j045 < n && static_cast<double>(pts_beg[j045].z()) - z_base <= 0.45) {
      ++j045;
    }
    if (j350 < j045) j350 = j045;
    while (j350 < n && static_cast<double>(pts_beg[j350].z()) - z_base <= 3.5) {
      ++j350;
    }
    const std::size_t slab_045 = j045 - k;
    const std::size_t slab_350 = j350 - k;
    const double adaptive_sat = std::max(
        {sat_pts, 0.15 * static_cast<double>(slab_045), 0.28 * static_cast<double>(slab_350)});

    double sx = 0.0, sy = 0.0, sz = 0.0;
    std::size_t cnt = 0u;
    while (k < n && static_cast<double>(pts_beg[k].z()) <= z_base + band) {
      const auto& p = pts_beg[k];
      sx += static_cast<double>(p.x());
      sy += static_cast<double>(p.y());
      sz += static_cast<double>(p.z());
      ++cnt;
      ++k;
    }
    if (cnt == 0u) break;
    const double inv_cnt = 1.0 / static_cast<double>(cnt);
    const double w = std::min(1.0, static_cast<double>(cnt) / adaptive_sat);
    SubCellStratum st;
    st.x = sx * inv_cnt;
    st.y = sy * inv_cnt;
    st.z = sz * inv_cnt;
    st.weight = static_cast<float>(w);

    if (rec.num_strata < 4u) {
      rec.strata[rec.num_strata++] = st;
    } else {
      // If all 4 slots hold weak sub-surface noise strata, replace the weakest slot when a
      // stronger real surface stratum appears within the near-ground column.
      std::uint8_t min_idx = 0u;
      for (std::uint8_t s_i = 1u; s_i < rec.num_strata; ++s_i) {
        if (rec.strata[s_i].weight < rec.strata[min_idx].weight) {
          min_idx = s_i;
        }
      }
      if (st.weight > rec.strata[min_idx].weight) {
        rec.strata[min_idx] = st;
      }
    }

    if (w >= max_w) {
      max_w = w;
      best_x = st.x;
      best_y = st.y;
    }
    cum_w += w;
    if (w >= 0.999 || cum_w >= 1.5) {
      break;
    }
  }

  rec.mean_x = best_x;
  rec.mean_y = best_y;
  rec.lift_weight = static_cast<float>(max_w);
  return rec;
}

// Builds the stratified sub-cell support grid at resolution subcell_h.
// When prior != nullptr, applies a scale-adaptive vertical capture corridor [z_prior - down, z_prior + up]
// so fine scale-space levels reject elevated canopies/roofs and extreme underground spikes upfront.
SubCellGrid buildSubCellGridFromCoords(
    const std::vector<Eigen::Vector3f>& coords,
    const CloudBounds2D& bounds,
    double subcell_h,
    const RisingPlaneOptions& opts,
    const RisingPlaneResult* prior,
    double corridor_up_m,
    double corridor_down_m) {
  SubCellGrid grid;
  if (coords.empty() || !std::isfinite(bounds.x_min) || !std::isfinite(bounds.y_min)) return grid;

  double h = std::isfinite(subcell_h) ? std::max(0.05, subcell_h) : 0.25;
  const double span_x = std::max(1e-3, bounds.x_max - bounds.x_min);
  const double span_y = std::max(1e-3, bounds.y_max - bounds.y_min);
  if (!std::isfinite(span_x) || !std::isfinite(span_y)) return grid;
  constexpr double kMaxCells = 12000000.0;
  if ((span_x / h + 1.0) * (span_y / h + 1.0) > kMaxCells) {
    // Scale-normalized Citardauq root of (span_x/h + 1)(span_y/h + 1) = kMaxCells so gw*gh <= kMaxCells
    // without intermediate overflow even for extreme 1D aspect ratios.
    const double s_max = std::max(span_x, span_y);
    const double rx = span_x / s_max;
    const double ry = span_y / s_max;
    const double a_q = rx * ry;
    const double b_q = rx + ry;
    const double t = (2.0 * (kMaxCells - 1.0)) /
                     (b_q + std::sqrt(b_q * b_q + 4.0 * a_q * (kMaxCells - 1.0)));
    h = std::max(h, s_max / t);
    while ((std::floor(span_x / h) + 1.0) * (std::floor(span_y / h) + 1.0) > kMaxCells) {
      h *= 1.0 + 1e-6;
    }
  }

  grid.x_min = bounds.x_min;
  grid.y_min = bounds.y_min;
  grid.x_max = bounds.x_max;
  grid.y_max = bounds.y_max;
  grid.h = h;
  grid.gw = std::max(1, static_cast<int>(std::floor(span_x / h)) + 1);
  grid.gh = std::max(1, static_cast<int>(std::floor(span_y / h)) + 1);

  const std::size_t total_cells = static_cast<std::size_t>(grid.gw) * static_cast<std::size_t>(grid.gh);
  const double inv_h = 1.0 / h;
  const double max_gx_d = static_cast<double>(grid.gw - 1);
  const double max_gy_d = static_cast<double>(grid.gh - 1);
  const std::size_t N = coords.size();
  const bool use_prior = (prior != nullptr && prior->valid_tiles > 0u);
  EvalTileTable prior_tab;
  if (use_prior) {
    prior_tab = EvalTileTable::build(*prior);
  }
  const bool has_prior_tab = use_prior && !prior_tab.empty();
  constexpr std::uint32_t kInvalidCell = std::numeric_limits<std::uint32_t>::max();
  // Keep vertical clustering tight enough to resolve slope accurately inside larger coarse voxels.
  const double raw_band = static_cast<double>(opts.subcell_cluster_band_m);
  const double band = std::isfinite(raw_band) ? std::max(0.02, raw_band) : 0.12;
  const double raw_sat = static_cast<double>(opts.subcell_sat_points);
  const double sat_pts = std::isfinite(raw_sat) ? std::max(1.0, raw_sat) : 12.0;

  // Parallel finite check + optional Z-only corridor gating + cell ID computation + parallel scatter.
  // Use uninitialized buffer so parallel first-touch avoids single-threaded page-fault memset.
  std::unique_ptr<std::uint32_t[]> pt_cid(new std::uint32_t[N]);
  std::size_t accepted = 0;
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  const bool parallel_scatter = (max_threads > 1 && N >= 32768u);

  grid.cell_point_counts.assign(total_cells, 0u);
  grid.cell_record_idx.assign(total_cells, -1);

  std::vector<std::uint32_t> offsets(total_cells + 1u, 0u);
  std::vector<std::uint32_t> occ_cells;
  std::unique_ptr<Eigen::Vector3f[]> bucketed_pts;

  if (parallel_scatter) {
    // Memory-bounded strip-direct parallel CSR scatter (<= 64 MiB per-thread histogram budget):
    //  - Uses cache-line-aligned odd-multiple stride (hist_stride) to prevent false sharing and
    //    power-of-2 L1/L2 cache set aliasing across threads.
    //  - For total_cells * n_th <= 16M (covering 4-scale MuCAR-3 ~567k cells and GOOSE ~900k cells),
    //    runs in a single pass with parallel first-touch histograms and zero double-scatter overhead.
    //  - For ultra-large grids up to kMaxCells (12M, e.g. 4-scale TUM2TWIN ~3.6M cells), splits into
    //    contiguous cell strips and compacts surviving indices for strips s >= 1 so rejected canopy
    //    points are never re-scanned, preserving exact 0..N-1 input order within every cell.
    constexpr std::size_t kMaxHistEntries = 16u * 1024u * 1024u;  // 64 MiB of uint32_t
    std::unique_ptr<std::uint32_t[]> th_counts;
    std::vector<std::size_t> th_accepted;
    std::size_t strip_cells = total_cells;
    std::size_t hist_stride = total_cells;
    std::size_t num_strips = 1u;

    // Single parallel region ensures actual team size (omp_get_num_threads()) is identical across
    // counting, prefix summation, and scattering — safe even under OMP_THREAD_LIMIT / OMP_DYNAMIC / nesting.
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      int n_th = 1;
      int tid = 0;
#ifdef _OPENMP
      n_th = omp_get_num_threads();
      tid = omp_get_thread_num();
#endif

#ifdef _OPENMP
#pragma omp single
#endif
      {
        const std::size_t per_th_budget = kMaxHistEntries / static_cast<std::size_t>(n_th);
        const std::size_t max_per_th = (per_th_budget > 32u) ? (per_th_budget - 32u) : 1u;
        strip_cells = std::min(total_cells, max_per_th);
        // Odd multiple of 16 uint32_t (64 B): cache-line aligned & free of power-of-2 set aliasing.
        hist_stride = ((strip_cells + 15u) & ~std::size_t{15u}) | std::size_t{16u};
        num_strips = (total_cells + strip_cells - 1u) / strip_cells;
        th_counts.reset(new std::uint32_t[static_cast<std::size_t>(n_th) * hist_stride]);
        th_accepted.assign(static_cast<std::size_t>(n_th), 0u);
      }

      const std::size_t chunk = (N + static_cast<std::size_t>(n_th) - 1u) / static_cast<std::size_t>(n_th);
      const std::size_t i_beg = std::min(N, static_cast<std::size_t>(tid) * chunk);
      const std::size_t i_end = std::min(N, i_beg + chunk);
      std::uint32_t* my_cnt = th_counts.get() + static_cast<std::size_t>(tid) * hist_stride;

      // Strip 0: fuse finite check + corridor gating + pt_cid computation + Strip 0 histogram.
      const std::size_t s0_len = std::min(total_cells, strip_cells);
      std::fill_n(my_cnt, s0_len, 0u);
      std::size_t local_acc = 0u;
      std::vector<std::size_t> rem_indices;
      if (num_strips == 1u) {
        for (std::size_t i = i_beg; i < i_end; ++i) {
          const double x = static_cast<double>(coords[i].x());
          const double y = static_cast<double>(coords[i].y());
          const double z = static_cast<double>(coords[i].z());
          if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            pt_cid[i] = kInvalidCell;
            continue;
          }
          if (has_prior_tab && prior_tab.rejectsCorridor(x, y, z, corridor_down_m, corridor_up_m)) {
            pt_cid[i] = kInvalidCell;
            continue;
          }
          const int gx = static_cast<int>(std::clamp((x - grid.x_min) * inv_h, 0.0, max_gx_d));
          const int gy = static_cast<int>(std::clamp((y - grid.y_min) * inv_h, 0.0, max_gy_d));
          const std::uint32_t cid = static_cast<std::uint32_t>(
              static_cast<std::size_t>(gy) * static_cast<std::size_t>(grid.gw) + static_cast<std::size_t>(gx));
          pt_cid[i] = cid;
          ++my_cnt[cid];
          ++local_acc;
        }
      } else {
        const std::uint32_t s0_lim = static_cast<std::uint32_t>(s0_len);
        rem_indices.reserve((i_end - i_beg) / 2u + 64u);
        for (std::size_t i = i_beg; i < i_end; ++i) {
          const double x = static_cast<double>(coords[i].x());
          const double y = static_cast<double>(coords[i].y());
          const double z = static_cast<double>(coords[i].z());
          if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            pt_cid[i] = kInvalidCell;
            continue;
          }
          if (has_prior_tab && prior_tab.rejectsCorridor(x, y, z, corridor_down_m, corridor_up_m)) {
            pt_cid[i] = kInvalidCell;
            continue;
          }
          const int gx = static_cast<int>(std::clamp((x - grid.x_min) * inv_h, 0.0, max_gx_d));
          const int gy = static_cast<int>(std::clamp((y - grid.y_min) * inv_h, 0.0, max_gy_d));
          const std::uint32_t cid = static_cast<std::uint32_t>(
              static_cast<std::size_t>(gy) * static_cast<std::size_t>(grid.gw) + static_cast<std::size_t>(gx));
          pt_cid[i] = cid;
          if (cid < s0_lim) {
            ++my_cnt[cid];
          } else {
            rem_indices.push_back(i);
          }
          ++local_acc;
        }
      }
      th_accepted[static_cast<std::size_t>(tid)] = local_acc;

#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static)
#endif
      for (std::size_t lc = 0; lc < s0_len; ++lc) {
        std::uint32_t sum = 0u;
        for (int th = 0; th < n_th; ++th) {
          std::uint32_t& slot = th_counts[static_cast<std::size_t>(th) * hist_stride + lc];
          const std::uint32_t cnt = slot;
          slot = sum;
          sum += cnt;
        }
        grid.cell_point_counts[lc] = sum;
      }

#ifdef _OPENMP
#pragma omp single
#endif
      {
        std::size_t tot = 0u;
        for (std::size_t a : th_accepted) tot += a;
        accepted = tot;
        if (accepted > 0u) {
          occ_cells.reserve(std::min<std::size_t>(total_cells, accepted));
          for (std::size_t lc = 0; lc < s0_len; ++lc) {
            const std::uint32_t cnt = grid.cell_point_counts[lc];
            offsets[lc + 1u] = offsets[lc] + cnt;
            if (cnt > 0u) {
              grid.cell_record_idx[lc] = static_cast<std::int32_t>(occ_cells.size());
              occ_cells.push_back(static_cast<std::uint32_t>(lc));
            }
          }
          bucketed_pts.reset(new Eigen::Vector3f[accepted]);
        }
      }

      if (accepted > 0u) {
        for (std::size_t lc = 0; lc < s0_len; ++lc) {
          my_cnt[lc] += offsets[lc];
        }
        if (num_strips == 1u) {
          for (std::size_t i = i_beg; i < i_end; ++i) {
            const std::uint32_t cid = pt_cid[i];
            if (cid != kInvalidCell) {
              bucketed_pts[my_cnt[cid]++] = coords[i];
            }
          }
        } else {
          const std::uint32_t s0_lim = static_cast<std::uint32_t>(s0_len);
          for (std::size_t i = i_beg; i < i_end; ++i) {
            const std::uint32_t cid = pt_cid[i];
            if (cid < s0_lim) {
              bucketed_pts[my_cnt[cid]++] = coords[i];
            }
          }

          // Remaining strips s = 1 .. num_strips - 1 (only scans compacted surviving indices!).
          for (std::size_t s = 1u; s < num_strips; ++s) {
            const std::size_t c_beg = s * strip_cells;
            const std::size_t m = std::min(strip_cells, total_cells - c_beg);
            const std::uint32_t cb32 = static_cast<std::uint32_t>(c_beg);
            const std::uint32_t m32 = static_cast<std::uint32_t>(m);

#ifdef _OPENMP
#pragma omp barrier
#endif
            std::fill_n(my_cnt, m, 0u);
            for (const std::size_t i : rem_indices) {
              const std::uint32_t rel = pt_cid[i] - cb32;
              if (rel < m32) ++my_cnt[rel];
            }

#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static)
#endif
            for (std::size_t lc = 0; lc < m; ++lc) {
              std::uint32_t sum = 0u;
              for (int th = 0; th < n_th; ++th) {
                std::uint32_t& slot = th_counts[static_cast<std::size_t>(th) * hist_stride + lc];
                const std::uint32_t cnt = slot;
                slot = sum;
                sum += cnt;
              }
              grid.cell_point_counts[c_beg + lc] = sum;
            }

#ifdef _OPENMP
#pragma omp single
#endif
            {
              for (std::size_t lc = 0; lc < m; ++lc) {
                const std::size_t c = c_beg + lc;
                const std::uint32_t cnt = grid.cell_point_counts[c];
                offsets[c + 1u] = offsets[c] + cnt;
                if (cnt > 0u) {
                  grid.cell_record_idx[c] = static_cast<std::int32_t>(occ_cells.size());
                  occ_cells.push_back(static_cast<std::uint32_t>(c));
                }
              }
            }

            for (std::size_t lc = 0; lc < m; ++lc) {
              my_cnt[lc] += offsets[c_beg + lc];
            }
            for (const std::size_t i : rem_indices) {
              const std::uint32_t rel = pt_cid[i] - cb32;
              if (rel < m32) {
                bucketed_pts[my_cnt[rel]++] = coords[i];
              }
            }
          }
        }
      }
    }

    grid.accepted_points = accepted;
    if (accepted == 0u) {
      return grid;
    }
    th_counts.reset();
    pt_cid.reset();
  } else {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : accepted) schedule(static)
#endif
    for (std::size_t i = 0; i < N; ++i) {
      const double x = static_cast<double>(coords[i].x());
      const double y = static_cast<double>(coords[i].y());
      const double z = static_cast<double>(coords[i].z());
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        pt_cid[i] = kInvalidCell;
        continue;
      }
      if (has_prior_tab && prior_tab.rejectsCorridor(x, y, z, corridor_down_m, corridor_up_m)) {
        pt_cid[i] = kInvalidCell;
        continue;
      }
      const int gx = static_cast<int>(std::clamp((x - grid.x_min) * inv_h, 0.0, max_gx_d));
      const int gy = static_cast<int>(std::clamp((y - grid.y_min) * inv_h, 0.0, max_gy_d));
      pt_cid[i] = static_cast<std::uint32_t>(
          static_cast<std::size_t>(gy) * static_cast<std::size_t>(grid.gw) + static_cast<std::size_t>(gx));
      ++accepted;
    }

    grid.accepted_points = accepted;
    if (accepted == 0u) {
      return grid;
    }

    for (std::size_t i = 0; i < N; ++i) {
      const std::uint32_t cid = pt_cid[i];
      if (cid != kInvalidCell) {
        ++grid.cell_point_counts[cid];
      }
    }

    occ_cells.reserve(std::min<std::size_t>(total_cells, accepted));
    for (std::size_t c = 0; c < total_cells; ++c) {
      const std::uint32_t cnt = grid.cell_point_counts[c];
      offsets[c + 1u] = offsets[c] + cnt;
      if (cnt > 0u) {
        grid.cell_record_idx[c] = static_cast<std::int32_t>(occ_cells.size());
        occ_cells.push_back(static_cast<std::uint32_t>(c));
      }
    }

    bucketed_pts.reset(new Eigen::Vector3f[accepted]);
    std::vector<std::uint32_t> cursor = offsets;
    for (std::size_t i = 0; i < N; ++i) {
      const std::uint32_t cid = pt_cid[i];
      if (cid != kInvalidCell) {
        bucketed_pts[cursor[cid]++] = coords[i];
      }
    }
    pt_cid.reset();
    cursor.clear();
    cursor.shrink_to_fit();
  }

  grid.cells.resize(occ_cells.size());

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
  for (std::size_t k = 0; k < occ_cells.size(); ++k) {
    const std::size_t c = static_cast<std::size_t>(occ_cells[k]);
    const std::uint32_t beg = offsets[c];
    const std::uint32_t end = offsets[c + 1u];
    grid.cells[k] =
        extractSubCellRecord(bucketed_pts.get() + beg, bucketed_pts.get() + end, band, sat_pts);
  }

  return grid;
}

// Solves one level of the scale-space pyramid at tile size L_level.
RisingPlaneResult solveScaleLevel(
    const SubCellGrid& grid,
    const CloudBounds2D& bounds,
    double L_level,
    const RisingPlaneOptions& opts,
    const RisingPlaneResult* prior,
    double corridor_up_m) {
  RisingPlaneResult res;
  res.options = opts;
  if (grid.cells.empty()) return res;

  double L = std::isfinite(L_level) ? std::max(1.0, L_level) : 4.0;
  const double raw_ov = static_cast<double>(opts.overlap_ratio);
  const double ov = std::isfinite(raw_ov) ? std::clamp(raw_ov, 0.0, 0.75) : 0.50;
  double stride = std::max(0.25, L * (1.0 - ov));

  const double span_x = std::max(0.0, bounds.x_max - bounds.x_min);
  const double span_y = std::max(0.0, bounds.y_max - bounds.y_min);
  if (!std::isfinite(span_x) || !std::isfinite(span_y)) return res;

  // Cap tile grid to kMaxTiles before int cast so extreme 1D spans (e.g. 1e9 x 1.0) never overflow int or OOM.
  constexpr double kMaxTiles = 1000000.0;
  auto calcTiles = [&](double len_m, double st_m) -> std::pair<double, double> {
    const double p = 0.25 * len_m;
    const double nx_d = std::ceil(std::max(0.0, (span_x + 2.0 * p) - len_m) / st_m) + 1.0;
    const double ny_d = std::ceil(std::max(0.0, (span_y + 2.0 * p) - len_m) / st_m) + 1.0;
    return {nx_d, ny_d};
  };
  auto [nx_d, ny_d] = calcTiles(L, stride);
  if (!(nx_d >= 1.0 && ny_d >= 1.0 && nx_d * ny_d <= kMaxTiles)) {
    const double s_max = std::max({span_x, span_y, 1.0});
    const double rx = span_x / s_max;
    const double ry = span_y / s_max;
    const double a_q = rx * ry;
    const double b_q = rx + ry;
    const double t = (2.0 * (kMaxTiles - 1.0)) /
                     (b_q + std::sqrt(b_q * b_q + 4.0 * a_q * (kMaxTiles - 1.0)));
    const double min_stride = s_max / std::max(1.0, t);
    stride = std::max(stride, min_stride);
    L = std::max(L, stride / std::max(0.25, 1.0 - ov));
    std::tie(nx_d, ny_d) = calcTiles(L, stride);
    while (nx_d * ny_d > kMaxTiles) {
      stride *= 1.0 + 1e-4;
      L = std::max(L, stride / std::max(0.25, 1.0 - ov));
      std::tie(nx_d, ny_d) = calcTiles(L, stride);
    }
  }
  const double half_L = 0.5 * L;
  const int nx = std::max(1, static_cast<int>(nx_d));
  const int ny = std::max(1, static_cast<int>(ny_d));

  const double covered_x = L + static_cast<double>(nx - 1) * stride;
  const double covered_y = L + static_cast<double>(ny - 1) * stride;
  res.grid_x0 = 0.5 * (bounds.x_min + bounds.x_max) - 0.5 * covered_x;
  res.grid_y0 = 0.5 * (bounds.y_min + bounds.y_max) - 0.5 * covered_y;
  res.tile_size_m = L;
  res.stride_m = stride;
  res.tiles_x = nx;
  res.tiles_y = ny;
  res.tiles.resize(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny));

  const double inv_h = 1.0 / grid.h;
  const double raw_slope_deg = static_cast<double>(opts.max_slope_deg);
  const double max_tan =
      std::tan((std::isfinite(raw_slope_deg) ? std::clamp(raw_slope_deg, 2.0, 75.0) : 30.0) * kPi / 180.0);
  const int total_tiles = nx * ny;

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<RisingActiveCell> active_cells;
    std::vector<RisingSupportContact> contacts;
    RisingTileScratch tile_scratch;
    active_cells.reserve(256);
    contacts.reserve(384);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
    for (int tid = 0; tid < total_tiles; ++tid) {
      const int ty = tid / nx;
      const int tx = tid % nx;
      const double cx = res.grid_x0 + half_L + static_cast<double>(tx) * stride;
      const double cy = res.grid_y0 + half_L + static_cast<double>(ty) * stride;
      const double x0 = cx - half_L;
      const double x1 = cx + half_L;
      const double y0 = cy - half_L;
      const double y1 = cy + half_L;

      const double max_gx_d = static_cast<double>(grid.gw - 1);
      const double max_gy_d = static_cast<double>(grid.gh - 1);
      const int gx0 = static_cast<int>(std::clamp(std::floor((x0 - grid.x_min) * inv_h), 0.0, max_gx_d));
      const int gx1 = static_cast<int>(std::clamp(std::floor((x1 - grid.x_min) * inv_h), 0.0, max_gx_d));
      const int gy0 = static_cast<int>(std::clamp(std::floor((y0 - grid.y_min) * inv_h), 0.0, max_gy_d));
      const int gy1 = static_cast<int>(std::clamp(std::floor((y1 - grid.y_min) * inv_h), 0.0, max_gy_d));

      active_cells.clear();
      contacts.clear();
      float ax0 = std::numeric_limits<float>::infinity();
      float ax1 = -std::numeric_limits<float>::infinity();
      float ay0 = std::numeric_limits<float>::infinity();
      float ay1 = -std::numeric_limits<float>::infinity();

      for (int gy = gy0; gy <= gy1; ++gy) {
        const std::size_t row = static_cast<std::size_t>(gy) * static_cast<std::size_t>(grid.gw);
        for (int gx = gx0; gx <= gx1; ++gx) {
          const std::int32_t ridx = grid.cell_record_idx[row + static_cast<std::size_t>(gx)];
          if (ridx < 0) continue;
          const auto& sc = grid.cells[static_cast<std::size_t>(ridx)];
          if (sc.num_strata == 0u || sc.lift_weight <= 0.0f) continue;
          if (sc.mean_x < x0 || sc.mean_x > x1 || sc.mean_y < y0 || sc.mean_y > y1) continue;

          const std::uint32_t local_cid = static_cast<std::uint32_t>(active_cells.size());
          active_cells.push_back(RisingActiveCell{sc.mean_x, sc.mean_y, static_cast<double>(sc.lift_weight)});

          ax0 = std::min(ax0, static_cast<float>(sc.mean_x));
          ax1 = std::max(ax1, static_cast<float>(sc.mean_x));
          ay0 = std::min(ay0, static_cast<float>(sc.mean_y));
          ay1 = std::max(ay1, static_cast<float>(sc.mean_y));

          for (std::uint8_t s = 0; s < sc.num_strata; ++s) {
            const auto& st = sc.strata[s];
            contacts.push_back(RisingSupportContact{
                st.x, st.y, st.z, static_cast<double>(st.weight), local_cid});
          }
        }
      }

      // Query coarse scale-space prior at this tile's center.
      bool has_prior = false;
      double z_prior = 0.0;
      double a_prior = 0.0;
      double b_prior = 0.0;
      if (prior != nullptr) {
        Eigen::Vector3d n_prior(0.0, 0.0, 1.0);
        if (prior->evaluateGround(cx, cy, z_prior, n_prior) && n_prior.z() > 0.15) {
          has_prior = true;
          a_prior = -n_prior.x() / n_prior.z();
          b_prior = -n_prior.y() / n_prior.z();
          clampSlopeDisk(a_prior, b_prior, max_tan);
        }
      }

      RisingTilePlane tp = solveSingleRisingTileWithScratch(
          cx, cy, half_L, active_cells, contacts, opts,
          has_prior, z_prior, a_prior, b_prior, tile_scratch);
      tp.tx = tx;
      tp.ty = ty;

      // Scale-space fallback: if this fine tile landed completely inside an opaque bush,
      // vehicle, or building footprint (too few ground hits inside the coarse corridor, or
      // weakly supported upward climb), inherit the coarse ground surface seamlessly.
      const bool weak_upward_climb =
          has_prior && tp.valid &&
          (tp.c - z_prior > 0.65 * corridor_up_m) &&
          (tp.support_ratio < 0.45f);

      // Clean non-allocating check: inherit coarse prior whenever any point existed in the coarse tile
      // (we check via active_cells non-empty OR center + 4 surrounding points covered by valid prior).
      if ((!tp.valid || weak_upward_climb) && has_prior) {
        bool coarse_has_local_support = !active_cells.empty();
        if (!coarse_has_local_support) {
          double z_tmp = 0.0;
          int corner_hits = 0;
          const double r = 0.4 * half_L;
          if (evaluateGroundZOnly(*prior, cx - r, cy - r, z_tmp)) ++corner_hits;
          if (evaluateGroundZOnly(*prior, cx + r, cy - r, z_tmp)) ++corner_hits;
          if (evaluateGroundZOnly(*prior, cx + r, cy + r, z_tmp)) ++corner_hits;
          if (evaluateGroundZOnly(*prior, cx - r, cy + r, z_tmp)) ++corner_hits;
          coarse_has_local_support = (corner_hits == 4);
        }
        if (coarse_has_local_support) {
          tp.valid = true;
          tp.was_bridged = true;
          tp.a = a_prior;
          tp.b = b_prior;
          tp.c = z_prior;
          tp.slope_deg = static_cast<float>(std::atan(std::hypot(a_prior, b_prior)) * 180.0 / kPi);
        }
      }

      if (tp.valid) {
        if (ax1 > ax0 && ay1 > ay0) {
          tp.active_xmin = std::max(static_cast<float>(x0), ax0 - 0.5f * static_cast<float>(grid.h));
          tp.active_xmax = std::min(static_cast<float>(x1), ax1 + 0.5f * static_cast<float>(grid.h));
          tp.active_ymin = std::max(static_cast<float>(y0), ay0 - 0.5f * static_cast<float>(grid.h));
          tp.active_ymax = std::min(static_cast<float>(y1), ay1 + 0.5f * static_cast<float>(grid.h));
        } else {
          tp.active_xmin = static_cast<float>(x0);
          tp.active_xmax = static_cast<float>(x1);
          tp.active_ymin = static_cast<float>(y0);
          tp.active_ymax = static_cast<float>(y1);
        }
      }
      res.tiles[static_cast<std::size_t>(tid)] = tp;
    }
  }

  // Optional elevated-tile bridging pass using two mathematically guaranteed phases:
  //   Phase A: Topological connected-component roof/canopy island detection processed top-down
  //            from highest to lowest elevation. Partitioning the tile grid into smoothly
  //            connected surface sheets prevents a localized sunken stairwell/pit from ever
  //            flooding outward across an adjacent flat city street (eliminates bootstrap percolation).
  //   Phase B: Solve the discrete 9-point Laplace (harmonic membrane) equation nabla^2 c = 0 on all
  //            bridged interior tiles with non-bridged reliable ground tiles as Dirichlet boundary
  //            conditions. By the discrete Maximum Principle, bridged planes under building roofs
  //            stay strictly between surrounding street elevations and can never curl downward.
  if (opts.bridge_elevated_tiles && opts.tile_relax_iters > 0 && nx * ny > 1) {
    const double max_jump = std::max(0.20, static_cast<double>(opts.max_tile_jump_m));
    const double max_center_step = max_jump + stride * max_tan;
    constexpr int kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
    constexpr int kDy[8] = {0, 0, -1, 1, -1, -1, 1, 1};
    constexpr double kDw[8] = {1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25};

    auto isReliableSurface = [&](const RisingTilePlane& t) -> bool {
      return t.valid && !t.was_bridged &&
             (t.slope_deg < opts.max_slope_deg - 2.0f) &&
             (t.support_ratio >= 0.25f);
    };

    // Phase A: Partition valid non-bridged tiles into smoothly connected 4-neighbor components.
    std::vector<int> comp_id(static_cast<std::size_t>(total_tiles), -1);
    struct SurfaceComp {
      std::vector<int> tiles;
      double mean_c = 0.0;
      bool touches_border = false;
      bool reliable = false;
      bool bridged = false;
    };
    std::vector<SurfaceComp> comps;
    std::vector<int> bfs_q;
    bfs_q.reserve(256);

    int total_non_bridged_valid = 0;
    for (int tid = 0; tid < total_tiles; ++tid) {
      const auto& t0 = res.tiles[static_cast<std::size_t>(tid)];
      if (!t0.valid || t0.was_bridged) continue;
      ++total_non_bridged_valid;
      if (comp_id[static_cast<std::size_t>(tid)] >= 0) continue;

      const int cid = static_cast<int>(comps.size());
      SurfaceComp sc;
      sc.reliable = isReliableSurface(t0);
      double c_acc = 0.0;

      if (!sc.reliable) {
        // Keep slope-clamped / weakly-supported wall-straddling tiles as isolated 1-tile nodes so
        // they can never weld an elevated building roof component to the street component.
        comp_id[static_cast<std::size_t>(tid)] = cid;
        sc.tiles.push_back(tid);
        c_acc = t0.c;
        const int tx0 = tid % nx;
        const int ty0 = tid / nx;
        sc.touches_border = (tx0 == 0 || tx0 == nx - 1 || ty0 == 0 || ty0 == ny - 1);
      } else {
        bfs_q.clear();
        bfs_q.push_back(tid);
        comp_id[static_cast<std::size_t>(tid)] = cid;
        for (std::size_t qh = 0; qh < bfs_q.size(); ++qh) {
          const int u = bfs_q[qh];
          const auto& tu = res.tiles[static_cast<std::size_t>(u)];
          sc.tiles.push_back(u);
          c_acc += tu.c;
          const int ux = u % nx;
          const int uy = u / nx;
          if (ux == 0 || ux == nx - 1 || uy == 0 || uy == ny - 1) {
            sc.touches_border = true;
          }
          for (int k = 0; k < 4; ++k) {
            const int vx = ux + kDx[k];
            const int vy = uy + kDy[k];
            if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
            const int v = vy * nx + vx;
            const auto& tv = res.tiles[static_cast<std::size_t>(v)];
            if (!tv.valid) {
              sc.touches_border = true;
              continue;
            }
            if (comp_id[static_cast<std::size_t>(v)] >= 0 || !isReliableSurface(tv)) continue;
            const double mx = 0.5 * (tu.cx + tv.cx);
            const double my = 0.5 * (tu.cy + tv.cy);
            const double dz_mid = std::abs(tu.evalZ(mx, my) - tv.evalZ(mx, my));
            const double dz_c = std::abs(tu.c - tv.c);
            if (dz_mid <= max_jump && dz_c <= max_center_step) {
              comp_id[static_cast<std::size_t>(v)] = cid;
              bfs_q.push_back(v);
            }
          }
        }
      }
      sc.mean_c = c_acc / static_cast<double>(std::max<std::size_t>(1u, sc.tiles.size()));
      comps.push_back(std::move(sc));
    }

    // Process components top-down from highest mean elevation to lowest (peels stepped multi-story roofs).
    std::vector<int> order(comps.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return comps[static_cast<std::size_t>(a)].mean_c > comps[static_cast<std::size_t>(b)].mean_c;
    });

    std::vector<int> lower_comp_ids;
    lower_comp_ids.reserve(16);
    for (int pass = 0; pass < 2; ++pass) {
      bool any_marked = false;
      for (int cid : order) {
        auto& sc = comps[static_cast<std::size_t>(cid)];
        if (sc.bridged) continue;
        const int comp_sz = static_cast<int>(sc.tiles.size());
        if (comp_sz > static_cast<int>(0.45 * static_cast<double>(std::max(1, total_non_bridged_valid)))) {
          continue;
        }

        int lower_edges = 0;
        int same_or_higher_reliable_edges = 0;
        int lower_sides_mask = 0;
        double sum_dz_lower = 0.0;
        double sum_nb_c = 0.0;
        lower_comp_ids.clear();

        for (int u : sc.tiles) {
          const auto& tu = res.tiles[static_cast<std::size_t>(u)];
          const int ux = u % nx;
          const int uy = u / nx;
          for (int k = 0; k < 4; ++k) {
            const int vx = ux + kDx[k];
            const int vy = uy + kDy[k];
            if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
            const int v = vy * nx + vx;
            const auto& tv = res.tiles[static_cast<std::size_t>(v)];
            if (!tv.valid || tv.was_bridged) continue;
            const int ncid = comp_id[static_cast<std::size_t>(v)];
            if (ncid < 0 || ncid == cid || comps[static_cast<std::size_t>(ncid)].bridged) continue;

            const bool nb_rel = comps[static_cast<std::size_t>(ncid)].reliable;
            const double mx = 0.5 * (tu.cx + tv.cx);
            const double my = 0.5 * (tu.cy + tv.cy);
            const double dz_mid = tu.evalZ(mx, my) - tv.evalZ(mx, my);
            const double dz_c = tu.c - tv.c;

            if (nb_rel && dz_mid > max_jump && dz_c > 0.35 * max_jump) {
              ++lower_edges;
              lower_sides_mask |= (1 << k);
              sum_dz_lower += dz_c;
              sum_nb_c += tv.c;
              if (std::find(lower_comp_ids.begin(), lower_comp_ids.end(), ncid) == lower_comp_ids.end()) {
                lower_comp_ids.push_back(ncid);
              }
            } else if (nb_rel) {
              ++same_or_higher_reliable_edges;
            }
          }
        }

        if (lower_edges == 0) continue;
        // Majority (>= 67%) of remaining reliable external perimeter edges must step strictly downward.
        if (lower_edges < 2 * same_or_higher_reliable_edges) continue;

        int lower_donor_tiles = 0;
        for (int ncid : lower_comp_ids) {
          lower_donor_tiles += static_cast<int>(comps[static_cast<std::size_t>(ncid)].tiles.size());
        }
        // Pit-immunity guard: surrounding lower ground sheet must strictly dominate this island in area.
        const bool donor_dominates = sc.touches_border
                                         ? (lower_donor_tiles > comp_sz)
                                         : (lower_donor_tiles >= comp_sz);
        if (!donor_dominates) continue;

        int distinct_sides = 0;
        for (int b = 0; b < 4; ++b) {
          if (lower_sides_mask & (1 << b)) ++distinct_sides;
        }
        const double mean_dz = sum_dz_lower / static_cast<double>(lower_edges);
        if (sc.touches_border && distinct_sides < 2 && mean_dz <= 2.0) {
          // Do not bridge a large single-sided border terrain terrace / cliff plateau.
          continue;
        }

        const double init_c = sum_nb_c / static_cast<double>(lower_edges);
        sc.bridged = true;
        any_marked = true;
        for (int u : sc.tiles) {
          auto& dst = res.tiles[static_cast<std::size_t>(u)];
          dst.c = init_c;
          dst.a = 0.0;
          dst.b = 0.0;
          dst.slope_deg = 0.0f;
          dst.was_bridged = true;
        }
      }
      if (!any_marked) break;
    }

    // Phase B: Solve discrete harmonic membrane nabla^2 c = 0 on all bridged tiles (Gauss-Seidel).
    // Non-bridged reliable ground tiles remain fixed as Dirichlet boundary conditions, guaranteeing
    // min(boundary) <= c_interior <= max(boundary) at every single iteration (discrete Maximum Principle).
    bool any_bridged = false;
    for (const auto& t : res.tiles) {
      if (t.valid && t.was_bridged) {
        any_bridged = true;
        break;
      }
    }
    if (any_bridged) {
      constexpr int kHarmonicSweeps = 64;
      for (int sw = 0; sw < kHarmonicSweeps; ++sw) {
        double max_delta = 0.0;
        for (int ty = 0; ty < ny; ++ty) {
          for (int tx = 0; tx < nx; ++tx) {
            auto& cur = res.tiles[static_cast<std::size_t>(ty) * nx + tx];
            if (!cur.valid || !cur.was_bridged) continue;

            double w_sum = 0.0;
            double c_sum = 0.0;
            double w_fb = 0.0;
            double c_fb = 0.0;
            for (int k = 0; k < 8; ++k) {
              const int ntx = tx + kDx[k];
              const int nty = ty + kDy[k];
              if (ntx < 0 || ntx >= nx || nty < 0 || nty >= ny) continue;
              const auto& nb = res.tiles[static_cast<std::size_t>(nty) * nx + ntx];
              if (!nb.valid) continue;
              const double wt = kDw[k];
              w_fb += wt;
              c_fb += wt * nb.c;
              if (!nb.was_bridged && !isReliableSurface(nb)) continue;
              w_sum += wt;
              c_sum += wt * nb.c;
            }
            if (w_sum <= 0.0) {
              w_sum = w_fb;
              c_sum = c_fb;
            }
            if (w_sum > 0.0) {
              const double next_c = c_sum / w_sum;
              max_delta = std::max(max_delta, std::abs(next_c - cur.c));
              cur.c = next_c;
            }
          }
        }
        if (max_delta < 1e-4) break;
      }

      // Compute smooth, curl-free local slopes (a, b) on bridged tiles via finite differences of c.
      const double inv_stride = 1.0 / stride;
      for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
          auto& cur = res.tiles[static_cast<std::size_t>(ty) * nx + tx];
          if (!cur.valid || !cur.was_bridged) continue;

          auto validGradNb = [&](int gx, int gy) -> bool {
            if (gx < 0 || gx >= nx || gy < 0 || gy >= ny) return false;
            const auto& nb = res.tiles[static_cast<std::size_t>(gy) * nx + gx];
            return nb.valid && (nb.was_bridged || isReliableSurface(nb));
          };

          const bool has_l = validGradNb(tx - 1, ty);
          const bool has_r = validGradNb(tx + 1, ty);
          const bool has_d = validGradNb(tx, ty - 1);
          const bool has_u = validGradNb(tx, ty + 1);

          double ax = 0.0;
          if (has_l && has_r) {
            ax = 0.5 * (res.tiles[static_cast<std::size_t>(ty) * nx + (tx + 1)].c -
                        res.tiles[static_cast<std::size_t>(ty) * nx + (tx - 1)].c) * inv_stride;
          } else if (has_r) {
            ax = (res.tiles[static_cast<std::size_t>(ty) * nx + (tx + 1)].c - cur.c) * inv_stride;
          } else if (has_l) {
            ax = (cur.c - res.tiles[static_cast<std::size_t>(ty) * nx + (tx - 1)].c) * inv_stride;
          }

          double by = 0.0;
          if (has_d && has_u) {
            by = 0.5 * (res.tiles[static_cast<std::size_t>(ty + 1) * nx + tx].c -
                        res.tiles[static_cast<std::size_t>(ty - 1) * nx + tx].c) * inv_stride;
          } else if (has_u) {
            by = (res.tiles[static_cast<std::size_t>(ty + 1) * nx + tx].c - cur.c) * inv_stride;
          } else if (has_d) {
            by = (cur.c - res.tiles[static_cast<std::size_t>(ty - 1) * nx + tx].c) * inv_stride;
          }

          clampSlopeDisk(ax, by, max_tan);
          cur.a = ax;
          cur.b = by;
          cur.slope_deg = static_cast<float>(std::atan(std::hypot(ax, by)) * 180.0 / kPi);
        }
      }
    }
  }

  for (const auto& t : res.tiles) {
    if (!t.valid) continue;
    ++res.valid_tiles;
    if (t.was_bridged) ++res.bridged_tiles;
  }

  return res;
}

// Final unvoxelized O(N) area-balanced raw-point polish on the finest tile planes.
// When opts.recenter_ground_mode is enabled:
//   Pass 1 builds a 1D area-balanced vertical residual histogram per tile to locate the lowest
//          dominant ground mode and its uncontaminated lower noise half-width, preventing both
//          min-z downward bias on thick/smeared roads and upward climb into vegetation/curbs.
//   Pass 2 fits an area-balanced Huber-IRLS plane over the symmetric ground lobe (with anisotropic
//          narrow-strip damping so wall-edge tiles cannot curl downward).
//   Pass 3 measures each tile's local ground-slab noise std (ground_sigma_m) and 90th-percentile
//          upper noise extent (ground_upper_90_m), then harmonically refreshes bridged tiles.
void runRawPointTilePolish(
    const std::vector<Eigen::Vector3f>& coords,
    const SubCellGrid& fine_grid,
    RisingPlaneResult& fine_res,
    const RisingPlaneOptions& opts) {
  if (coords.empty() || fine_res.tiles.empty() || fine_grid.cell_point_counts.empty()) return;

  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t n_tiles = fine_res.tiles.size();

  const double band_up = std::max(0.05, static_cast<double>(opts.raw_polish_band_m));
  const double band_dn = std::max(0.05, static_cast<double>(opts.below_ground_tol_m));
  const double max_shift = opts.recenter_ground_mode
                               ? std::max(band_up, static_cast<double>(opts.max_recenter_shift_m))
                               : band_up;
  const double inv_h = 1.0 / fine_grid.h;
  const double inv_stride = 1.0 / fine_res.stride_m;
  const double L = fine_res.tile_size_m;
  const double gx0_tile = fine_res.grid_x0;
  const double gy0_tile = fine_res.grid_y0;
  const int nx = fine_res.tiles_x;
  const int ny = fine_res.tiles_y;
  const double max_tan = std::tan(std::clamp(static_cast<double>(opts.max_slope_deg), 2.0, 75.0) * kPi / 180.0);

  // Per-tile capture bounds and Huber center determined from Pass 1 (or fixed defaults if recentering is off).
  std::vector<float> tile_r_lo(n_tiles, static_cast<float>(-band_dn));
  std::vector<float> tile_r_hi(n_tiles, static_cast<float>(band_up));
  std::vector<float> tile_r_peak(n_tiles, 0.0f);
  std::vector<float> tile_half_w(n_tiles, static_cast<float>(0.5 * band_up));

  const double outer_lo = opts.recenter_ground_mode ? -0.45 : -band_dn;
  const double outer_hi = opts.recenter_ground_mode ? (max_shift + 0.50) : band_up;

  struct NearCandidate {
    std::uint32_t idx;
    float w_area;
  };
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  std::vector<std::vector<NearCandidate>> th_near;
  const EvalTileTable fine_tab = EvalTileTable::build(fine_res);
  if (fine_tab.empty()) return;

  // Pass 1: Valley-guarded 1D vertical residual histogram per non-bridged tile.
  // Evaluates covering tiles ONCE per point (fusing blended zg evaluation and per-tile residual
  // histogramming), and records near-ground candidate points for Pass 2.
  if (opts.recenter_ground_mode) {
    constexpr int kHistBins = 24;
    constexpr double kHistMin = -0.30;
    constexpr double kBinW = 0.05;  // [-0.30, +0.90) m in 5 cm bins
    constexpr double kInvBinW = 1.0 / kBinW;
    constexpr double kHistMax = kHistMin + kHistBins * kBinW;
    const double gate_lo = std::min(kHistMin - 0.10, outer_lo);
    const double gate_hi = std::max(kHistMax + 0.10, outer_hi);

    std::vector<std::vector<std::array<float, kHistBins>>> th_hist(
        static_cast<std::size_t>(max_threads));
    th_near.resize(static_cast<std::size_t>(max_threads));

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      int n_th = 1;
      int tid_th = 0;
#ifdef _OPENMP
      n_th = omp_get_num_threads();
      tid_th = omp_get_thread_num();
#endif
      auto& local_hist = th_hist[static_cast<std::size_t>(tid_th)];
      local_hist.resize(n_tiles);
      for (auto& h : local_hist) h.fill(0.0f);
      auto& local_near = th_near[static_cast<std::size_t>(tid_th)];
      local_near.reserve(coords.size() / static_cast<std::size_t>(std::max(1, n_th) * 2) + 256u);

      struct CandHist {
        double z;
        double ux;
        double uy;
        double q;
        std::size_t tid;
        std::uint8_t reliable;
        std::uint8_t strict_nb;
      };

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t i = 0; i < coords.size(); ++i) {
        const double x = static_cast<double>(coords[i].x());
        const double y = static_cast<double>(coords[i].y());
        const double z = static_cast<double>(coords[i].z());
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

        int tx_min, tx_max, ty_min, ty_max;
        if (!computeTileRange(x, y, gx0_tile, gy0_tile, L, inv_stride,
                              nx, ny, tx_min, tx_max, ty_min, ty_max)) {
          continue;
        }

        CandHist cands[25];
        int n_cands = 0;
        double z_min_reliable = std::numeric_limits<double>::infinity();
        double z_min_any = std::numeric_limits<double>::infinity();
        double z_max_any = -std::numeric_limits<double>::infinity();

        for (int ty = ty_min; ty <= ty_max; ++ty) {
          const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(nx);
          for (int tx = tx_min; tx <= tx_max; ++tx) {
            const std::size_t tid = row_off + static_cast<std::size_t>(tx);
            const auto& et = fine_tab.tiles[tid];
            if (!et.valid) continue;
            const double dx = std::abs(x - et.cx);
            const double dy = std::abs(y - et.cy);
            const double ux = 1.0 - dx * fine_tab.inv_half_L;
            const double uy = 1.0 - dy * fine_tab.inv_half_L;
            if (ux < -1e-6 || uy < -1e-6) continue;

            const double z_val = et.c + et.a * (x - et.cx) + et.b * (y - et.cy);
            if (n_cands < 25) {
              const bool strict_nb =
                  (!et.bridged && dx <= fine_tab.half_L && dy <= fine_tab.half_L);
              cands[n_cands++] = CandHist{z_val, ux, uy, et.q, tid, et.reliable,
                                          strict_nb ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u)};
              if (z_val < z_min_any) z_min_any = z_val;
              if (z_val > z_max_any) z_max_any = z_val;
              if (et.reliable && z_val < z_min_reliable) z_min_reliable = z_val;
            }
          }
        }
        if (n_cands == 0) continue;

        // Exact convex-hull fast-reject skips smoothstep01 + fastExpNeg for canopy/roof points
        // strictly outside [gate_lo, gate_hi] of all covering tiles (0.00% deviation).
        if (z < z_min_any + gate_lo - 1e-9 || z > z_max_any + gate_hi + 1e-9) continue;

        double zg = 0.0;
        if (n_cands == 1) {
          zg = cands[0].z;
        } else {
          const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
          double w_tot = 0.0;
          double z_acc = 0.0;
          for (int k = 0; k < n_cands; ++k) {
            const auto& c = cands[k];
            const double dzc = c.z - z_ref;
            const double dz_pen = (dzc >= 0.0) ? dzc : (c.reliable ? 0.0 : -dzc);
            double w_cons = 1.0;
            if (dz_pen > 0.0) {
              const double arg = dz_pen * dz_pen * fine_tab.inv_2sig2;
              if (arg > 36.0) continue;
              w_cons = fastExpNeg(arg);
            }
            const double ws = std::max(1e-5, smoothstep01(c.ux) * smoothstep01(c.uy));
            const double wk = (ws * c.q) * w_cons;
            w_tot += wk;
            z_acc += wk * c.z;
          }
          if (w_tot <= 1e-12) continue;
          zg = z_acc / w_tot;
        }

        const double dz = z - zg;
        if (dz < gate_lo || dz > gate_hi) continue;

        const double max_fgx = static_cast<double>(fine_grid.gw - 1);
        const double max_fgy = static_cast<double>(fine_grid.gh - 1);
        const int cx_cell = static_cast<int>(std::clamp((x - fine_grid.x_min) * inv_h, 0.0, max_fgx));
        const int cy_cell = static_cast<int>(std::clamp((y - fine_grid.y_min) * inv_h, 0.0, max_fgy));
        const std::uint32_t cell_n = fine_grid.cell_point_counts[
            static_cast<std::size_t>(cy_cell) * static_cast<std::size_t>(fine_grid.gw) +
            static_cast<std::size_t>(cx_cell)];
        const float w = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, cell_n));

        if (dz >= outer_lo && dz <= outer_hi) {
          local_near.push_back(NearCandidate{static_cast<std::uint32_t>(i), w});
        }
        if (dz < kHistMin - 0.10 || dz > kHistMax + 0.10) continue;

        for (int k = 0; k < n_cands; ++k) {
          const auto& c = cands[k];
          if (!c.strict_nb) continue;
          const double r_loc = z - c.z;
          if (r_loc < kHistMin || r_loc >= kHistMax) continue;
          const int b = std::clamp(static_cast<int>((r_loc - kHistMin) * kInvBinW), 0, kHistBins - 1);
          local_hist[c.tid][static_cast<std::size_t>(b)] += w;
        }
      }
    }

    // Parallel per-tile histogram merge + lowest dominant ground mode & valley extraction.
    const int peak_max_bin = static_cast<int>(std::clamp(
        std::floor((max_shift - kHistMin) * kInvBinW), 7.0, static_cast<double>(kHistBins - 3)));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t tid = 0; tid < n_tiles; ++tid) {
      const auto& tile = fine_res.tiles[tid];
      if (!tile.valid || tile.was_bridged) continue;

      std::array<float, kHistBins> raw{};
      raw.fill(0.0f);
      for (int th = 0; th < max_threads; ++th) {
        if (th_hist[static_cast<std::size_t>(th)].empty()) continue;
        const auto& lh = th_hist[static_cast<std::size_t>(th)][tid];
        for (int b = 0; b < kHistBins; ++b) {
          raw[static_cast<std::size_t>(b)] += lh[static_cast<std::size_t>(b)];
        }
      }

      std::array<double, kHistBins> hs{};
      for (int b = 0; b < kHistBins; ++b) {
        const double l = (b > 0) ? raw[static_cast<std::size_t>(b - 1)] : 0.0;
        const double m = raw[static_cast<std::size_t>(b)];
        const double r = (b + 1 < kHistBins) ? raw[static_cast<std::size_t>(b + 1)] : 0.0;
        hs[static_cast<std::size_t>(b)] = 0.20 * l + 0.60 * m + 0.20 * r;
      }

      double max_w = 0.0;
      int argmax_b = 6;
      for (int b = 1; b <= peak_max_bin; ++b) {
        if (hs[static_cast<std::size_t>(b)] > max_w) {
          max_w = hs[static_cast<std::size_t>(b)];
          argmax_b = b;
        }
      }
      if (max_w <= 1e-4) continue;

      int p_bin = argmax_b;
      for (int b = 1; b <= peak_max_bin; ++b) {
        const double cur = hs[static_cast<std::size_t>(b)];
        if (cur >= 0.45 * max_w &&
            cur >= hs[static_cast<std::size_t>(b - 1)] &&
            cur >= hs[static_cast<std::size_t>(b + 1)]) {
          p_bin = b;
          break;
        }
      }

      double w_cen = 0.0;
      double r_cen = 0.0;
      for (int b = std::max(0, p_bin - 1); b <= std::min(kHistBins - 1, p_bin + 1); ++b) {
        const double wb = raw[static_cast<std::size_t>(b)];
        w_cen += wb;
        r_cen += wb * (kHistMin + (static_cast<double>(b) + 0.5) * kBinW);
      }
      const double r_peak = (w_cen > 1e-6)
                                ? std::clamp(r_cen / w_cen, -0.15, max_shift)
                                : (kHistMin + (static_cast<double>(p_bin) + 0.5) * kBinW);

      const double pk_val = hs[static_cast<std::size_t>(p_bin)];
      int b_lo = p_bin;
      while (b_lo > 0 && hs[static_cast<std::size_t>(b_lo - 1)] >= 0.12 * pk_val) {
        --b_lo;
      }
      const double r_lo_edge = kHistMin + static_cast<double>(b_lo) * kBinW;
      const double half_w = std::clamp(r_peak - r_lo_edge, 0.06, 0.35);

      const double r_sym_cap = std::min(r_peak + 1.35 * half_w, max_shift + 0.35);
      const int b_cap = static_cast<int>(std::clamp(
          std::ceil((r_sym_cap - kHistMin) * kInvBinW),
          static_cast<double>(p_bin + 1), static_cast<double>(kHistBins - 1)));
      int b_hi = p_bin;
      double min_seen = pk_val;
      for (int b = p_bin + 1; b <= b_cap; ++b) {
        const double cur = hs[static_cast<std::size_t>(b)];
        if (cur < 0.12 * pk_val) {
          b_hi = b;
          break;
        }
        if (cur < min_seen) {
          min_seen = cur;
        } else if (min_seen < 0.55 * pk_val && cur > min_seen * 1.18) {
          break;
        }
        b_hi = b;
      }
      const double r_hi_edge = std::min(r_sym_cap, kHistMin + static_cast<double>(b_hi + 1) * kBinW);

      tile_r_peak[tid] = static_cast<float>(r_peak);
      tile_half_w[tid] = static_cast<float>(half_w);
      tile_r_lo[tid] = static_cast<float>(std::min(-band_dn, r_lo_edge - 0.05));
      tile_r_hi[tid] = static_cast<float>(std::max(0.12, r_hi_edge));
    }
  }

  // Pass 2: Area-balanced Huber-IRLS plane fit inside each tile's verified ground lobe.
  struct PolishTile {
    double cx = 0.0, cy = 0.0, a = 0.0, b = 0.0, c = 0.0, half_size = 0.0;
    float r_lo = 0.0f, r_hi = 0.0f, r_peak = 0.0f, delta_h = 0.06f;
    std::uint8_t active = 0u;
  };
  std::vector<PolishTile> p_tiles(n_tiles);
  for (std::size_t tid = 0; tid < n_tiles; ++tid) {
    const auto& tile = fine_res.tiles[tid];
    if (!tile.valid || tile.was_bridged) continue;
    auto& pt = p_tiles[tid];
    pt.cx = tile.cx;
    pt.cy = tile.cy;
    pt.a = tile.a;
    pt.b = tile.b;
    pt.c = tile.c;
    pt.half_size = tile.half_size;
    pt.r_lo = tile_r_lo[tid];
    pt.r_hi = tile_r_hi[tid];
    pt.r_peak = tile_r_peak[tid];
    pt.delta_h = static_cast<float>(std::max(0.06, 0.75 * static_cast<double>(tile_half_w[tid])));
    pt.active = 1u;
  }

  std::vector<std::size_t> near_prefix(th_near.size() + 1u, 0u);
  for (std::size_t b = 0; b < th_near.size(); ++b) {
    near_prefix[b + 1u] = near_prefix[b] + th_near[b].size();
  }
  const std::size_t total_near = near_prefix.back();

  struct TileAccum {
    double a00 = 0.0, a01 = 0.0, a02 = 0.0;
    double a11 = 0.0, a12 = 0.0, a22 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    std::uint32_t count = 0u;
  };

  std::vector<std::vector<TileAccum>> th_acc(static_cast<std::size_t>(max_threads));

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    int n_th = 1;
    int tid_th = 0;
#ifdef _OPENMP
    n_th = omp_get_num_threads();
    tid_th = omp_get_thread_num();
#endif
    auto& local_acc = th_acc[static_cast<std::size_t>(tid_th)];
    local_acc.resize(n_tiles);

    auto accumPoint = [&](double x, double y, double z, double w_area) {
      int tx_min, tx_max, ty_min, ty_max;
      if (!computeTileRange(x, y, gx0_tile, gy0_tile, L, inv_stride,
                            nx, ny, tx_min, tx_max, ty_min, ty_max)) {
        return;
      }

      for (int ty = ty_min; ty <= ty_max; ++ty) {
        const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(nx);
        for (int tx = tx_min; tx <= tx_max; ++tx) {
          const std::size_t tid = row_off + static_cast<std::size_t>(tx);
          const auto& pt = p_tiles[tid];
          if (!pt.active) continue;

          const double u = x - pt.cx;
          const double v = y - pt.cy;
          if (std::abs(u) > pt.half_size || std::abs(v) > pt.half_size) continue;

          const double r_loc = z - (pt.c + pt.a * u + pt.b * v);
          if (r_loc < static_cast<double>(pt.r_lo) || r_loc > static_cast<double>(pt.r_hi)) {
            continue;
          }

          double w = w_area;
          if (opts.recenter_ground_mode) {
            const double delta_h = static_cast<double>(pt.delta_h);
            const double dev = std::abs(r_loc - static_cast<double>(pt.r_peak));
            if (dev > delta_h) {
              w *= delta_h / dev;
            }
          }

          auto& acc = local_acc[tid];
          acc.a00 += w;
          acc.a01 += w * u;
          acc.a02 += w * v;
          acc.a11 += w * u * u;
          acc.a12 += w * u * v;
          acc.a22 += w * v * v;
          acc.b0 += w * z;
          acc.b1 += w * z * u;
          acc.b2 += w * z * v;
          ++acc.count;
        }
      }
    };

    if (opts.recenter_ground_mode) {
      // Partition total_near across actual team size n_th (independent of Pass 1 team size).
      if (total_near > 0u) {
        const std::size_t chunk = (total_near + static_cast<std::size_t>(n_th) - 1u) / static_cast<std::size_t>(n_th);
        const std::size_t g_beg = std::min(total_near, static_cast<std::size_t>(tid_th) * chunk);
        const std::size_t g_end = std::min(total_near, g_beg + chunk);
        std::size_t g_pos = g_beg;
        std::size_t b = 0u;
        while (b < th_near.size() && near_prefix[b + 1u] <= g_pos) ++b;
        while (g_pos < g_end && b < th_near.size()) {
          const std::size_t local_start = g_pos - near_prefix[b];
          const std::size_t local_end = std::min(th_near[b].size(), g_end - near_prefix[b]);
          const auto& bucket = th_near[b];
          for (std::size_t k = local_start; k < local_end; ++k) {
            const auto& nc = bucket[k];
            const auto& p = coords[nc.idx];
            accumPoint(static_cast<double>(p.x()), static_cast<double>(p.y()),
                       static_cast<double>(p.z()), static_cast<double>(nc.w_area));
          }
          g_pos = near_prefix[b] + local_end;
          ++b;
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t i = 0; i < coords.size(); ++i) {
        const double x = static_cast<double>(coords[i].x());
        const double y = static_cast<double>(coords[i].y());
        const double z = static_cast<double>(coords[i].z());
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

        double zg = 0.0;
        if (!fine_tab.evalZOnly(x, y, zg)) continue;

        const double dz = z - zg;
        if (dz < outer_lo || dz > outer_hi) continue;

        const int cx_cell = static_cast<int>(
            std::clamp((x - fine_grid.x_min) * inv_h, 0.0, static_cast<double>(fine_grid.gw - 1)));
        const int cy_cell = static_cast<int>(
            std::clamp((y - fine_grid.y_min) * inv_h, 0.0, static_cast<double>(fine_grid.gh - 1)));
        const std::uint32_t cell_n = fine_grid.cell_point_counts[
            static_cast<std::size_t>(cy_cell) * static_cast<std::size_t>(fine_grid.gw) +
            static_cast<std::size_t>(cx_cell)];
        const double w_area = 1.0 / static_cast<double>(std::max<std::uint32_t>(1u, cell_n));
        accumPoint(x, y, z, w_area);
      }
    }
  }
  th_near.clear();
  th_near.shrink_to_fit();

  std::size_t polished = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : polished) schedule(static)
#endif
  for (std::size_t tid = 0; tid < n_tiles; ++tid) {
    auto& tile = fine_res.tiles[tid];
    if (!tile.valid || tile.was_bridged) continue;

    TileAccum acc;
    for (int th = 0; th < max_threads; ++th) {
      if (th_acc[static_cast<std::size_t>(th)].empty()) continue;
      const auto& l = th_acc[static_cast<std::size_t>(th)][tid];
      if (l.count == 0u) continue;
      acc.a00 += l.a00;
      acc.a01 += l.a01;
      acc.a02 += l.a02;
      acc.a11 += l.a11;
      acc.a12 += l.a12;
      acc.a22 += l.a22;
      acc.b0 += l.b0;
      acc.b1 += l.b1;
      acc.b2 += l.b2;
      acc.count += l.count;
    }
    if (acc.count < 12u || acc.a00 < 3.0) continue;

    Eigen::Matrix3d A;
    A << acc.a00, acc.a01, acc.a02,
         acc.a01, acc.a11, acc.a12,
         acc.a02, acc.a12, acc.a22;
    const Eigen::Vector3d rhs(acc.b0, acc.b1, acc.b2);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A, Eigen::EigenvaluesOnly);
    const auto ev = eig.eigenvalues();
    if (ev(0) <= 1e-8 || ev(2) <= 0.0 || (ev(0) / ev(2)) < 1e-6) continue;

    const Eigen::Vector3d q = A.ldlt().solve(rhs);
    if (!q.allFinite()) continue;

    double qc = q(0);
    double qa = q(1);
    double qb = q(2);

    // Anisotropic narrow-strip slope damping prevents thin wall-side curb strips from curling downward.
    const double inv_w0 = 1.0 / acc.a00;
    const double mu = acc.a01 * inv_w0;
    const double mv = acc.a02 * inv_w0;
    Eigen::Matrix2d Cxy;
    Cxy << std::max(0.0, acc.a11 * inv_w0 - mu * mu), acc.a12 * inv_w0 - mu * mv,
           acc.a12 * inv_w0 - mu * mv, std::max(0.0, acc.a22 * inv_w0 - mv * mv);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig2(Cxy);
    const double min_std_ok = 0.15 * L;
    const double std0 = std::sqrt(std::max(0.0, eig2.eigenvalues()(0)));
    const double std1 = std::sqrt(std::max(0.0, eig2.eigenvalues()(1)));
    if (std0 < min_std_ok || std1 < min_std_ok) {
      const double z_at_m = qc + qa * mu + qb * mv;
      const Eigen::Vector2d e0 = eig2.eigenvectors().col(0);
      const Eigen::Vector2d e1 = eig2.eigenvectors().col(1);
      const Eigen::Vector2d s_vec(qa, qb);
      const double r0 = std::clamp(std0 / min_std_ok, 0.0, 1.0);
      const double r1 = std::clamp(std1 / min_std_ok, 0.0, 1.0);
      const Eigen::Vector2d s_damp = (r0 * r0 * r0 * s_vec.dot(e0)) * e0 +
                                     (r1 * r1 * r1 * s_vec.dot(e1)) * e1;
      qa = s_damp.x();
      qb = s_damp.y();
      qc = z_at_m - qa * mu - qb * mv;
    }

    const double tan_q = std::hypot(qa, qb);
    const double shift = qc - tile.c;
    if (tan_q <= max_tan + 1e-9 && shift >= -band_dn && shift <= max_shift) {
      tile.c = qc;
      tile.a = qa;
      tile.b = qb;
      tile.slope_deg = static_cast<float>(std::atan(tan_q) * 180.0 / kPi);
      tile.was_raw_polished = true;
      ++polished;
    }
  }
  th_acc.clear();
  th_acc.shrink_to_fit();

  // Pass 3: Measure local ground-slab noise std (ground_sigma_m) & upper 90th percentile (ground_upper_90_m)
  // around each recentered tile plane so downstream No-Go obstacle detection adapts to local LiDAR thickness.
  {
    constexpr int kPosBins = 16;
    constexpr double kPosBinW = 0.03;  // 0..0.48 m in 3 cm bins
    constexpr double kInvPosBinW = 1.0 / kPosBinW;
    struct NoiseTile {
      double cx = 0.0, cy = 0.0, a = 0.0, b = 0.0, c = 0.0, half_size = 0.0;
      double r_lobe = 0.12;
      std::uint8_t active = 0u;
    };
    std::vector<NoiseTile> n_tiles_tab(n_tiles);
    for (std::size_t tid = 0; tid < n_tiles; ++tid) {
      const auto& tile = fine_res.tiles[tid];
      if (!tile.valid || tile.was_bridged) continue;
      auto& nt = n_tiles_tab[tid];
      nt.cx = tile.cx;
      nt.cy = tile.cy;
      nt.a = tile.a;
      nt.b = tile.b;
      nt.c = tile.c;
      nt.half_size = tile.half_size;
      nt.r_lobe = std::clamp(1.6 * static_cast<double>(tile_half_w[tid]), 0.12, 0.45);
      nt.active = 1u;
    }

    struct NoiseAccum {
      double w_sum = 0.0;
      double wr2_sum = 0.0;
      std::array<float, kPosBins> pos_hist{};
      float pos_w_sum = 0.0f;
    };
    std::vector<std::vector<NoiseAccum>> th_noise(static_cast<std::size_t>(max_threads));

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      int tid_th = 0;
#ifdef _OPENMP
      tid_th = omp_get_thread_num();
#endif
      auto& local_noise = th_noise[static_cast<std::size_t>(tid_th)];
      local_noise.resize(n_tiles);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t i = 0; i < coords.size(); ++i) {
        const double x = static_cast<double>(coords[i].x());
        const double y = static_cast<double>(coords[i].y());
        const double z = static_cast<double>(coords[i].z());
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

        int tx_min, tx_max, ty_min, ty_max;
        if (!computeTileRange(x, y, gx0_tile, gy0_tile, L, inv_stride,
                              nx, ny, tx_min, tx_max, ty_min, ty_max)) {
          continue;
        }

        double w = -1.0;
        for (int ty = ty_min; ty <= ty_max; ++ty) {
          const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(nx);
          for (int tx = tx_min; tx <= tx_max; ++tx) {
            const std::size_t tid = row_off + static_cast<std::size_t>(tx);
            const auto& nt = n_tiles_tab[tid];
            if (!nt.active) continue;
            const double u = x - nt.cx;
            const double v = y - nt.cy;
            if (std::abs(u) > nt.half_size || std::abs(v) > nt.half_size) continue;

            const double r_new = z - (nt.c + nt.a * u + nt.b * v);
            if (std::abs(r_new) > nt.r_lobe) continue;

            if (w < 0.0) {
              const int cx_cell = static_cast<int>(
                  std::clamp((x - fine_grid.x_min) * inv_h, 0.0, static_cast<double>(fine_grid.gw - 1)));
              const int cy_cell = static_cast<int>(
                  std::clamp((y - fine_grid.y_min) * inv_h, 0.0, static_cast<double>(fine_grid.gh - 1)));
              const std::uint32_t cell_n = fine_grid.cell_point_counts[
                  static_cast<std::size_t>(cy_cell) * static_cast<std::size_t>(fine_grid.gw) +
                  static_cast<std::size_t>(cx_cell)];
              w = 1.0 / static_cast<double>(std::max<std::uint32_t>(1u, cell_n));
            }

            auto& na = local_noise[tid];
            na.w_sum += w;
            na.wr2_sum += w * r_new * r_new;
            if (r_new >= 0.0) {
              const int pb = std::clamp(static_cast<int>(r_new * kInvPosBinW), 0, kPosBins - 1);
              na.pos_hist[static_cast<std::size_t>(pb)] += static_cast<float>(w);
              na.pos_w_sum += static_cast<float>(w);
            }
          }
        }
      }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t tid = 0; tid < n_tiles; ++tid) {
      auto& tile = fine_res.tiles[tid];
      if (!tile.valid || tile.was_bridged) continue;

      NoiseAccum na;
      for (int th = 0; th < max_threads; ++th) {
        if (th_noise[static_cast<std::size_t>(th)].empty()) continue;
        const auto& l = th_noise[static_cast<std::size_t>(th)][tid];
        if (l.w_sum <= 0.0) continue;
        na.w_sum += l.w_sum;
        na.wr2_sum += l.wr2_sum;
        na.pos_w_sum += l.pos_w_sum;
        for (int b = 0; b < kPosBins; ++b) {
          na.pos_hist[static_cast<std::size_t>(b)] += l.pos_hist[static_cast<std::size_t>(b)];
        }
      }
      if (na.w_sum <= 1e-6) continue;

      const double sig = std::clamp(std::sqrt(na.wr2_sum / na.w_sum), 0.01, 0.35);
      double p90 = 1.65 * sig;
      if (na.pos_w_sum > 1e-5f) {
        const float target = 0.90f * na.pos_w_sum;
        float acc_w = 0.0f;
        for (int b = 0; b < kPosBins; ++b) {
          acc_w += na.pos_hist[static_cast<std::size_t>(b)];
          if (acc_w >= target) {
            p90 = (static_cast<double>(b) + 0.5) * kPosBinW;
            break;
          }
        }
      }
      tile.ground_sigma_m = static_cast<float>(sig);
      tile.ground_upper_90_m = static_cast<float>(std::clamp(std::max(p90, 1.5 * sig), 0.02, 0.45));
    }
  }

  // Harmonically refresh bridged tiles (c, ground_sigma_m, ground_upper_90_m, and finite-diff slopes)
  // so bridged building/bush interiors match the newly recentered surrounding streets seamlessly.
  if (opts.recenter_ground_mode && opts.bridge_elevated_tiles && nx * ny > 1) {
    bool any_bridged = false;
    for (const auto& t : fine_res.tiles) {
      if (t.valid && t.was_bridged) { any_bridged = true; break; }
    }
    if (any_bridged) {
      constexpr int kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
      constexpr int kDy[8] = {0, 0, -1, 1, -1, -1, 1, 1};
      constexpr double kDw[8] = {1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25};
      const std::size_t nx_u = static_cast<std::size_t>(nx);
      for (int sw = 0; sw < 24; ++sw) {
        double max_delta = 0.0;
        for (int ty = 0; ty < ny; ++ty) {
          for (int tx = 0; tx < nx; ++tx) {
            auto& cur = fine_res.tiles[static_cast<std::size_t>(ty) * nx_u + static_cast<std::size_t>(tx)];
            if (!cur.valid || !cur.was_bridged) continue;
            double ws = 0.0, cs = 0.0, ss = 0.0, us = 0.0;
            double w_fb = 0.0, c_fb = 0.0, s_fb = 0.0, u_fb = 0.0;
            for (int k = 0; k < 8; ++k) {
              const int ntx = tx + kDx[k];
              const int nty = ty + kDy[k];
              if (ntx < 0 || ntx >= nx || nty < 0 || nty >= ny) continue;
              const auto& nb = fine_res.tiles[static_cast<std::size_t>(nty) * nx_u + static_cast<std::size_t>(ntx)];
              if (!nb.valid) continue;
              w_fb += kDw[k];
              c_fb += kDw[k] * nb.c;
              s_fb += kDw[k] * nb.ground_sigma_m;
              u_fb += kDw[k] * nb.ground_upper_90_m;
              if (!nb.was_bridged && (nb.slope_deg >= opts.max_slope_deg - 2.0f || nb.support_ratio < 0.25f)) continue;
              ws += kDw[k];
              cs += kDw[k] * nb.c;
              ss += kDw[k] * nb.ground_sigma_m;
              us += kDw[k] * nb.ground_upper_90_m;
            }
            if (ws <= 0.0) {
              ws = w_fb; cs = c_fb; ss = s_fb; us = u_fb;
            }
            if (ws > 0.0) {
              const double nc = cs / ws;
              max_delta = std::max(max_delta, std::abs(nc - cur.c));
              cur.c = nc;
              cur.ground_sigma_m = static_cast<float>(ss / ws);
              cur.ground_upper_90_m = static_cast<float>(us / ws);
            }
          }
        }
        if (max_delta < 1e-4) break;
      }
      for (int ty = 0; ty < ny; ++ty) {
        const std::size_t row = static_cast<std::size_t>(ty) * nx_u;
        for (int tx = 0; tx < nx; ++tx) {
          const std::size_t col = static_cast<std::size_t>(tx);
          auto& cur = fine_res.tiles[row + col];
          if (!cur.valid || !cur.was_bridged) continue;
          auto okNb = [&](int gx, int gy) -> bool {
            if (gx < 0 || gx >= nx || gy < 0 || gy >= ny) return false;
            const auto& nb = fine_res.tiles[static_cast<std::size_t>(gy) * nx_u + static_cast<std::size_t>(gx)];
            return nb.valid && (nb.was_bridged || (nb.slope_deg < opts.max_slope_deg - 2.0f && nb.support_ratio >= 0.25f));
          };
          const bool hl = okNb(tx - 1, ty), hr = okNb(tx + 1, ty);
          const bool hd = okNb(tx, ty - 1), hu = okNb(tx, ty + 1);
          double ax = 0.0, by = 0.0;
          if (hl && hr) ax = 0.5 * (fine_res.tiles[row + col + 1u].c - fine_res.tiles[row + col - 1u].c) * inv_stride;
          else if (hr) ax = (fine_res.tiles[row + col + 1u].c - cur.c) * inv_stride;
          else if (hl) ax = (cur.c - fine_res.tiles[row + col - 1u].c) * inv_stride;
          if (hd && hu) by = 0.5 * (fine_res.tiles[static_cast<std::size_t>(ty + 1) * nx_u + col].c -
                                    fine_res.tiles[static_cast<std::size_t>(ty - 1) * nx_u + col].c) * inv_stride;
          else if (hu) by = (fine_res.tiles[static_cast<std::size_t>(ty + 1) * nx_u + col].c - cur.c) * inv_stride;
          else if (hd) by = (cur.c - fine_res.tiles[static_cast<std::size_t>(ty - 1) * nx_u + col].c) * inv_stride;
          clampSlopeDisk(ax, by, max_tan);
          cur.a = ax;
          cur.b = by;
          cur.slope_deg = static_cast<float>(std::atan(std::hypot(ax, by)) * 180.0 / kPi);
        }
      }
    }
  }

  fine_res.raw_polished_tiles = polished;
  fine_res.raw_polish_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0).count();
}

// Runs the full Coarse-to-Fine Scale-Space Pyramid (+ optional raw-point polish) on flat coordinates.
RisingPlaneResult runScaleSpacePyramid(
    const std::vector<Eigen::Vector3f>& coords,
    const RisingPlaneOptions& opts,
    const std::function<void(float)>& progress_cb) {
  RisingPlaneResult final_res;
  final_res.options = opts;
  final_res.total_points = coords.size();
  if (coords.empty()) return final_res;

  const CloudBounds2D bounds = computeBounds2D(coords);
  if (!std::isfinite(bounds.x_min) || !std::isfinite(bounds.x_max) ||
      !std::isfinite(bounds.y_min) || !std::isfinite(bounds.y_max)) {
    return final_res;
  }
  const int num_scales = std::clamp(opts.num_scales, 1, 4);
  const double raw_slope_deg = static_cast<double>(opts.max_slope_deg);
  const double max_tan =
      std::tan((std::isfinite(raw_slope_deg) ? std::clamp(raw_slope_deg, 2.0, 75.0) : 30.0) * kPi / 180.0);
  const double base_subcell =
      std::isfinite(opts.subcell_size_m) ? static_cast<double>(opts.subcell_size_m) : 0.25;
  const double base_tile =
      std::isfinite(opts.tile_size_m) ? static_cast<double>(opts.tile_size_m) : 4.0;
  const double corr_factor =
      std::isfinite(opts.pyramid_corridor_factor) ? std::max(0.0, static_cast<double>(opts.pyramid_corridor_factor))
                                                  : 0.25;

  double total_bin_ms = 0.0;
  double total_solve_ms = 0.0;
  std::vector<RisingPlaneLevelSummary> summaries;
  summaries.reserve(static_cast<std::size_t>(num_scales));

  RisingPlaneResult prev_res;
  bool has_prev = false;
  SubCellGrid finest_grid;

  for (int s = num_scales - 1; s >= 0; --s) {
    const double mult = static_cast<double>(1u << s);
    const double h_s = std::max(0.05, base_subcell * mult);
    const double L_s = std::max(1.0, base_tile * mult);

    const double corr_up = has_prev
                               ? std::max(0.35, corr_factor * L_s * max_tan + 0.35)
                               : 0.0;
    const double corr_dn = has_prev ? std::max(0.50, corr_up) : 0.0;

    const auto t_bin0 = std::chrono::steady_clock::now();
    SubCellGrid grid_s = buildSubCellGridFromCoords(
        coords, bounds, h_s, opts, has_prev ? &prev_res : nullptr, corr_up, corr_dn);
    const double bin_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_bin0).count();
    total_bin_ms += bin_ms;

    const auto t_sol0 = std::chrono::steady_clock::now();
    RisingPlaneResult level_res = solveScaleLevel(
        grid_s, bounds, L_s, opts, has_prev ? &prev_res : nullptr, corr_up);
    const double sol_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_sol0).count();
    total_solve_ms += sol_ms;

    RisingPlaneLevelSummary sum;
    sum.scale_idx = s;
    sum.tile_size_m = static_cast<float>(L_s);
    sum.subcell_size_m = static_cast<float>(h_s);
    sum.corridor_up_m = static_cast<float>(corr_up);
    sum.tiles_x = level_res.tiles_x;
    sum.tiles_y = level_res.tiles_y;
    sum.valid_tiles = level_res.valid_tiles;
    sum.bridged_tiles = level_res.bridged_tiles;
    sum.gated_points = grid_s.accepted_points;
    sum.total_ms = bin_ms + sol_ms;
    summaries.push_back(sum);

    if (s == 0) {
      finest_grid = std::move(grid_s);
    }

    prev_res = std::move(level_res);
    has_prev = true;

    if (progress_cb) {
      const float frac = 0.10f + 0.65f * static_cast<float>(num_scales - s) / static_cast<float>(num_scales);
      progress_cb(frac);
    }
  }

  final_res = std::move(prev_res);
  final_res.options = opts;
  final_res.total_points = coords.size();
  final_res.binning_ms = total_bin_ms;
  final_res.solve_ms = total_solve_ms;
  final_res.pyramid_levels = std::move(summaries);

  // Final unvoxelized raw-point least-squares polish on finest tiles.
  if (opts.raw_point_polish) {
    runRawPointTilePolish(coords, finest_grid, final_res, opts);
  }

  // Compute aggregate tile statistics on final converged tiles.
  final_res.valid_tiles = 0;
  final_res.bridged_tiles = 0;
  double sum_slope = 0.0;
  double max_slope = 0.0;
  double sum_rms = 0.0;
  double sum_sigma = 0.0;
  for (const auto& t : final_res.tiles) {
    if (!t.valid) continue;
    ++final_res.valid_tiles;
    if (t.was_bridged) ++final_res.bridged_tiles;
    sum_slope += static_cast<double>(t.slope_deg);
    max_slope = std::max(max_slope, static_cast<double>(t.slope_deg));
    sum_rms += static_cast<double>(t.contact_rms_m);
    sum_sigma += static_cast<double>(t.ground_sigma_m);
  }
  if (final_res.valid_tiles > 0u) {
    final_res.mean_slope_deg = sum_slope / static_cast<double>(final_res.valid_tiles);
    final_res.max_slope_deg = max_slope;
    final_res.mean_contact_rms_m = sum_rms / static_cast<double>(final_res.valid_tiles);
    final_res.mean_ground_sigma_m = sum_sigma / static_cast<double>(final_res.valid_tiles);
  }

  return final_res;
}

RisingTilePlane solveSingleRisingTileWithScratch(
    double tile_cx,
    double tile_cy,
    double half_size,
    const std::vector<RisingActiveCell>& active_cells,
    const std::vector<RisingSupportContact>& contacts,
    const RisingPlaneOptions& opts,
    bool has_warm_start,
    double warm_c_at_center,
    double warm_a,
    double warm_b,
    RisingTileScratch& sc) {
  RisingTilePlane tp;
  tp.cx = tile_cx;
  tp.cy = tile_cy;
  tp.half_size = half_size;
  tp.active_subcells = static_cast<int>(active_cells.size());

  const int min_cells = std::max(3, opts.min_active_subcells);
  if (static_cast<int>(active_cells.size()) < min_cells || contacts.size() < 3u) {
    tp.valid = false;
    return tp;
  }

  const double p_up = std::clamp(static_cast<double>(opts.upward_lift_ratio), 0.02, 0.48);
  const double delta = std::max(1e-4, static_cast<double>(opts.contact_stiffness_band_m));
  const double max_tan = std::tan(std::clamp(static_cast<double>(opts.max_slope_deg), 2.0, 75.0) * kPi / 180.0);

  // Compute each active cell's lowest well-supported elevation so tall building roofs or sky-high
  // canopy sub-cells (far above the maximum physically valid terrain span of this tile) cannot
  // apply unphysical upward lift that flips the rigid plane into the building and underground on the street.
  const std::size_t n_cells = active_cells.size();
  sc.cell_z_low.assign(n_cells, std::numeric_limits<double>::infinity());
  sc.cell_z_any.assign(n_cells, std::numeric_limits<double>::infinity());
  for (const auto& ct : contacts) {
    if (ct.cell_id >= n_cells) continue;
    if (ct.z < sc.cell_z_any[ct.cell_id]) {
      sc.cell_z_any[ct.cell_id] = ct.z;
    }
    if (ct.weight >= 0.45 * active_cells[ct.cell_id].lift_weight && ct.z < sc.cell_z_low[ct.cell_id]) {
      sc.cell_z_low[ct.cell_id] = ct.z;
    }
  }
  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    if (!std::isfinite(sc.cell_z_low[cid])) {
      sc.cell_z_low[cid] = sc.cell_z_any[cid];
    }
  }

  sc.sorted_cell_z.clear();
  sc.sorted_cell_z.reserve(n_cells);
  for (double zc : sc.cell_z_low) {
    if (std::isfinite(zc)) sc.sorted_cell_z.push_back(zc);
  }
  if (static_cast<int>(sc.sorted_cell_z.size()) < min_cells) {
    tp.valid = false;
    return tp;
  }
  // Robust lower ground anchor (20th percentile) in O(n_cells) via nth_element.
  const std::size_t anchor_idx = std::min(sc.sorted_cell_z.size() - 1u, sc.sorted_cell_z.size() / 5u);
  std::nth_element(
      sc.sorted_cell_z.begin(),
      sc.sorted_cell_z.begin() + static_cast<std::ptrdiff_t>(anchor_idx),
      sc.sorted_cell_z.end());
  const double z_anchor = sc.sorted_cell_z[anchor_idx];

  // Maximum physically plausible elevation rise across a single tile of width 2 * half_size.
  const double max_tile_dz = std::max(1.5, 2.0 * half_size * max_tan * 0.85 + 0.50);

  // Core convex rigid-body equilibrium solver operating on a selected subset of active cells.
  auto solveSubset = [&](double z_floor, double z_ceiling, bool allow_warm) -> RisingTilePlane {
    RisingTilePlane out;
    out.cx = tile_cx;
    out.cy = tile_cy;
    out.half_size = half_size;

    sc.cell_used.assign(n_cells, 0u);
    int used_cell_cnt = 0;
    double total_lift_w = 0.0;
    double u_ref = 0.0;
    double v_ref = 0.0;

    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      if (sc.cell_z_low[cid] >= z_floor && sc.cell_z_low[cid] <= z_ceiling) {
        sc.cell_used[cid] = 1u;
        ++used_cell_cnt;
        total_lift_w += active_cells[cid].lift_weight;
        u_ref += active_cells[cid].lift_weight * active_cells[cid].x;
        v_ref += active_cells[cid].lift_weight * active_cells[cid].y;
      }
    }
    out.active_subcells = used_cell_cnt;
    if (used_cell_cnt < min_cells || total_lift_w <= 1e-12) {
      out.valid = false;
      return out;
    }
    u_ref /= total_lift_w;
    v_ref /= total_lift_w;

    double span_u2 = 0.0;
    double span_v2 = 0.0;
    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      if (!sc.cell_used[cid]) continue;
      const double du = active_cells[cid].x - u_ref;
      const double dv = active_cells[cid].y - v_ref;
      span_u2 += active_cells[cid].lift_weight * du * du;
      span_v2 += active_cells[cid].lift_weight * dv * dv;
    }
    const double char_r2 = std::max(0.25, (span_u2 + span_v2) / total_lift_w);

    auto& cu = sc.cu;
    auto& cv = sc.cv;
    auto& cz = sc.cz;
    auto& cw = sc.cw;
    auto& cids = sc.cids;
    cu.clear(); cv.clear(); cz.clear(); cw.clear(); cids.clear();
    cu.reserve(contacts.size());
    cv.reserve(contacts.size());
    cz.reserve(contacts.size());
    cw.reserve(contacts.size());
    cids.reserve(contacts.size());
    double z_min = std::numeric_limits<double>::infinity();
    for (const auto& ct : contacts) {
      if (ct.cell_id >= n_cells || !sc.cell_used[ct.cell_id]) continue;
      if (ct.z > z_ceiling + 0.5) continue;
      cu.push_back(ct.x - u_ref);
      cv.push_back(ct.y - v_ref);
      cz.push_back(ct.z);
      cw.push_back(ct.weight);
      cids.push_back(ct.cell_id);
      if (ct.z < z_min) z_min = ct.z;
    }
    const std::size_t M = cz.size();
    if (M < 3u) {
      out.valid = false;
      return out;
    }

    const double F_up = p_up * total_lift_w;
    auto evalEnergy = [&](double c_val, double a_val, double b_val) -> double {
      double E = -F_up * c_val;
      for (std::size_t i = 0; i < M; ++i) {
        const double d = c_val + a_val * cu[i] + b_val * cv[i] - cz[i];
        if (d > 0.0) {
          E += cw[i] * contactPotential(d, delta);
        }
      }
      return E;
    };

    double c = z_min + 0.5 * delta;
    double a = 0.0;
    double b = 0.0;
    if (allow_warm && has_warm_start) {
      double a_w = warm_a;
      double b_w = warm_b;
      clampSlopeDisk(a_w, b_w, max_tan);
      const double c_w = warm_c_at_center + a_w * (u_ref - tile_cx) + b_w * (v_ref - tile_cy) + p_up * delta;
      const double E_cold = evalEnergy(c, a, b);
      const double E_warm = evalEnergy(c_w, a_w, b_w);
      if (std::isfinite(E_warm) && E_warm <= E_cold) {
        c = c_w;
        a = a_w;
        b = b_w;
      }
    }
    double cur_E = evalEnergy(c, a, b);

    const int max_iters = std::clamp(opts.max_solver_iters, 5, 200);
    int it = 0;
    for (; it < max_iters; ++it) {
      double g0 = F_up;
      double g1 = 0.0;
      double g2 = 0.0;

      double h00 = 0.0, h01 = 0.0, h02 = 0.0;
      double h11 = 0.0, h12 = 0.0, h22 = 0.0;

      for (std::size_t i = 0; i < M; ++i) {
        const double d = c + a * cu[i] + b * cv[i] - cz[i];
        if (d <= 0.0) continue;
        const double f = cw[i] * contactForce(d, delta);
        g0 -= f;
        g1 -= f * cu[i];
        g2 -= f * cv[i];

        const double s = cw[i] / std::max(delta, d);
        h00 += s;
        h01 += s * cu[i];
        h02 += s * cv[i];
        h11 += s * cu[i] * cu[i];
        h12 += s * cu[i] * cv[i];
        h22 += s * cv[i] * cv[i];
      }

      const double reg_c = 1e-4 * total_lift_w / delta;
      const double reg_ab = 1e-3 * total_lift_w * char_r2 / delta;
      Eigen::Matrix3d H;
      H(0, 0) = h00 + reg_c;
      H(0, 1) = h01;
      H(0, 2) = h02;
      H(1, 0) = h01;
      H(1, 1) = h11 + reg_ab;
      H(1, 2) = h12;
      H(2, 0) = h02;
      H(2, 1) = h12;
      H(2, 2) = h22 + reg_ab;

      const Eigen::Vector3d g(g0, g1, g2);
      const Eigen::Vector3d dq = H.ldlt().solve(g);
      if (!dq.allFinite()) break;

      double alpha = 1.0;
      bool accepted = false;
      double next_c = c, next_a = a, next_b = b, next_E = cur_E;
      for (int ls = 0; ls < 12; ++ls) {
        double tc = c + alpha * dq(0);
        double ta = a + alpha * dq(1);
        double tb = b + alpha * dq(2);
        clampSlopeDisk(ta, tb, max_tan);
        const double tE = evalEnergy(tc, ta, tb);
        if (tE <= cur_E - 1e-12) {
          next_c = tc;
          next_a = ta;
          next_b = tb;
          next_E = tE;
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }

      if (!accepted) break;
      const double dc = std::abs(next_c - c);
      const double da = std::abs(next_a - a);
      const double db = std::abs(next_b - b);
      c = next_c;
      a = next_a;
      b = next_b;
      cur_E = next_E;

      if (dc < 1e-7 && da < 1e-7 && db < 1e-7) {
        ++it;
        break;
      }
    }

    double c_final = c - p_up * delta;
    double a_final = a;
    double b_final = b;

    if (opts.refine_inlier_plane) {
      const double refine_band = std::max(0.08, 2.5 * delta);
      Eigen::Matrix3d A_ls = Eigen::Matrix3d::Zero();
      Eigen::Vector3d rhs_ls = Eigen::Vector3d::Zero();
      int inlier_cnt = 0;

      for (std::size_t i = 0; i < M; ++i) {
        const double res_z = cz[i] - (c_final + a_final * cu[i] + b_final * cv[i]);
        if (std::abs(res_z) <= refine_band) {
          const double w = cw[i];
          const Eigen::Vector3d phi(1.0, cu[i], cv[i]);
          A_ls += w * (phi * phi.transpose());
          rhs_ls += w * cz[i] * phi;
          ++inlier_cnt;
        }
      }

      if (inlier_cnt >= 3) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A_ls, Eigen::EigenvaluesOnly);
        const auto evals = eig.eigenvalues();
        if (evals(0) > 1e-9 && evals(2) > 0.0 && (evals(0) / evals(2)) > 1e-7) {
          const Eigen::Vector3d q_ls = A_ls.ldlt().solve(rhs_ls);
          if (q_ls.allFinite()) {
            const double tan_ls = std::hypot(q_ls(1), q_ls(2));
            if (tan_ls <= max_tan + 1e-9 && std::abs(q_ls(0) - c_final) <= refine_band) {
              c_final = q_ls(0);
              a_final = q_ls(1);
              b_final = q_ls(2);
            }
          }
        }
      }
    }

    const double band_g = std::max(0.05, static_cast<double>(opts.ground_band_m));
    double sq_sum = 0.0;
    double w_inlier_sum = 0.0;
    int inlier_cells = 0;
    sc.cell_supported.assign(n_cells, 0u);
    auto& cell_supported = sc.cell_supported;
    double inl_mx = 0.0, inl_my = 0.0;

    for (std::size_t i = 0; i < M; ++i) {
      const double err = cz[i] - (c_final + a_final * cu[i] + b_final * cv[i]);
      if (err >= -static_cast<double>(opts.below_ground_tol_m) && err <= band_g) {
        sq_sum += cw[i] * err * err;
        w_inlier_sum += cw[i];
        if (cids[i] < n_cells && !cell_supported[cids[i]]) {
          cell_supported[cids[i]] = 1u;
          ++inlier_cells;
          inl_mx += active_cells[cids[i]].x;
          inl_my += active_cells[cids[i]].y;
        }
      }
    }

    // Anisotropic narrow-strip slope damping: when a tile straddles a building wall so ground
    // points exist ONLY in a thin one-sided strip (std < 0.14 * L along the wall-normal axis),
    // dampen the extrapolated cross-strip slope component around the inlier centroid so the plane
    // cannot curl downward into the unmeasured building interior like a flake.
    // On full terrain tiles (std ~ 0.289 * L >> 0.14 * L), damping factor is exactly 1.0 (no-op).
    if (inlier_cells >= 3) {
      inl_mx /= static_cast<double>(inlier_cells);
      inl_my /= static_cast<double>(inlier_cells);
      double cxx = 0.0, cxy = 0.0, cyy = 0.0;
      for (std::size_t cid = 0; cid < n_cells; ++cid) {
        if (!cell_supported[cid]) continue;
        const double dx = active_cells[cid].x - inl_mx;
        const double dy = active_cells[cid].y - inl_my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
      }
      const double inv_n = 1.0 / static_cast<double>(inlier_cells);
      Eigen::Matrix2d Cxy;
      Cxy << cxx * inv_n, cxy * inv_n,
             cxy * inv_n, cyy * inv_n;
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig2(Cxy);
      const double L_full = 2.0 * half_size;
      const double min_std_ok = 0.15 * L_full;
      const double std0 = std::sqrt(std::max(0.0, eig2.eigenvalues()(0)));
      const double std1 = std::sqrt(std::max(0.0, eig2.eigenvalues()(1)));
      if (std0 < min_std_ok || std1 < min_std_ok) {
        const double z_at_inl = c_final + a_final * (inl_mx - u_ref) + b_final * (inl_my - v_ref);
        const Eigen::Vector2d e0 = eig2.eigenvectors().col(0);
        const Eigen::Vector2d e1 = eig2.eigenvectors().col(1);
        const Eigen::Vector2d s_vec(a_final, b_final);
        const double r0 = std::clamp(std0 / min_std_ok, 0.0, 1.0);
        const double r1 = std::clamp(std1 / min_std_ok, 0.0, 1.0);
        const double f0 = r0 * r0 * r0;
        const double f1 = r1 * r1 * r1;
        const Eigen::Vector2d s_damp = (f0 * s_vec.dot(e0)) * e0 + (f1 * s_vec.dot(e1)) * e1;
        a_final = s_damp.x();
        b_final = s_damp.y();
        c_final = z_at_inl - a_final * (inl_mx - u_ref) - b_final * (inl_my - v_ref);
      }
    }

    out.valid = true;
    out.a = a_final;
    out.b = b_final;
    out.c = c_final + a_final * (tile_cx - u_ref) + b_final * (tile_cy - v_ref);
    out.slope_deg = static_cast<float>(std::atan(std::hypot(a_final, b_final)) * 180.0 / kPi);
    out.contact_rms_m = (w_inlier_sum > 1e-12) ? static_cast<float>(std::sqrt(sq_sum / w_inlier_sum)) : 0.0f;
    out.inlier_subcells = inlier_cells;
    out.support_ratio = static_cast<float>(inlier_cells) / static_cast<float>(std::max(1, used_cell_cnt));
    out.solver_iters = it;
    return out;
  };

  // Stage 1: Solve on all sub-cells within the physically reachable terrain height span
  // (automatically excludes 10-30 m tall building roofs and isolated deep underground pits).
  const double stage1_floor = z_anchor - max_tile_dz;
  tp = solveSubset(stage1_floor, z_anchor + max_tile_dz, true);
  if (!tp.valid) {
    tp = solveSubset(-std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity(), true);
  }

  // Stage 2 (Urban low-step / wall / pit guard): If a tile straddles a street and a lower 2-5 m structure
  // (shed, truck, retaining wall, stairwell pit) such that Stage 1 hits the slope clamp or loses
  // contact over most of its sub-cells (support_ratio < 0.35), re-solve on the dominant ground layer
  // around z_anchor and keep it if it recruits strictly more ground support cells.
  if (tp.valid && (tp.support_ratio < 0.35f || tp.slope_deg >= opts.max_slope_deg - 1.0f)) {
    const double low_band = std::min(1.8, 0.40 * max_tile_dz);
    const RisingTilePlane tp_low = solveSubset(z_anchor - low_band, z_anchor + low_band, false);
    if (tp_low.valid &&
        tp_low.inlier_subcells >= std::max(min_cells, static_cast<int>(1.25 * tp.inlier_subcells)) &&
        tp_low.support_ratio > tp.support_ratio + 0.15f) {
      tp = tp_low;
    }
  }

  return tp;
}

}  // namespace

RisingTilePlane solveSingleRisingTile(
    double tile_cx,
    double tile_cy,
    double half_size,
    const std::vector<RisingActiveCell>& active_cells,
    const std::vector<RisingSupportContact>& contacts,
    const RisingPlaneOptions& opts,
    bool has_warm_start,
    double warm_c_at_center,
    double warm_a,
    double warm_b) {
  RisingTileScratch scratch;
  return solveSingleRisingTileWithScratch(
      tile_cx, tile_cy, half_size, active_cells, contacts, opts,
      has_warm_start, warm_c_at_center, warm_a, warm_b, scratch);
}

bool RisingPlaneResult::evaluateGroundWithUncertainty(
    double x,
    double y,
    double& out_z,
    Eigen::Vector3d& out_normal,
    double& out_sigma_z,
    double& out_upper_noise_m,
    bool* out_is_bridged) const {
  if (tiles.empty() || tiles_x <= 0 || tiles_y <= 0 ||
      !std::isfinite(stride_m) || stride_m <= 1e-9 ||
      !std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }

  const double inv_stride = 1.0 / stride_m;
  const double half_L = 0.5 * tile_size_m;
  const double inv_half_L = 1.0 / std::max(1e-6, half_L);

  int tx_min, tx_max, ty_min, ty_max;
  if (!computeTileRange(x, y, grid_x0, grid_y0, tile_size_m, inv_stride,
                        tiles_x, tiles_y, tx_min, tx_max, ty_min, ty_max)) {
    return false;
  }

  struct Cand {
    double z;
    double a;
    double b;
    double sigma;
    double upper90;
    double wq;
    bool reliable;
    bool bridged;
  };
  Cand cands[25];
  int n_cands = 0;
  double z_min_reliable = std::numeric_limits<double>::infinity();
  double z_min_any = std::numeric_limits<double>::infinity();
  const float slope_clamp_thr = options.max_slope_deg - 1.5f;

  for (int ty = ty_min; ty <= ty_max; ++ty) {
    const std::size_t row_off = static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x);
    for (int tx = tx_min; tx <= tx_max; ++tx) {
      const auto& t = tiles[row_off + static_cast<std::size_t>(tx)];
      if (!t.valid) continue;
      const double ux = 1.0 - std::abs(x - t.cx) * inv_half_L;
      const double uy = 1.0 - std::abs(y - t.cy) * inv_half_L;
      if (ux < -1e-6 || uy < -1e-6) continue;

      const double ws = std::max(1e-5, smoothstep01(ux) * smoothstep01(uy));
      const bool slope_clamped = (t.slope_deg >= slope_clamp_thr);
      const bool reliable = !t.was_bridged && !slope_clamped && (t.support_ratio >= 0.35f);
      double q = t.was_bridged ? 0.25 : std::clamp<double>(t.support_ratio, 0.15, 1.0);
      if (slope_clamped) q *= 0.20;

      const double z_val = t.evalZ(x, y);
      if (n_cands < 25) {
        cands[n_cands++] = Cand{
            z_val, t.a, t.b, static_cast<double>(t.ground_sigma_m),
            static_cast<double>(t.ground_upper_90_m), ws * q, reliable, t.was_bridged};
        if (z_val < z_min_any) z_min_any = z_val;
        if (reliable && z_val < z_min_reliable) z_min_reliable = z_val;
      }
    }
  }

  if (n_cands == 0) {
    return false;
  }
  if (n_cands == 1) {
    const auto& c = cands[0];
    out_z = c.z;
    out_normal = Eigen::Vector3d(-c.a, -c.b, 1.0).normalized();
    out_sigma_z = c.sigma;
    out_upper_noise_m = c.upper90;
    if (out_is_bridged) *out_is_bridged = c.bridged;
    return true;
  }

  const double z_ref = std::isfinite(z_min_reliable) ? z_min_reliable : z_min_any;
  const double sigma = std::max(0.05, static_cast<double>(options.blend_lower_sigma_m));
  const double inv_2sig2 = 0.5 / (sigma * sigma);

  double w_tot = 0.0;
  double w_bridged = 0.0;
  double z_acc = 0.0;
  double a_acc = 0.0;
  double b_acc = 0.0;
  double s_acc = 0.0;
  double u_acc = 0.0;

  for (int i = 0; i < n_cands; ++i) {
    const auto& c = cands[static_cast<std::size_t>(i)];
    const double dz = c.z - z_ref;
    const double dz_pen = (dz >= 0.0) ? dz : (c.reliable ? 0.0 : -dz);
    double w_cons = 1.0;
    if (dz_pen > 0.0) {
      const double arg = dz_pen * dz_pen * inv_2sig2;
      if (arg > 36.0) continue;
      w_cons = fastExpNeg(arg);
    }
    const double w = c.wq * w_cons;
    w_tot += w;
    if (c.bridged) w_bridged += w;
    z_acc += w * c.z;
    a_acc += w * c.a;
    b_acc += w * c.b;
    s_acc += w * c.sigma;
    u_acc += w * c.upper90;
  }

  if (w_tot <= 1e-12) {
    return false;
  }
  const double inv_w = 1.0 / w_tot;
  out_z = z_acc * inv_w;
  const double a_blend = a_acc * inv_w;
  const double b_blend = b_acc * inv_w;
  out_normal = Eigen::Vector3d(-a_blend, -b_blend, 1.0).normalized();
  out_sigma_z = s_acc * inv_w;
  out_upper_noise_m = u_acc * inv_w;
  if (out_is_bridged) {
    *out_is_bridged = (w_bridged > 0.55 * w_tot);
  }
  return true;
}

bool RisingPlaneResult::evaluateGround(
    double x, double y, double& out_z, Eigen::Vector3d& out_normal) const {
  double a_blend = 0.0, b_blend = 0.0;
  if (!evaluateGroundZAndSlope(*this, x, y, out_z, a_blend, b_blend)) {
    return false;
  }
  out_normal = Eigen::Vector3d(-a_blend, -b_blend, 1.0).normalized();
  return true;
}

void classifyPointsWithRisingPlanes(
    const RisingPlaneResult& result,
    std::vector<OctreeVertex>& vertices,
    std::size_t* out_ground,
    std::size_t* out_obstacle,
    std::size_t* out_canopy,
    std::size_t* out_underground,
    std::size_t* out_uncovered) {
  const auto& opts = result.options;
  const double g_band = static_cast<double>(opts.ground_band_m);
  const double b_tol = static_cast<double>(opts.below_ground_tol_m);
  const double c_h = static_cast<double>(opts.canopy_height_m);
  const bool need_slope_scalar = !opts.scalar_is_height;
  const bool need_any_normal = need_slope_scalar || opts.write_ground_normals;
  const bool use_tab = (vertices.size() >= result.tiles.size() * 32u && !result.tiles.empty());
  EvalTileTable tab;
  if (use_tab) {
    tab = EvalTileTable::build(result);
  }
  const bool has_tab = use_tab && !tab.empty();

  std::size_t cnt_ground = 0;
  std::size_t cnt_obs = 0;
  std::size_t cnt_canopy = 0;
  std::size_t cnt_under = 0;
  std::size_t cnt_uncov = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : cnt_ground, cnt_obs, cnt_canopy, cnt_under, cnt_uncov) schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
      v.cls = 0u;
      v.scalar = opts.scalar_is_height ? -1e6f : 0.0f;
      ++cnt_uncov;
      continue;
    }
    double zg = 0.0;
    double ag = 0.0, bg = 0.0;
    bool ok = false;
    if (has_tab) {
      ok = need_any_normal
               ? tab.evalZAndSlope(static_cast<double>(v.x), static_cast<double>(v.y), zg, ag, bg)
               : tab.evalZOnly(static_cast<double>(v.x), static_cast<double>(v.y), zg);
    } else {
      ok = need_any_normal
               ? evaluateGroundZAndSlope(result, static_cast<double>(v.x), static_cast<double>(v.y), zg, ag, bg)
               : evaluateGroundZOnly(result, static_cast<double>(v.x), static_cast<double>(v.y), zg);
    }
    if (!ok) {
      v.cls = 0u;
      v.scalar = opts.scalar_is_height ? -1e6f : 0.0f;
      ++cnt_uncov;
      continue;
    }

    const double h = static_cast<double>(v.z) - zg;
    if (h < -b_tol) {
      v.cls = 0u;
      ++cnt_under;
    } else if (h <= g_band) {
      v.cls = 1u;
      ++cnt_ground;
      if (opts.write_ground_normals) {
        packNormal(v, Eigen::Vector3f(static_cast<float>(-ag), static_cast<float>(-bg), 1.0f));
      }
    } else if (h <= c_h) {
      v.cls = 6u;
      ++cnt_obs;
    } else {
      v.cls = 4u;
      ++cnt_canopy;
    }

    // Store exact unclamped signed height above surface (m) so arbitrary height-band queries
    // work directly without clipping distortion (or local slope angle in degrees if configured).
    if (opts.scalar_is_height) {
      v.scalar = static_cast<float>(h);
    } else {
      v.scalar = static_cast<float>(std::atan(std::hypot(ag, bg)) * 180.0 / kPi);
    }
  }

  if (out_ground) *out_ground = cnt_ground;
  if (out_obstacle) *out_obstacle = cnt_obs;
  if (out_canopy) *out_canopy = cnt_canopy;
  if (out_underground) *out_underground = cnt_under;
  if (out_uncovered) *out_uncovered = cnt_uncov;
}

std::vector<OctreeVertex> filterPointsByHeightAboveSurface(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const HeightBandFilterOptions& opts,
    HeightBandFilterStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();
  HeightBandFilterStats st;
  st.input_points = vertices.size();
  if (vertices.empty() || surface.valid_tiles == 0u ||
      !std::isfinite(opts.min_height_m) || !std::isfinite(opts.max_height_m)) {
    st.uncovered_points = vertices.size();
    if (out_stats) *out_stats = st;
    return {};
  }

  const double h_lo = static_cast<double>(std::min(opts.min_height_m, opts.max_height_m));
  const double h_hi = static_cast<double>(std::max(opts.min_height_m, opts.max_height_m));
  const std::size_t N = vertices.size();
  const bool use_tab = (N >= surface.tiles.size() * 32u && !surface.tiles.empty());
  EvalTileTable tab;
  if (use_tab) {
    tab = EvalTileTable::build(surface);
  }
  const bool has_tab = use_tab && !tab.empty();

  std::vector<std::uint8_t> keep(N, 0u);
  std::vector<float> heights(N, 0.0f);

  std::size_t cnt_kept = 0;
  std::size_t cnt_below = 0;
  std::size_t cnt_above = 0;
  std::size_t cnt_uncov = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : cnt_kept, cnt_below, cnt_above, cnt_uncov) schedule(static)
#endif
  for (std::size_t i = 0; i < N; ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
      ++cnt_uncov;
      continue;
    }
    double zg = 0.0;
    double h = 0.0;
    if (opts.use_normal_distance) {
      double ag = 0.0, bg = 0.0;
      const bool ok = has_tab
                          ? tab.evalZAndSlope(static_cast<double>(v.x), static_cast<double>(v.y), zg, ag, bg)
                          : evaluateGroundZAndSlope(surface, static_cast<double>(v.x), static_cast<double>(v.y), zg, ag, bg);
      if (!ok) {
        ++cnt_uncov;
        continue;
      }
      const double nz = 1.0 / std::sqrt(ag * ag + bg * bg + 1.0);
      h = (static_cast<double>(v.z) - zg) * nz;
    } else {
      const bool ok = has_tab
                          ? tab.evalZOnly(static_cast<double>(v.x), static_cast<double>(v.y), zg)
                          : evaluateGroundZOnly(surface, static_cast<double>(v.x), static_cast<double>(v.y), zg);
      if (!ok) {
        ++cnt_uncov;
        continue;
      }
      h = static_cast<double>(v.z) - zg;
    }
    heights[i] = static_cast<float>(h);

    const bool below = (h < h_lo);
    const bool above = (h > h_hi);
    if (below) ++cnt_below;
    if (above) ++cnt_above;

    const bool in_band = (!below && !above);
    const bool pass = opts.invert ? !in_band : in_band;
    if (pass) {
      keep[i] = 1u;
      ++cnt_kept;
    }
  }

  std::vector<OctreeVertex> out;
  out.reserve(cnt_kept);
  for (std::size_t i = 0; i < N; ++i) {
    if (!keep[i]) continue;
    OctreeVertex v = vertices[i];
    if (opts.write_height_scalar) {
      v.scalar = heights[i];
    }
    out.push_back(v);
  }

  st.kept_points = cnt_kept;
  st.below_points = cnt_below;
  st.above_points = cnt_above;
  st.uncovered_points = cnt_uncov;
  st.elapsed_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();
  if (out_stats) *out_stats = st;
  return out;
}

RisingPlaneResult segmentRisingRigidPlanes(
    std::vector<OctreeVertex>& vertices,
    const RisingPlaneOptions& opts,
    const std::function<void(float)>& progress_cb) {
  RisingPlaneResult res;
  res.options = opts;
  res.total_points = vertices.size();
  if (vertices.empty()) return res;

  std::vector<Eigen::Vector3f> coords(vertices.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    coords[i] = Eigen::Vector3f(vertices[i].x, vertices[i].y, vertices[i].z);
  }

  res = runScaleSpacePyramid(coords, opts, progress_cb);
  coords.clear();
  coords.shrink_to_fit();

  const auto t_cls0 = std::chrono::steady_clock::now();
  classifyPointsWithRisingPlanes(
      res, vertices,
      &res.ground_points, &res.obstacle_points, &res.canopy_points,
      &res.underground_points, &res.uncovered_points);
  res.classify_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_cls0).count();

  if (progress_cb) progress_cb(1.0f);
  return res;
}

RisingPlaneResult fitRisingRigidPlanesOnOctree(
    const OctreeStore& store,
    const RisingPlaneOptions& opts,
    const std::function<void(float)>& progress_cb) {
  RisingPlaneResult res;
  res.options = opts;
  if (!store.isOpen() || store.nodes().empty()) return res;

  // Derive exact total point count from validated node metadata (immune to corrupt header.total_points)
  // and read nodes in parallel via thread-safe pread() directly into precomputed offsets.
  const auto& nodes = store.nodes();
  const std::size_t n_nodes = nodes.size();
  std::vector<std::size_t> node_offsets(n_nodes + 1u, 0u);
  for (std::size_t nid = 0; nid < n_nodes; ++nid) {
    node_offsets[nid + 1u] = node_offsets[nid] + static_cast<std::size_t>(nodes[nid].point_count);
  }
  const std::size_t total_pts = node_offsets.back();
  if (total_pts == 0u) return res;

  std::vector<Eigen::Vector3f> coords(total_pts);
  std::vector<std::uint8_t> node_ok(n_nodes, 0u);

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<OctreeVertex> node_buf;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
    for (std::size_t nid = 0; nid < n_nodes; ++nid) {
      const std::size_t n_pts = static_cast<std::size_t>(nodes[nid].point_count);
      if (n_pts == 0u) {
        node_ok[nid] = 1u;
        continue;
      }
      if (!store.readNodeVertices(static_cast<std::uint32_t>(nid), node_buf) ||
          node_buf.size() != n_pts) {
        continue;
      }
      Eigen::Vector3f* dst = coords.data() + node_offsets[nid];
      for (std::size_t k = 0; k < n_pts; ++k) {
        dst[k] = Eigen::Vector3f(node_buf[k].x, node_buf[k].y, node_buf[k].z);
      }
      node_ok[nid] = 1u;
    }
  }

  // Compact only if any node read failed (rare I/O error path).
  bool any_failed = false;
  for (std::size_t nid = 0; nid < n_nodes; ++nid) {
    if (!node_ok[nid]) {
      any_failed = true;
      break;
    }
  }
  if (any_failed) {
    std::size_t write_pos = 0u;
    for (std::size_t nid = 0; nid < n_nodes; ++nid) {
      if (!node_ok[nid]) continue;
      const std::size_t beg = node_offsets[nid];
      const std::size_t len = node_offsets[nid + 1u] - beg;
      if (write_pos != beg && len > 0u) {
        std::copy(coords.begin() + static_cast<std::ptrdiff_t>(beg),
                  coords.begin() + static_cast<std::ptrdiff_t>(beg + len),
                  coords.begin() + static_cast<std::ptrdiff_t>(write_pos));
      }
      write_pos += len;
    }
    coords.resize(write_pos);
  }

  res = runScaleSpacePyramid(coords, opts, progress_cb);
  if (progress_cb) progress_cb(1.0f);
  return res;
}

TriangleMesh buildRisingTilePlanesMesh(
    const RisingPlaneResult& result,
    float inset_ratio) {
  TriangleMesh mesh;
  if (result.valid_tiles == 0u) return mesh;

  const float inset = std::clamp(inset_ratio, 0.0f, 0.35f);
  mesh.vertices.reserve(result.valid_tiles * 4u);
  mesh.normals.reserve(result.valid_tiles * 4u);
  mesh.colors.reserve(result.valid_tiles * 4u);
  mesh.indices.reserve(result.valid_tiles * 6u);

  for (const auto& t : result.tiles) {
    if (!t.valid) continue;

    const float raw_x0 = (t.active_xmax > t.active_xmin + 0.1f)
                             ? t.active_xmin
                             : static_cast<float>(t.cx - t.half_size);
    const float raw_x1 = (t.active_xmax > t.active_xmin + 0.1f)
                             ? t.active_xmax
                             : static_cast<float>(t.cx + t.half_size);
    const float raw_y0 = (t.active_ymax > t.active_ymin + 0.1f)
                             ? t.active_ymin
                             : static_cast<float>(t.cy - t.half_size);
    const float raw_y1 = (t.active_ymax > t.active_ymin + 0.1f)
                             ? t.active_ymax
                             : static_cast<float>(t.cy + t.half_size);

    const float dx = (raw_x1 - raw_x0) * inset;
    const float dy = (raw_y1 - raw_y0) * inset;
    const float x0 = raw_x0 + dx;
    const float x1 = raw_x1 - dx;
    const float y0 = raw_y0 + dy;
    const float y1 = raw_y1 - dy;
    if (x1 <= x0 + 0.05f || y1 <= y0 + 0.05f) continue;

    const Eigen::Vector3f n = t.normal().cast<float>();
    const Eigen::Vector3f col = slopeColor(t.slope_deg, t.was_bridged);
    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());

    const std::array<std::pair<float, float>, 4> corners = {{
        {x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}
    }};
    for (const auto& xy : corners) {
      const float z = static_cast<float>(t.evalZ(xy.first, xy.second));
      mesh.vertices.emplace_back(xy.first, xy.second, z);
      mesh.normals.push_back(n);
      mesh.colors.push_back(col);
    }

    mesh.indices.push_back(base + 0u);
    mesh.indices.push_back(base + 1u);
    mesh.indices.push_back(base + 2u);
    mesh.indices.push_back(base + 0u);
    mesh.indices.push_back(base + 2u);
    mesh.indices.push_back(base + 3u);
  }

  return mesh;
}

TriangleMesh buildRisingBlendedGroundMesh(
    const RisingPlaneResult& result,
    float grid_step_m,
    float max_edge_jump_m) {
  TriangleMesh mesh;
  if (result.valid_tiles == 0u) return mesh;

  float x0 = std::numeric_limits<float>::infinity();
  float x1 = -std::numeric_limits<float>::infinity();
  float y0 = std::numeric_limits<float>::infinity();
  float y1 = -std::numeric_limits<float>::infinity();
  for (const auto& t : result.tiles) {
    if (!t.valid) continue;
    const float tx0 = (t.active_xmax > t.active_xmin) ? t.active_xmin : static_cast<float>(t.cx - t.half_size);
    const float tx1 = (t.active_xmax > t.active_xmin) ? t.active_xmax : static_cast<float>(t.cx + t.half_size);
    const float ty0 = (t.active_ymax > t.active_ymin) ? t.active_ymin : static_cast<float>(t.cy - t.half_size);
    const float ty1 = (t.active_ymax > t.active_ymin) ? t.active_ymax : static_cast<float>(t.cy + t.half_size);
    x0 = std::min(x0, tx0);
    x1 = std::max(x1, tx1);
    y0 = std::min(y0, ty0);
    y1 = std::max(y1, ty1);
  }
  if (!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(y0) || !std::isfinite(y1) ||
      x1 <= x0 || y1 <= y0) {
    return mesh;
  }
  const double span_x = static_cast<double>(x1) - static_cast<double>(x0);
  const double span_y = static_cast<double>(y1) - static_cast<double>(y0);
  if (!std::isfinite(span_x) || !std::isfinite(span_y) || span_x <= 0.0 || span_y <= 0.0) {
    return mesh;
  }

  const double raw_step = static_cast<double>(grid_step_m);
  double step = std::isfinite(raw_step) ? std::max(0.25, raw_step) : 0.50;
  const float safe_jump = std::isfinite(max_edge_jump_m) ? std::max(0.0f, max_edge_jump_m) : 1.0f;
  constexpr double kMaxVerts = 350000.0;
  if ((std::floor(span_x / step) + 1.0) * (std::floor(span_y / step) + 1.0) > kMaxVerts) {
    // Scale-normalized Citardauq root guarantees nx*ny <= kMaxVerts without int overflow on 1D spans.
    const double s_max = std::max(span_x, span_y);
    const double rx = span_x / s_max;
    const double ry = span_y / s_max;
    const double a_q = rx * ry;
    const double b_q = rx + ry;
    const double t = (2.0 * (kMaxVerts - 1.0)) /
                     (b_q + std::sqrt(b_q * b_q + 4.0 * a_q * (kMaxVerts - 1.0)));
    step = std::max(step, s_max / t);
    while ((std::floor(span_x / step) + 1.0) * (std::floor(span_y / step) + 1.0) > kMaxVerts) {
      step *= 1.0 + 1e-6;
    }
  }
  const int nx = std::max(1, static_cast<int>(std::floor(span_x / step)) + 1);
  const int ny = std::max(1, static_cast<int>(std::floor(span_y / step)) + 1);

  const std::size_t grid_n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
  struct GridVertSample {
    float wx = 0.0f, wy = 0.0f, zg = 0.0f;
    Eigen::Vector3f normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    Eigen::Vector3f color = Eigen::Vector3f::Zero();
    std::uint8_t ok = 0u;
  };
  std::vector<GridVertSample> samples(grid_n);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int iy = 0; iy < ny; ++iy) {
    const double wy = static_cast<double>(y0) + static_cast<double>(iy) * step;
    const std::size_t row_off = static_cast<std::size_t>(iy) * static_cast<std::size_t>(nx);
    for (int ix = 0; ix < nx; ++ix) {
      const double wx = static_cast<double>(x0) + static_cast<double>(ix) * step;
      double zg = 0.0;
      Eigen::Vector3d ng(0.0, 0.0, 1.0);
      if (!result.evaluateGround(wx, wy, zg, ng)) continue;

      const float slope_deg = static_cast<float>(std::acos(std::clamp(ng.z(), -1.0, 1.0)) * 180.0 / kPi);
      auto& s = samples[row_off + static_cast<std::size_t>(ix)];
      s.wx = static_cast<float>(wx);
      s.wy = static_cast<float>(wy);
      s.zg = static_cast<float>(zg);
      s.normal = ng.cast<float>();
      s.color = slopeColor(slope_deg, false);
      s.ok = 1u;
    }
  }

  std::vector<std::int32_t> vid(grid_n, -1);
  std::size_t valid_v = 0;
  for (std::size_t i = 0; i < grid_n; ++i) {
    if (samples[i].ok) ++valid_v;
  }
  mesh.vertices.reserve(valid_v);
  mesh.normals.reserve(valid_v);
  mesh.colors.reserve(valid_v);
  for (std::size_t i = 0; i < grid_n; ++i) {
    if (!samples[i].ok) continue;
    vid[i] = static_cast<std::int32_t>(mesh.vertices.size());
    mesh.vertices.emplace_back(samples[i].wx, samples[i].wy, samples[i].zg);
    mesh.normals.push_back(samples[i].normal);
    mesh.colors.push_back(samples[i].color);
  }

  auto tryAddTri = [&](std::int32_t i0, std::int32_t i1, std::int32_t i2) {
    if (i0 < 0 || i1 < 0 || i2 < 0) return;
    const float z0 = mesh.vertices[static_cast<std::size_t>(i0)].z();
    const float z1 = mesh.vertices[static_cast<std::size_t>(i1)].z();
    const float z2 = mesh.vertices[static_cast<std::size_t>(i2)].z();
    const float dz = std::max({std::abs(z0 - z1), std::abs(z1 - z2), std::abs(z2 - z0)});
    if (dz <= safe_jump) {
      mesh.indices.push_back(static_cast<std::uint32_t>(i0));
      mesh.indices.push_back(static_cast<std::uint32_t>(i1));
      mesh.indices.push_back(static_cast<std::uint32_t>(i2));
    }
  };

  for (int iy = 0; iy < ny - 1; ++iy) {
    for (int ix = 0; ix < nx - 1; ++ix) {
      const std::int32_t v00 = vid[static_cast<std::size_t>(iy) * nx + ix];
      const std::int32_t v10 = vid[static_cast<std::size_t>(iy) * nx + (ix + 1)];
      const std::int32_t v01 = vid[static_cast<std::size_t>(iy + 1) * nx + ix];
      const std::int32_t v11 = vid[static_cast<std::size_t>(iy + 1) * nx + (ix + 1)];
      tryAddTri(v00, v10, v11);
      tryAddTri(v00, v11, v01);
    }
  }

  return mesh;
}

bool NoGoZoneMap::worldToGrid(double wx, double wy, int& gx, int& gy) const {
  if (width <= 0 || height <= 0 || !std::isfinite(cell_size_m) || cell_size_m <= 1e-9 ||
      !std::isfinite(origin_x) || !std::isfinite(origin_y) ||
      !std::isfinite(wx) || !std::isfinite(wy)) {
    return false;
  }
  const double fx = std::floor((wx - origin_x) / cell_size_m);
  const double fy = std::floor((wy - origin_y) / cell_size_m);
  if (!(fx >= 0.0 && fx < static_cast<double>(width) &&
        fy >= 0.0 && fy < static_cast<double>(height))) {
    return false;
  }
  gx = static_cast<int>(fx);
  gy = static_cast<int>(fy);
  return true;
}

NoGoCellState NoGoZoneMap::stateAt(int gx, int gy) const {
  if (gx < 0 || gx >= width || gy < 0 || gy >= height) return NoGoCellState::Unknown;
  return static_cast<NoGoCellState>(
      state[static_cast<std::size_t>(gy) * static_cast<std::size_t>(width) + static_cast<std::size_t>(gx)]);
}

namespace {

// Exact 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform in O(n).
// Uses double precision for parabola intersections (overflow- and cancellation-free for large n)
// and skips infinite entries so non-feature cells never pollute the lower envelope.
void edt1D(const float* f, float* d, int n, std::vector<int>& v, std::vector<double>& z) {
  constexpr float kInf = 1e20f;
  constexpr double kInfD = 1e30;
  if (n <= 0) return;

  int first = 0;
  while (first < n && f[first] >= kInf * 0.5f) {
    ++first;
  }
  if (first >= n) {
    for (int q = 0; q < n; ++q) d[q] = kInf;
    return;
  }

  int k = 0;
  v[0] = first;
  z[0] = -kInfD;
  z[1] = kInfD;
  for (int q = first + 1; q < n; ++q) {
    if (f[q] >= kInf * 0.5f) continue;
    const double qd = static_cast<double>(q);
    const double fq_q2 = static_cast<double>(f[q]) + qd * qd;
    double s = 0.0;
    while (true) {
      const int vk = v[static_cast<std::size_t>(k)];
      const double vkd = static_cast<double>(vk);
      s = (fq_q2 - (static_cast<double>(f[vk]) + vkd * vkd)) / (2.0 * (qd - vkd));
      if (s > z[static_cast<std::size_t>(k)]) break;
      if (k == 0) break;
      --k;
    }
    if (s <= z[static_cast<std::size_t>(k)]) {
      v[0] = q;
      z[0] = -kInfD;
      z[1] = kInfD;
    } else {
      ++k;
      v[static_cast<std::size_t>(k)] = q;
      z[static_cast<std::size_t>(k)] = s;
      z[static_cast<std::size_t>(k + 1)] = kInfD;
    }
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    const double qd = static_cast<double>(q);
    while (z[static_cast<std::size_t>(k + 1)] < qd) {
      ++k;
    }
    const int vk = v[static_cast<std::size_t>(k)];
    const double dq = qd - static_cast<double>(vk);
    d[q] = static_cast<float>(dq * dq + static_cast<double>(f[vk]));
  }
}

}  // namespace

NoGoZoneMap buildNoGoZoneMap(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const NoGoZoneOptions& opts,
    std::vector<OctreeVertex>* out_verified_obstacle_cloud) {
  const auto t0 = std::chrono::steady_clock::now();
  NoGoZoneMap map;
  map.options = opts;
  if (out_verified_obstacle_cloud) out_verified_obstacle_cloud->clear();
  if (surface.valid_tiles == 0u || vertices.empty()) return map;

  // Determine tight XY bounds from finite vertices.
  double x0 = std::numeric_limits<double>::infinity();
  double x1 = -std::numeric_limits<double>::infinity();
  double y0 = std::numeric_limits<double>::infinity();
  double y1 = -std::numeric_limits<double>::infinity();
#ifdef _OPENMP
#pragma omp parallel for reduction(min : x0, y0) reduction(max : x1, y1) schedule(static)
#endif
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const double vx = static_cast<double>(vertices[i].x);
    const double vy = static_cast<double>(vertices[i].y);
    const double vz = static_cast<double>(vertices[i].z);
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;
    if (vx < x0) x0 = vx;
    if (vx > x1) x1 = vx;
    if (vy < y0) y0 = vy;
    if (vy > y1) y1 = vy;
  }
  if (!std::isfinite(x0) || x1 <= x0 || y1 <= y0) return map;
  const double span_x = x1 - x0;
  const double span_y = y1 - y0;
  if (!std::isfinite(span_x) || !std::isfinite(span_y) || span_x <= 0.0 || span_y <= 0.0) return map;

  const double raw_cell = static_cast<double>(opts.cell_size_m);
  double cell = std::isfinite(raw_cell) ? std::clamp(raw_cell, 0.10, 2.0) : 0.25;
  constexpr double kMaxCells = 4000000.0;
  if ((std::floor(span_x / cell) + 1.0) * (std::floor(span_y / cell) + 1.0) > kMaxCells) {
    // Scale-normalized Citardauq solution to (span_x/cell + 1)(span_y/cell + 1) = kMaxCells
    // guarantees w*h <= kMaxCells and prevents signed int overflow even for extreme 1D aspect ratios.
    const double s_max = std::max(span_x, span_y);
    const double rx = span_x / s_max;
    const double ry = span_y / s_max;
    const double a_q = rx * ry;
    const double b_q = rx + ry;
    const double t = (2.0 * (kMaxCells - 1.0)) /
                     (b_q + std::sqrt(b_q * b_q + 4.0 * a_q * (kMaxCells - 1.0)));
    cell = std::max(cell, s_max / t);
    while ((std::floor(span_x / cell) + 1.0) * (std::floor(span_y / cell) + 1.0) > kMaxCells) {
      cell *= 1.0 + 1e-6;
    }
  }
  const int w = std::max(1, static_cast<int>(std::floor(span_x / cell)) + 1);
  const int h = std::max(1, static_cast<int>(std::floor(span_y / cell)) + 1);

  map.origin_x = x0;
  map.origin_y = y0;
  map.cell_size_m = cell;
  map.width = w;
  map.height = h;
  const std::size_t n_cells = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  map.state.assign(n_cells, static_cast<std::uint8_t>(NoGoCellState::Unknown));
  map.ground_z.assign(n_cells, 0.0f);
  map.ground_sigma.assign(n_cells, 0.0f);
  map.obstacle_top_h.assign(n_cells, 0.0f);
  map.clearance_edt_m.assign(n_cells, 0.0f);

  const double raw_min_h = std::isfinite(opts.min_obstacle_height_m)
                               ? static_cast<double>(opts.min_obstacle_height_m)
                               : 0.30;
  const double raw_max_h = std::isfinite(opts.max_obstacle_height_m)
                               ? static_cast<double>(opts.max_obstacle_height_m)
                               : 2.30;
  const double min_h_base = std::min(raw_min_h, raw_max_h);
  const double max_h_ceil = std::max(raw_min_h, raw_max_h);
  const double raw_slope_deg = std::isfinite(opts.max_traversable_slope_deg)
                                   ? static_cast<double>(opts.max_traversable_slope_deg)
                                   : 24.0;
  const double max_slope_rad = std::clamp(raw_slope_deg, 2.0, 75.0) * kPi / 180.0;
  const double min_nz = std::cos(max_slope_rad);
  const double noise_scale = std::isfinite(opts.noise_floor_scale)
                                 ? std::max(0.0, static_cast<double>(opts.noise_floor_scale))
                                 : 1.25;
  std::vector<float> cell_floor(n_cells, static_cast<float>(min_h_base));

  // Stage 1: Evaluate ground surface, slope, local noise thickness, and adaptive obstacle floor per cell.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int gy = 0; gy < h; ++gy) {
    const double wy = y0 + (static_cast<double>(gy) + 0.5) * cell;
    for (int gx = 0; gx < w; ++gx) {
      const double wx = x0 + (static_cast<double>(gx) + 0.5) * cell;
      double zg = 0.0;
      Eigen::Vector3d ng(0.0, 0.0, 1.0);
      double sig = 0.03;
      double up90 = 0.05;
      bool is_br = false;
      if (!surface.evaluateGroundWithUncertainty(wx, wy, zg, ng, sig, up90, &is_br)) continue;

      const std::size_t cid = static_cast<std::size_t>(gy) * static_cast<std::size_t>(w) + static_cast<std::size_t>(gx);
      map.ground_z[cid] = static_cast<float>(zg);
      map.ground_sigma[cid] = static_cast<float>(sig);

      const double eff_floor = opts.use_adaptive_noise_floor
                                   ? std::max(min_h_base, noise_scale * up90 + 0.05)
                                   : min_h_base;
      constexpr double kMaxFloatD = static_cast<double>(std::numeric_limits<float>::max());
      cell_floor[cid] = static_cast<float>(std::clamp(eff_floor, -kMaxFloatD, kMaxFloatD));

      if (opts.mark_bridged_occluded && is_br) {
        map.state[cid] = static_cast<std::uint8_t>(NoGoCellState::Occluded);
      } else if (ng.z() < min_nz) {
        map.state[cid] = static_cast<std::uint8_t>(NoGoCellState::SteepSlope);
      } else {
        map.state[cid] = static_cast<std::uint8_t>(NoGoCellState::Traversable);
      }
    }
  }

  // Stage 2: Parallel corridor height evaluation + deterministic per-cell vertical span accumulation.
  const std::size_t N = vertices.size();
  std::vector<std::int32_t> pt_cell(N, -1);
  std::vector<float> pt_h(N, 0.0f);
  const double inv_cell = 1.0 / cell;
  const double w_d = static_cast<double>(w);
  const double h_d = static_cast<double>(h);
  const EvalTileTable surf_tab = EvalTileTable::build(surface);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < N; ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
    const double fgx = std::floor((static_cast<double>(v.x) - x0) * inv_cell);
    const double fgy = std::floor((static_cast<double>(v.y) - y0) * inv_cell);
    if (!(fgx >= 0.0 && fgx < w_d && fgy >= 0.0 && fgy < h_d)) continue;
    const int gx = static_cast<int>(fgx);
    const int gy = static_cast<int>(fgy);
    const std::size_t cid = static_cast<std::size_t>(gy) * static_cast<std::size_t>(w) + static_cast<std::size_t>(gx);
    if (map.state[cid] == static_cast<std::uint8_t>(NoGoCellState::Unknown)) continue;

    double zg = 0.0;
    double hv = 0.0;
    if (opts.use_normal_distance) {
      double ag = 0.0, bg = 0.0;
      if (!surf_tab.evalZAndSlope(static_cast<double>(v.x), static_cast<double>(v.y), zg, ag, bg)) continue;
      const double nz = 1.0 / std::sqrt(ag * ag + bg * bg + 1.0);
      hv = (static_cast<double>(v.z) - zg) * nz;
    } else {
      if (!surf_tab.evalZOnly(static_cast<double>(v.x), static_cast<double>(v.y), zg)) continue;
      hv = static_cast<double>(v.z) - zg;
    }
    if (hv >= static_cast<double>(cell_floor[cid]) && hv <= max_h_ceil) {
      pt_cell[i] = static_cast<std::int32_t>(cid);
      pt_h[i] = static_cast<float>(hv);
    }
  }

  std::vector<std::uint32_t> obs_cnt(n_cells, 0u);
  std::vector<float> obs_hmin(n_cells, 1e9f);
  std::vector<float> obs_hmax(n_cells, -1e9f);
  for (std::size_t i = 0; i < N; ++i) {
    const std::int32_t cid = pt_cell[i];
    if (cid < 0) continue;
    const std::size_t u = static_cast<std::size_t>(cid);
    const float hv = pt_h[i];
    ++obs_cnt[u];
    if (hv < obs_hmin[u]) obs_hmin[u] = hv;
    if (hv > obs_hmax[u]) obs_hmax[u] = hv;
  }

  // Stage 3: Vertical continuity & density verification (rejects flat road-smear upper tails).
  const std::uint32_t min_pts = static_cast<std::uint32_t>(std::max(1, opts.min_points_per_cell));
  const float min_span = std::isfinite(opts.min_vertical_span_m)
                             ? std::max(0.0f, opts.min_vertical_span_m)
                             : 0.20f;
  std::vector<std::uint8_t> obs_mask(n_cells, 0u);

  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    if (obs_cnt[cid] < min_pts) continue;
    const float span = obs_hmax[cid] - obs_hmin[cid];
    const float rise = obs_hmax[cid] - cell_floor[cid];
    const bool verified =
        (min_span <= 1e-4f) ||
        (span >= min_span) ||
        (rise >= min_span) ||
        (obs_cnt[cid] >= 5u * min_pts && rise >= 0.60f * min_span);
    if (verified) {
      obs_mask[cid] = 1u;
      map.obstacle_top_h[cid] = obs_hmax[cid];
    }
  }

  // Stage 4: Optional morphological pinhole closing (seals 1-cell shadows strictly inside dense obstacles).
  if (opts.morph_close_radius > 0) {
    const int rad = std::clamp(opts.morph_close_radius, 1, 2);
    std::vector<std::uint8_t> closed = obs_mask;
    for (int gy = rad; gy < h - rad; ++gy) {
      for (int gx = rad; gx < w - rad; ++gx) {
        const std::size_t cid = static_cast<std::size_t>(gy) * w + gx;
        if (obs_mask[cid] || map.state[cid] == static_cast<std::uint8_t>(NoGoCellState::Unknown)) continue;
        int n_obs = 0;
        int n_tot = 0;
        for (int dy = -rad; dy <= rad; ++dy) {
          for (int dx = -rad; dx <= rad; ++dx) {
            if (dx == 0 && dy == 0) continue;
            ++n_tot;
            if (obs_mask[static_cast<std::size_t>(gy + dy) * w + (gx + dx)]) ++n_obs;
          }
        }
        if (n_obs * 8 >= n_tot * 5) {
          closed[cid] = 1u;
          map.obstacle_top_h[cid] = std::max(map.obstacle_top_h[cid], cell_floor[cid] + min_span);
        }
      }
    }
    obs_mask = std::move(closed);
  }

  // Stage 5: Connected-component pruning removes isolated tiny noise flecks (< min_cluster_cells).
  const int min_cluster = std::max(1, opts.min_cluster_cells);
  if (min_cluster > 1) {
    std::vector<std::uint8_t> visited(n_cells, 0u);
    std::vector<int> bfs;
    bfs.reserve(256);
    constexpr int kDx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int kDy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (std::size_t start = 0; start < n_cells; ++start) {
      if (!obs_mask[start] || visited[start]) continue;
      bfs.clear();
      bfs.push_back(static_cast<int>(start));
      visited[start] = 1u;
      for (std::size_t qh = 0; qh < bfs.size(); ++qh) {
        const int u = bfs[qh];
        const int ux = u % w;
        const int uy = u / w;
        for (int k = 0; k < 8; ++k) {
          const int vx = ux + kDx8[k];
          const int vy = uy + kDy8[k];
          if (vx < 0 || vx >= w || vy < 0 || vy >= h) continue;
          const int v = vy * w + vx;
          if (!obs_mask[static_cast<std::size_t>(v)] || visited[static_cast<std::size_t>(v)]) continue;
          visited[static_cast<std::size_t>(v)] = 1u;
          bfs.push_back(v);
        }
      }
      if (static_cast<int>(bfs.size()) < min_cluster) {
        for (int u : bfs) {
          obs_mask[static_cast<std::size_t>(u)] = 0u;
          map.obstacle_top_h[static_cast<std::size_t>(u)] = 0.0f;
        }
      }
    }
  }

  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    if (obs_mask[cid]) {
      map.state[cid] = static_cast<std::uint8_t>(NoGoCellState::Obstacle);
    }
  }

  // Stage 6: Exact O(W*H) 2D Euclidean Distance Transform from all hard No-Go cells + safety inflation.
  constexpr float kInf = 1e20f;
  std::vector<float> sq_dist(n_cells, kInf);
  bool any_nogo = false;
  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    const auto st = static_cast<NoGoCellState>(map.state[cid]);
    if (st == NoGoCellState::Obstacle || st == NoGoCellState::SteepSlope || st == NoGoCellState::Occluded) {
      sq_dist[cid] = 0.0f;
      any_nogo = true;
    }
  }

  if (any_nogo) {
    std::vector<float> tmp(n_cells, kInf);
    // Horizontal pass (rows) — size scratch to w (not max(w, h)) and skip multi-thread team on 1-row grids.
#ifdef _OPENMP
#pragma omp parallel if (h > 1)
#endif
    {
      std::vector<int> v(static_cast<std::size_t>(w) + 1u);
      std::vector<double> z(static_cast<std::size_t>(w) + 2u);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int gy = 0; gy < h; ++gy) {
        edt1D(&sq_dist[static_cast<std::size_t>(gy) * w], &tmp[static_cast<std::size_t>(gy) * w], w, v, z);
      }
    }
    // Vertical pass (columns)
#ifdef _OPENMP
#pragma omp parallel if (w > 1)
#endif
    {
      std::vector<float> col_in(static_cast<std::size_t>(h));
      std::vector<float> col_out(static_cast<std::size_t>(h));
      std::vector<int> v(static_cast<std::size_t>(h) + 1u);
      std::vector<double> z(static_cast<std::size_t>(h) + 2u);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int gx = 0; gx < w; ++gx) {
        for (int gy = 0; gy < h; ++gy) {
          col_in[static_cast<std::size_t>(gy)] = tmp[static_cast<std::size_t>(gy) * w + gx];
        }
        edt1D(col_in.data(), col_out.data(), h, v, z);
        for (int gy = 0; gy < h; ++gy) {
          const float d2 = col_out[static_cast<std::size_t>(gy)];
          map.clearance_edt_m[static_cast<std::size_t>(gy) * w + gx] =
              (d2 >= kInf * 0.5f) ? 100.0f : (std::sqrt(std::max(0.0f, d2)) * static_cast<float>(cell));
        }
      }
    }

    const float inflate_r = std::isfinite(opts.robot_inflation_radius_m)
                                ? std::max(0.0f, opts.robot_inflation_radius_m)
                                : 0.0f;
    if (inflate_r > 1e-4f) {
      for (std::size_t cid = 0; cid < n_cells; ++cid) {
        if (map.state[cid] == static_cast<std::uint8_t>(NoGoCellState::Traversable) &&
            map.clearance_edt_m[cid] <= inflate_r) {
          map.state[cid] = static_cast<std::uint8_t>(NoGoCellState::Inflated);
        }
      }
    }
  } else {
    std::fill(map.clearance_edt_m.begin(), map.clearance_edt_m.end(), 100.0f);
  }

  // Stage 7: Export verified obstacle point cloud (if requested) and compute summary metrics.
  if (out_verified_obstacle_cloud) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const std::int32_t cid = pt_cell[i];
      if (cid >= 0 && obs_mask[static_cast<std::size_t>(cid)]) ++kept;
    }
    out_verified_obstacle_cloud->reserve(kept);
    for (std::size_t i = 0; i < N; ++i) {
      const std::int32_t cid = pt_cell[i];
      if (cid < 0 || !obs_mask[static_cast<std::size_t>(cid)]) continue;
      OctreeVertex v = vertices[i];
      v.cls = 6u;
      v.scalar = pt_h[i];
      out_verified_obstacle_cloud->push_back(v);
    }
    map.verified_obstacle_points = out_verified_obstacle_cloud->size();
  } else {
    for (std::size_t i = 0; i < N; ++i) {
      const std::int32_t cid = pt_cell[i];
      if (cid >= 0 && obs_mask[static_cast<std::size_t>(cid)]) ++map.verified_obstacle_points;
    }
  }

  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    switch (static_cast<NoGoCellState>(map.state[cid])) {
      case NoGoCellState::Traversable: ++map.traversable_cells; break;
      case NoGoCellState::Obstacle: ++map.obstacle_cells; break;
      case NoGoCellState::SteepSlope: ++map.steep_cells; break;
      case NoGoCellState::Occluded: ++map.occluded_cells; break;
      case NoGoCellState::Inflated: ++map.inflated_cells; break;
      default: break;
    }
  }
  const double cell_area = cell * cell;
  map.traversable_area_m2 = static_cast<double>(map.traversable_cells) * cell_area;
  map.nogo_area_m2 = static_cast<double>(
                         map.obstacle_cells + map.steep_cells + map.occluded_cells + map.inflated_cells) *
                     cell_area;
  map.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
  return map;
}

TriangleMesh buildNoGoZoneMesh(
    const NoGoZoneMap& nogo,
    bool include_inflated,
    bool include_traversable,
    float z_lift_m) {
  TriangleMesh mesh;
  if (nogo.width <= 0 || nogo.height <= 0 || nogo.state.empty()) return mesh;

  // Subsample stride automatically if huge map to keep GPU mesh crisp and lightweight (< 400k quads).
  const std::size_t raw_cells = static_cast<std::size_t>(nogo.width) * static_cast<std::size_t>(nogo.height);
  const int stride = (raw_cells > 400000u) ? 2 : 1;
  const float cs = static_cast<float>(nogo.cell_size_m) * static_cast<float>(stride);
  const float inset = 0.04f * cs;

  const Eigen::Vector3f n_up(0.0f, 0.0f, 1.0f);
  for (int gy = 0; gy < nogo.height; gy += stride) {
    for (int gx = 0; gx < nogo.width; gx += stride) {
      // Choose highest-priority state in stride x stride block (Obstacle > Steep > Occluded > Inflated > Trav).
      NoGoCellState best = NoGoCellState::Unknown;
      double z_sum = 0.0;
      int z_cnt = 0;
      auto prio = [](NoGoCellState s) -> int {
        switch (s) {
          case NoGoCellState::Obstacle: return 5;
          case NoGoCellState::SteepSlope: return 4;
          case NoGoCellState::Occluded: return 3;
          case NoGoCellState::Inflated: return 2;
          case NoGoCellState::Traversable: return 1;
          default: return 0;
        }
      };
      for (int dy = 0; dy < stride && gy + dy < nogo.height; ++dy) {
        for (int dx = 0; dx < stride && gx + dx < nogo.width; ++dx) {
          const std::size_t cid =
              static_cast<std::size_t>(gy + dy) * static_cast<std::size_t>(nogo.width) +
              static_cast<std::size_t>(gx + dx);
          const auto st = static_cast<NoGoCellState>(nogo.state[cid]);
          if (st == NoGoCellState::Unknown) continue;
          if (prio(st) > prio(best)) best = st;
          z_sum += static_cast<double>(nogo.ground_z[cid]);
          ++z_cnt;
        }
      }
      if (z_cnt == 0 || best == NoGoCellState::Unknown) continue;
      if (best == NoGoCellState::Inflated && !include_inflated) continue;
      if (best == NoGoCellState::Traversable && !include_traversable) continue;

      Eigen::Vector3f col;
      float lift = z_lift_m;
      switch (best) {
        case NoGoCellState::Obstacle:
          col = Eigen::Vector3f(0.92f, 0.16f, 0.18f);  // Vivid crimson
          lift += 0.03f;
          break;
        case NoGoCellState::SteepSlope:
          col = Eigen::Vector3f(0.95f, 0.50f, 0.10f);  // Deep orange
          lift += 0.02f;
          break;
        case NoGoCellState::Occluded:
          col = Eigen::Vector3f(0.56f, 0.34f, 0.78f);  // Muted violet
          lift += 0.01f;
          break;
        case NoGoCellState::Inflated:
          col = Eigen::Vector3f(0.96f, 0.78f, 0.20f);  // Safety amber
          break;
        case NoGoCellState::Traversable:
          col = Eigen::Vector3f(0.18f, 0.78f, 0.44f);  // Traversable emerald
          lift = std::max(0.01f, z_lift_m - 0.02f);
          break;
        default:
          continue;
      }

      const float x0 = static_cast<float>(nogo.origin_x + static_cast<double>(gx) * nogo.cell_size_m) + inset;
      const float y0 = static_cast<float>(nogo.origin_y + static_cast<double>(gy) * nogo.cell_size_m) + inset;
      const float x1 = x0 + cs - 2.0f * inset;
      const float y1 = y0 + cs - 2.0f * inset;
      const float z = static_cast<float>(z_sum / static_cast<double>(z_cnt)) + lift;

      const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
      mesh.vertices.emplace_back(x0, y0, z);
      mesh.vertices.emplace_back(x1, y0, z);
      mesh.vertices.emplace_back(x1, y1, z);
      mesh.vertices.emplace_back(x0, y1, z);
      for (int k = 0; k < 4; ++k) {
        mesh.normals.push_back(n_up);
        mesh.colors.push_back(col);
      }
      mesh.indices.push_back(base + 0u);
      mesh.indices.push_back(base + 1u);
      mesh.indices.push_back(base + 2u);
      mesh.indices.push_back(base + 0u);
      mesh.indices.push_back(base + 2u);
      mesh.indices.push_back(base + 3u);
    }
  }

  return mesh;
}

TerrainMap buildTerrainMapFromRisingSurface(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const RisingTerrainMapOptions& opts,
    const NoGoZoneMap* optional_nogo) {
  if (surface.valid_tiles == 0u) return TerrainMap{};

  double x0 = std::numeric_limits<double>::infinity();
  double x1 = -std::numeric_limits<double>::infinity();
  double y0 = std::numeric_limits<double>::infinity();
  double y1 = -std::numeric_limits<double>::infinity();

  if (!vertices.empty()) {
#ifdef _OPENMP
#pragma omp parallel for reduction(min : x0, y0) reduction(max : x1, y1) schedule(static)
#endif
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      const double vx = static_cast<double>(vertices[i].x);
      const double vy = static_cast<double>(vertices[i].y);
      const double vz = static_cast<double>(vertices[i].z);
      if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;
      if (vx < x0) x0 = vx;
      if (vx > x1) x1 = vx;
      if (vy < y0) y0 = vy;
      if (vy > y1) y1 = vy;
    }
  }
  if (!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(y0) || !std::isfinite(y1)) {
    for (const auto& t : surface.tiles) {
      if (!t.valid) continue;
      x0 = std::min(x0, t.cx - t.half_size);
      x1 = std::max(x1, t.cx + t.half_size);
      y0 = std::min(y0, t.cy - t.half_size);
      y1 = std::max(y1, t.cy + t.half_size);
    }
  }
  if (!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(y0) || !std::isfinite(y1) ||
      x1 < x0 || y1 < y0) {
    return TerrainMap{};
  }

  const double span_x = x1 - x0;
  const double span_y = y1 - y0;
  if (!std::isfinite(span_x) || !std::isfinite(span_y)) return TerrainMap{};

  double res = (std::isfinite(opts.resolution_m) && opts.resolution_m > 0.0)
                   ? std::clamp(opts.resolution_m, 0.15, 2.0)
                   : 0.50;
  constexpr double kMaxCells = 2000000.0;
  const double est_w = std::floor(span_x / res) + 1.0;
  const double est_h = std::floor(span_y / res) + 1.0;
  if (!std::isfinite(est_w) || !std::isfinite(est_h) ||
      est_w > kMaxCells || est_h > kMaxCells || est_w * est_h > kMaxCells) {
    const double area = span_x * span_y;
    const double sum_s = span_x + span_y;
    double min_res = res;
    if (area > 0.0 && std::isfinite(area)) {
      const double disc = std::sqrt(sum_s * sum_s + 4.0 * area * (kMaxCells - 1.0));
      const double inv_res_max = (2.0 * (kMaxCells - 1.0)) / (sum_s + disc);
      if (std::isfinite(inv_res_max) && inv_res_max > 0.0) {
        min_res = std::max(min_res, 1.0 / inv_res_max);
      } else {
        min_res = std::max(min_res, std::max(span_x, span_y) / (kMaxCells - 1.0));
      }
    } else {
      min_res = std::max(min_res, std::max(span_x, span_y) / (kMaxCells - 1.0));
    }
    res = min_res * 1.001;
  }

  const int w = std::max(1, static_cast<int>(std::floor(span_x / res)) + 1);
  const int h = std::max(1, static_cast<int>(std::floor(span_y / res)) + 1);
  const std::size_t n_cells = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

  TerrainMap tmap(w, h, res, x0, y0);
  std::vector<double> cell_floor(n_cells, 0.25);
  std::vector<std::uint8_t> hard_obs(n_cells, 0u);

  const double min_obs_h =
      std::isfinite(opts.min_obstacle_height_m) ? std::clamp(opts.min_obstacle_height_m, 0.05, 1.5) : 0.25;
  const double vert_max_h =
      std::isfinite(opts.vertical_obstacle_max_m)
          ? std::clamp(opts.vertical_obstacle_max_m, min_obs_h + 0.15, 4.0)
          : 2.00;
  const double max_ov_h =
      std::isfinite(opts.max_overhead_check_m)
          ? std::clamp(opts.max_overhead_check_m, vert_max_h + 0.5, 12.0)
          : 5.00;
  const double noise_scale =
      std::isfinite(opts.noise_floor_scale) ? std::clamp(opts.noise_floor_scale, 0.0, 4.0) : 1.25;
  const double min_vspan =
      std::isfinite(opts.min_vertical_span_m) ? std::clamp(opts.min_vertical_span_m, 0.0, 1.5) : 0.18;
  const std::uint32_t min_obs_pts = std::max<std::uint32_t>(1u, opts.min_obstacle_points);
  const std::uint32_t min_can_pts = std::max<std::uint32_t>(1u, opts.min_canopy_points);
  const bool has_nogo = (optional_nogo != nullptr && optional_nogo->width > 0 &&
                         optional_nogo->height > 0 && !optional_nogo->state.empty());

  // Stage 1: Populate continuous C1 elevation, surface normal, local sigma_z roughness, and bridged/NoGo flags.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int gy = 0; gy < h; ++gy) {
    const double wy = y0 + (static_cast<double>(gy) + 0.5) * res;
    for (int gx = 0; gx < w; ++gx) {
      const double wx = x0 + (static_cast<double>(gx) + 0.5) * res;
      double zg = 0.0;
      Eigen::Vector3d ng(0.0, 0.0, 1.0);
      double sig = 0.03;
      double up90 = 0.05;
      bool is_br = false;
      if (!surface.evaluateGroundWithUncertainty(wx, wy, zg, ng, sig, up90, &is_br)) {
        continue;
      }
      if (!std::isfinite(zg) || !std::isfinite(ng.z()) || ng.z() <= 1e-4) continue;

      const std::size_t cid = static_cast<std::size_t>(gy) * static_cast<std::size_t>(w) +
                              static_cast<std::size_t>(gx);
      TerrainCell& tc = tmap.at(gx, gy);
      tc.valid = true;
      tc.elevation = zg;
      tc.normal = ng.normalized();
      if (tc.normal.z() < 0.0) tc.normal = -tc.normal;
      tc.slope_rad = std::acos(std::clamp(tc.normal.z(), -1.0, 1.0));
      tc.roughness = std::isfinite(sig) ? std::max(0.0, sig) : 0.03;
      tc.uncertainty = is_br ? 0.65 : std::clamp(tc.roughness / 0.15, 0.02, 1.0);
      tc.overhead_clearance = std::numeric_limits<double>::infinity();
      tc.surface = (tc.roughness <= 0.055) ? SurfaceClass::Asphalt : SurfaceClass::Gravel;

      const double eff_floor = opts.use_adaptive_noise_floor
                                   ? std::max(min_obs_h, noise_scale * up90 + 0.05)
                                   : min_obs_h;
      cell_floor[cid] = std::min(eff_floor, vert_max_h - 0.05);

      if (opts.mark_bridged_as_obstacle && is_br) {
        tc.has_vertical_obstacle = true;
        tc.surface = SurfaceClass::Obstacle;
        tc.obstacle_height = vert_max_h;
        hard_obs[cid] = 1u;
      }

      if (has_nogo) {
        int ngx = 0, ngy = 0;
        if (optional_nogo->worldToGrid(wx, wy, ngx, ngy)) {
          const NoGoCellState ns = optional_nogo->stateAt(ngx, ngy);
          if (ns == NoGoCellState::Obstacle ||
              (opts.mark_bridged_as_obstacle && ns == NoGoCellState::Occluded)) {
            tc.has_vertical_obstacle = true;
            tc.surface = SurfaceClass::Obstacle;
            const std::size_t nid =
                static_cast<std::size_t>(ngy) * static_cast<std::size_t>(optional_nogo->width) +
                static_cast<std::size_t>(ngx);
            tc.obstacle_height = std::max(
                tc.obstacle_height,
                static_cast<double>(optional_nogo->obstacle_top_h[nid]));
            hard_obs[cid] = 1u;
          }
        }
      }
    }
  }

  // Stage 2: Extract verified vertical obstacles and per-cell overhead canopy clearance from cloud points.
  const std::size_t N = vertices.size();
  std::vector<std::uint8_t> pt_obs_mask(n_cells, 0u);
  if (N > 0u) {
    const EvalTileTable surf_tab = EvalTileTable::build(surface);
    const double inv_res = 1.0 / res;

    std::vector<std::int32_t> pt_cell(N, -1);
    std::vector<float> pt_dz(N, 0.0f);
    std::vector<std::uint8_t> pt_kind(N, 0u);  // 1 = ground/count, 2 = obs corridor, 3 = overhead canopy

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t i = 0; i < N; ++i) {
      const double vx = static_cast<double>(vertices[i].x);
      const double vy = static_cast<double>(vertices[i].y);
      const double vz = static_cast<double>(vertices[i].z);
      if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;

      const double fx = std::floor((vx - x0) * inv_res);
      const double fy = std::floor((vy - y0) * inv_res);
      if (!(fx >= 0.0 && fx < static_cast<double>(w) && fy >= 0.0 && fy < static_cast<double>(h))) {
        continue;
      }
      const int gx = static_cast<int>(fx);
      const int gy = static_cast<int>(fy);
      const TerrainCell& tc = tmap.at(gx, gy);
      if (!tc.valid) continue;

      double zg = tc.elevation;
      if (!surf_tab.empty()) {
        double z_exact = 0.0;
        if (surf_tab.evalZOnly(vx, vy, z_exact)) zg = z_exact;
      }
      const double dz = vz - zg;
      const std::size_t cid = static_cast<std::size_t>(gy) * static_cast<std::size_t>(w) +
                              static_cast<std::size_t>(gx);
      pt_cell[i] = static_cast<std::int32_t>(cid);
      pt_dz[i] = static_cast<float>(dz);
      if (dz >= cell_floor[cid] && dz <= vert_max_h) {
        pt_kind[i] = 2u;
      } else if (dz > vert_max_h && dz <= max_ov_h) {
        pt_kind[i] = 3u;
      } else {
        pt_kind[i] = 1u;
      }
    }

    std::vector<std::uint32_t> obs_cnt(n_cells, 0u);
    std::vector<float> obs_hmin(n_cells, 1e9f);
    std::vector<float> obs_hmax(n_cells, -1e9f);
    std::vector<std::uint32_t> can_cnt(n_cells, 0u);
    std::vector<float> can_hmin(n_cells, 1e9f);
    std::vector<std::uint32_t> gnd_cnt(n_cells, 0u);
    std::vector<double> gnd_sum(n_cells, 0.0);
    std::vector<double> gnd_sum2(n_cells, 0.0);

    for (std::size_t i = 0; i < N; ++i) {
      const std::int32_t cid = pt_cell[i];
      if (cid < 0) continue;
      const std::size_t u = static_cast<std::size_t>(cid);
      const int gx = static_cast<int>(u % static_cast<std::size_t>(w));
      const int gy = static_cast<int>(u / static_cast<std::size_t>(w));
      ++tmap.at(gx, gy).point_count;

      const std::uint8_t k = pt_kind[i];
      const float dz = pt_dz[i];
      if (k == 2u) {
        ++obs_cnt[u];
        if (dz < obs_hmin[u]) obs_hmin[u] = dz;
        if (dz > obs_hmax[u]) obs_hmax[u] = dz;
      } else if (k == 3u) {
        ++can_cnt[u];
        if (dz < can_hmin[u]) can_hmin[u] = dz;
      } else if (k == 1u) {
        const double dz_d = static_cast<double>(dz);
        const double g_lim = std::min(0.30, cell_floor[u]);
        if (std::abs(dz_d) <= g_lim) {
          ++gnd_cnt[u];
          gnd_sum[u] += dz_d;
          gnd_sum2[u] += dz_d * dz_d;
        }
      }
    }

    // Estimate per-cell ground vertical dispersion and, when enabled, deconvolve the scan-wide
    // LiDAR ranging / multi-sweep SLAM Z-noise floor in quadrature so paved roads with multi-pass
    // registration thickness are not misclassified as impassable boulder roughness.
    std::vector<double> raw_cell_sigma(n_cells, -1.0);
    std::vector<double> flat_samples;
    flat_samples.reserve(n_cells / 4u + 64u);
    constexpr double kFlatSlopeRad = 12.0 * kPi / 180.0;
    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      const int gx = static_cast<int>(cid % static_cast<std::size_t>(w));
      const int gy = static_cast<int>(cid / static_cast<std::size_t>(w));
      const TerrainCell& tc = tmap.at(gx, gy);
      if (!tc.valid) continue;
      if (gnd_cnt[cid] >= 3u) {
        const double inv_n = 1.0 / static_cast<double>(gnd_cnt[cid]);
        const double mean = gnd_sum[cid] * inv_n;
        const double var = std::max(0.0, gnd_sum2[cid] * inv_n - mean * mean);
        const double sig_loc = std::sqrt(var);
        raw_cell_sigma[cid] = sig_loc;
        if (!hard_obs[cid] && obs_cnt[cid] < min_obs_pts &&
            tc.slope_rad <= kFlatSlopeRad && gnd_cnt[cid] >= 4u) {
          flat_samples.push_back(sig_loc);
        }
      }
    }

    double sensor_noise_floor = 0.0;
    if (opts.compensate_sensor_noise && flat_samples.size() >= 64u) {
      // Use the 35th percentile across flat ground cells so multi-pass SLAM/LiDAR Z-drift
      // on main roads is removed in quadrature without masking genuinely rough off-road verges.
      const std::size_t p35 = flat_samples.size() * 35u / 100u;
      std::nth_element(
          flat_samples.begin(),
          flat_samples.begin() + static_cast<std::ptrdiff_t>(p35),
          flat_samples.end());
      sensor_noise_floor = std::clamp(flat_samples[p35], 0.0, 0.085);
    }
    const double floor_sq = sensor_noise_floor * sensor_noise_floor;

    std::vector<double> deconv_rough(n_cells, 0.0);
    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      const int gx = static_cast<int>(cid % static_cast<std::size_t>(w));
      const int gy = static_cast<int>(cid / static_cast<std::size_t>(w));
      const TerrainCell& tc = tmap.at(gx, gy);
      if (!tc.valid) continue;
      const double base_sig = (raw_cell_sigma[cid] >= 0.0) ? raw_cell_sigma[cid] : tc.roughness;
      deconv_rough[cid] = std::sqrt(std::max(0.0, base_sig * base_sig - floor_sq));
    }

    // 3x3 spatial median filter on physical roughness removes isolated 1-cell LiDAR speckles
    // (single leaf/seam artifacts) that would otherwise break wide multi-cell vehicle footprints
    // while preserving real rough gravel/cobble/soil regions intact.
    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      const int gx = static_cast<int>(cid % static_cast<std::size_t>(w));
      const int gy = static_cast<int>(cid / static_cast<std::size_t>(w));
      TerrainCell& tc = tmap.at(gx, gy);
      if (!tc.valid) continue;

      std::array<double, 9> win{};
      int wn = 0;
      for (int dy = -1; dy <= 1; ++dy) {
        const int ny = gy + dy;
        if (ny < 0 || ny >= h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = gx + dx;
          if (nx < 0 || nx >= w) continue;
          const std::size_t nid = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                                  static_cast<std::size_t>(nx);
          if (tmap.at(nx, ny).valid && !hard_obs[nid]) {
            win[static_cast<std::size_t>(wn++)] = deconv_rough[nid];
          }
        }
      }
      if (wn >= 3) {
        std::nth_element(win.begin(), win.begin() + wn / 2, win.begin() + wn);
        tc.roughness = win[static_cast<std::size_t>(wn / 2)];
      } else {
        tc.roughness = deconv_rough[cid];
      }

      if (!hard_obs[cid]) {
        if (tc.roughness <= 0.040) {
          tc.surface = SurfaceClass::Asphalt;
        } else if (tc.roughness <= 0.095) {
          tc.surface = SurfaceClass::Gravel;
        } else {
          tc.surface = SurfaceClass::Soil;
        }
      }

      if (can_cnt[cid] >= min_can_pts && can_hmin[cid] < 1e8f) {
        tc.overhead_clearance = std::min(tc.overhead_clearance, static_cast<double>(can_hmin[cid]));
      }
      if (obs_cnt[cid] >= min_obs_pts) {
        const double span = static_cast<double>(obs_hmax[cid] - obs_hmin[cid]);
        const double rise = static_cast<double>(obs_hmax[cid]) - cell_floor[cid];
        if (span >= min_vspan || rise >= min_vspan) {
          pt_obs_mask[cid] = 1u;
          tc.obstacle_height = std::max(tc.obstacle_height, static_cast<double>(obs_hmax[cid]));
        }
      }
    }

    // Prune isolated point-derived obstacle flecks while preserving hard NoGo/bridged obstacles.
    const int min_cluster = std::max(1, opts.min_obstacle_cluster_cells);
    if (min_cluster > 1) {
      std::vector<std::uint8_t> visited(n_cells, 0u);
      std::vector<std::size_t> comp;
      std::vector<std::size_t> q;
      comp.reserve(64);
      q.reserve(64);
      for (std::size_t cid = 0; cid < n_cells; ++cid) {
        if (!pt_obs_mask[cid] || visited[cid]) continue;
        comp.clear();
        q.clear();
        visited[cid] = 1u;
        q.push_back(cid);
        bool touches_hard = (hard_obs[cid] != 0u);
        for (std::size_t head = 0; head < q.size(); ++head) {
          const std::size_t u = q[head];
          comp.push_back(u);
          const int ux = static_cast<int>(u % static_cast<std::size_t>(w));
          const int uy = static_cast<int>(u / static_cast<std::size_t>(w));
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = uy + dy;
            if (ny < 0 || ny >= h) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const int nx = ux + dx;
              if (nx < 0 || nx >= w) continue;
              const std::size_t v = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                                    static_cast<std::size_t>(nx);
              if (hard_obs[v]) touches_hard = true;
              if (pt_obs_mask[v] && !visited[v]) {
                visited[v] = 1u;
                q.push_back(v);
              }
            }
          }
        }
        if (!touches_hard && static_cast<int>(comp.size()) < min_cluster) {
          for (const std::size_t u : comp) pt_obs_mask[u] = 0u;
        }
      }
    }

    for (std::size_t cid = 0; cid < n_cells; ++cid) {
      if (!pt_obs_mask[cid]) continue;
      const int gx = static_cast<int>(cid % static_cast<std::size_t>(w));
      const int gy = static_cast<int>(cid / static_cast<std::size_t>(w));
      TerrainCell& tc = tmap.at(gx, gy);
      tc.has_vertical_obstacle = true;
      tc.surface = SurfaceClass::Obstacle;
    }
  }

  // Stage 3: Slope-compensated step height across valid 4-neighbors (smooth ramps -> 0, curbs -> exact jump).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int gy = 0; gy < h; ++gy) {
    for (int gx = 0; gx < w; ++gx) {
      TerrainCell& tc = tmap.at(gx, gy);
      if (!tc.valid) continue;
      double max_step = 0.0;
      const double nz = std::max(0.15, tc.normal.z());
      const int dx4[4] = {-1, 1, 0, 0};
      const int dy4[4] = {0, 0, -1, 1};
      for (int k = 0; k < 4; ++k) {
        const int nx = gx + dx4[k];
        const int ny = gy + dy4[k];
        if (!tmap.inBounds(nx, ny)) continue;
        const TerrainCell& nb = tmap.at(nx, ny);
        if (!nb.valid) continue;
        const double raw_dz = std::abs(nb.elevation - tc.elevation);
        const double pred_z = tc.elevation -
                              (tc.normal.x() * static_cast<double>(dx4[k]) * res +
                               tc.normal.y() * static_cast<double>(dy4[k]) * res) / nz;
        const double comp_dz = std::abs(nb.elevation - pred_z);
        max_step = std::max(max_step, std::min(raw_dz, comp_dz));
      }
      tc.step_height = max_step;
    }
  }

  return tmap;
}

}  // namespace tkp
