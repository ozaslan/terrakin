#include "tkp/planning/hybrid_astar.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace tkp {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kRadToDeg = 180.0 / kPi;
// Universal Helly 4-triangle & 16-neighbor admissible cosine factor:
//   alpha = cos(pi / 8) = sqrt(2 + sqrt(2)) / 2 = 0.92387953251128675613.
// Proof of necessity and sufficiency for non-empty Helly intersection (lo2 <= hi2) on every
// feasible cell (including 90-deg obstacle corners where 2x1 knight moves are blocked and isolated
// point-goal seed cells, for all r_goal >= 0 and all step lengths Delta_s > 0):
//   On the extreme corner-diffraction wavefront (u00, u10, u01, u11) = (C, C + alpha*w_d,
//   C + alpha*w_d, C + sqrt(2)*alpha*w_d), the exact trigonometric identity
//     sqrt(2) * cos(pi / 8) = cos(pi / 8) + sin(pi / 8)  <=>  (sqrt(2) - 1) * cos(pi / 8) = sin(pi / 8)
//   yields rb = rl = w_d * sin(pi / 8) and rt = rr = w_d * cos(pi / 8), so
//     lo2 - 2*C = (sqrt(2) + 1) * cos(pi / 8) * w_d - rt = sqrt(2) * cos(pi / 8) * w_d
//     hi2 - 2*C = cos(pi / 8) * w_d + rb                 = (cos(pi / 8) + sin(pi / 8)) * w_d = lo2 - 2*C.
//   Hence alpha <= cos(pi / 8) is necessary and sufficient for lo2 <= hi2 on all discrete wavefronts,
//   guaranteeing ||grad U||_2 <= cell_w on all 4 sub-triangles without ever hitting an inadmissible fallback.
constexpr double kCosOctile = 0.92387953251128675613;

double wrapAngle(double a) {
  a = std::fmod(a + kPi, kTwoPi);
  if (a < 0.0) {
    a += kTwoPi;
  }
  return a - kPi;
}

double angleDiff(double a, double b) {
  return std::abs(wrapAngle(a - b));
}

// O(n) exact 1D sliding-window minimum over [max(0, i - radius), min(n - 1, i + radius)]
// using a flat caller-supplied index ring/stack buffer (zero per-row heap allocation).
void slidingWindowMin1D(const double* src, double* dst, int n, int radius, int* dq_buf) {
  if (n <= 0) return;
  if (radius <= 0) {
    std::copy(src, src + n, dst);
    return;
  }
  int head = 0;
  int tail = 0;
  const int limit = n + radius;
  for (int k = 0; k < limit; ++k) {
    if (k < n) {
      const double val = src[k];
      while (tail > head && src[dq_buf[tail - 1]] >= val) {
        --tail;
      }
      dq_buf[tail++] = k;
    }
    const int center = k - radius;
    if (center >= 0 && center < n) {
      while (tail > head && dq_buf[head] < center - radius) {
        ++head;
      }
      dst[center] = (tail > head) ? src[dq_buf[head]] : std::numeric_limits<double>::infinity();
    }
  }
}

// Fast exact 2D Euclidean-disk minimum over {(dx, dy) : dx^2 + dy^2 <= radius_cells^2}
// via chord-grouped 1D horizontal sliding-window minima (eliminates sqrt(2) square-corner leakage).
void diskWindowMin2D(
    const std::vector<double>& src,
    int W,
    int H,
    double radius_cells,
    std::vector<double>& dst) {
  const std::size_t n = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  if (W <= 0 || H <= 0) {
    dst.clear();
    return;
  }
  if (!(radius_cells >= 1.0)) {
    dst = src;
    return;
  }
  dst.assign(n, std::numeric_limits<double>::infinity());
  const int max_dy = std::min(H - 1, static_cast<int>(std::floor(radius_cells + 1e-9)));
  const double r2 = radius_cells * radius_cells + 1e-9;

  // Group |dy| offsets that share identical horizontal chord half-width hx(dy) = floor(sqrt(r^2 - dy^2)).
  std::vector<int> hx_for_dy(static_cast<std::size_t>(max_dy + 1), 0);
  for (int dy = 0; dy <= max_dy; ++dy) {
    const double rem = std::max(0.0, r2 - static_cast<double>(dy * dy));
    hx_for_dy[static_cast<std::size_t>(dy)] =
        std::min(W - 1, static_cast<int>(std::floor(std::sqrt(rem))));
  }

  std::vector<double> row_min(n);
  std::vector<int> dq_buf(static_cast<std::size_t>(W + 2));

  int dy = 0;
  while (dy <= max_dy) {
    const int hx = hx_for_dy[static_cast<std::size_t>(dy)];
    int dy_end = dy;
    while (dy_end + 1 <= max_dy &&
           hx_for_dy[static_cast<std::size_t>(dy_end + 1)] == hx) {
      ++dy_end;
    }

    for (int iy = 0; iy < H; ++iy) {
      const std::size_t off = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W);
      slidingWindowMin1D(src.data() + off, row_min.data() + off, W, hx, dq_buf.data());
    }

    for (int d = dy; d <= dy_end; ++d) {
      for (int iy = 0; iy < H; ++iy) {
        const int sy1 = iy - d;
        const int sy2 = iy + d;
        double* out_row = dst.data() + static_cast<std::size_t>(iy) * static_cast<std::size_t>(W);
        if (sy1 >= 0) {
          const double* in_row =
              row_min.data() + static_cast<std::size_t>(sy1) * static_cast<std::size_t>(W);
          for (int ix = 0; ix < W; ++ix) {
            if (in_row[ix] < out_row[ix]) out_row[ix] = in_row[ix];
          }
        }
        if (d > 0 && sy2 < H) {
          const double* in_row =
              row_min.data() + static_cast<std::size_t>(sy2) * static_cast<std::size_t>(W);
          for (int ix = 0; ix < W; ++ix) {
            if (in_row[ix] < out_row[ix]) out_row[ix] = in_row[ix];
          }
        }
      }
    }
    dy = dy_end + 1;
  }
}

// Goal-independent 16-neighbor vertex graph of a lower-bound 2D grid c_LB(x, y; p_v).
// Depends ONLY on (terrain, vehicle, mode, weights), so it is cached across queries.
struct StaticHeuristicGraph2D {
  int w = 0;
  int h = 0;
  int vw = 0;
  int vh = 0;
  double res = 0.5;
  double ox = 0.0;
  double oy = 0.0;
  std::vector<std::uint8_t> cell_feasible;
  std::vector<double> cell_w;
  std::vector<std::array<double, 16>> adj;

  void buildFromGrid(
      const TraversabilityMap& grid,
      bool use_cost_weights,
      bool erode_substep_cost) {
    w = grid.width();
    h = grid.height();
    vw = w + 1;
    vh = h + 1;
    res = grid.resolution();
    ox = grid.originX();
    oy = grid.originY();

    const std::size_t n_cells = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t n_verts = static_cast<std::size_t>(vw) * static_cast<std::size_t>(vh);
    cell_feasible.assign(n_cells, 0u);
    cell_w.assign(n_cells, std::numeric_limits<double>::infinity());

    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::array<double, 16> inf16{};
    inf16.fill(kInf);
    adj.assign(n_verts, inf16);

    if (w <= 0 || h <= 0 || !std::isfinite(res) || res <= 1e-6) {
      return;
    }

    std::vector<double> raw_w(n_cells, kInf);
    for (int iy = 0; iy < h; ++iy) {
      for (int ix = 0; ix < w; ++ix) {
        const auto& c = grid.at(ix, iy);
        if (!c.feasible) continue;
        const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(ix);
        cell_feasible[cid] = 1u;
        raw_w[cid] = (use_cost_weights && std::isfinite(c.cost)) ? std::max(1.0, c.cost) : 1.0;
      }
    }

    for (int iy = 0; iy < h; ++iy) {
      for (int ix = 0; ix < w; ++ix) {
        const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(ix);
        if (!cell_feasible[cid]) continue;
        if (!erode_substep_cost || !use_cost_weights) {
          cell_w[cid] = raw_w[cid];
        } else {
          double mw = raw_w[cid];
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = iy + dy;
            if (ny < 0 || ny >= h) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = ix + dx;
              if (nx < 0 || nx >= w) continue;
              const std::size_t nid = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                                      static_cast<std::size_t>(nx);
              if (cell_feasible[nid]) mw = std::min(mw, raw_w[nid]);
            }
          }
          cell_w[cid] = mw;
        }
      }
    }

    auto vid = [&](int vx, int vy) -> std::size_t {
      return static_cast<std::size_t>(vy) * static_cast<std::size_t>(vw) +
             static_cast<std::size_t>(vx);
    };
    auto relaxUndirected = [&](int ax, int ay, int dir_ab, int bx, int by, int dir_ba, double w_edge) {
      const std::size_t va = vid(ax, ay);
      const std::size_t vb = vid(bx, by);
      if (w_edge < adj[va][static_cast<std::size_t>(dir_ab)]) {
        adj[va][static_cast<std::size_t>(dir_ab)] = w_edge;
      }
      if (w_edge < adj[vb][static_cast<std::size_t>(dir_ba)]) {
        adj[vb][static_cast<std::size_t>(dir_ba)] = w_edge;
      }
    };

    const double axial_unit = kCosOctile * res;
    const double diag_unit = kCosOctile * std::sqrt(2.0) * res;
    const double knight_half_unit = 0.5 * kCosOctile * std::sqrt(5.0) * res;

    for (int iy = 0; iy < h; ++iy) {
      for (int ix = 0; ix < w; ++ix) {
        const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(ix);
        if (cell_feasible[cid]) {
          const double w_c = cell_w[cid];
          const double wa = axial_unit * w_c;
          const double wd = diag_unit * w_c;
          relaxUndirected(ix, iy, 0, ix + 1, iy, 1, wa);
          relaxUndirected(ix, iy + 1, 0, ix + 1, iy + 1, 1, wa);
          relaxUndirected(ix, iy, 2, ix, iy + 1, 3, wa);
          relaxUndirected(ix + 1, iy, 2, ix + 1, iy + 1, 3, wa);
          relaxUndirected(ix, iy, 4, ix + 1, iy + 1, 7, wd);
          relaxUndirected(ix + 1, iy, 6, ix, iy + 1, 5, wd);

          if (ix + 1 < w) {
            const std::size_t cid_r = cid + 1u;
            if (cell_feasible[cid_r]) {
              const double wk = knight_half_unit * (w_c + cell_w[cid_r]);
              relaxUndirected(ix, iy, 8, ix + 2, iy + 1, 9, wk);
              relaxUndirected(ix, iy + 1, 10, ix + 2, iy, 11, wk);
            }
          }
          if (iy + 1 < h) {
            const std::size_t cid_u = cid + static_cast<std::size_t>(w);
            if (cell_feasible[cid_u]) {
              const double wk = knight_half_unit * (w_c + cell_w[cid_u]);
              relaxUndirected(ix, iy, 12, ix + 1, iy + 2, 13, wk);
              relaxUndirected(ix + 1, iy, 14, ix, iy + 2, 15, wk);
            }
          }
        } else {
          auto feasW = [&](int cx, int cy, double& w_out) -> bool {
            if (cx < 0 || cx >= w || cy < 0 || cy >= h) return false;
            const std::size_t id = static_cast<std::size_t>(cy) * static_cast<std::size_t>(w) +
                                   static_cast<std::size_t>(cx);
            if (!cell_feasible[id]) return false;
            w_out = cell_w[id];
            return true;
          };
          double w_l = 0.0, w_r = 0.0, w_b = 0.0, w_t = 0.0;
          const bool fl = feasW(ix - 1, iy, w_l);
          const bool fr = feasW(ix + 1, iy, w_r);
          const bool fb = feasW(ix, iy - 1, w_b);
          const bool ft = feasW(ix, iy + 1, w_t);
          if ((fl && fb) || (fr && ft)) {
            double wm = kInf;
            if (fl && fb) wm = std::min(wm, std::min(w_l, w_b));
            if (fr && ft) wm = std::min(wm, std::min(w_r, w_t));
            relaxUndirected(ix + 1, iy, 6, ix, iy + 1, 5, diag_unit * wm);
          }
          if ((fr && fb) || (fl && ft)) {
            double wm = kInf;
            if (fr && fb) wm = std::min(wm, std::min(w_r, w_b));
            if (fl && ft) wm = std::min(wm, std::min(w_l, w_t));
            relaxUndirected(ix, iy, 4, ix + 1, iy + 1, 7, diag_unit * wm);
          }
        }
      }
    }
  }
};

// Continuous C^0 piecewise-linear 4-triangle admissible 2D lower-bound potential U(x, y)
// solved per goal on a prebuilt StaticHeuristicGraph2D.
class VertexHeuristicField2D {
 public:
  void solveFromStaticGraph(
      const StaticHeuristicGraph2D& sg,
      const TraversabilityMap& grid,
      double goal_x,
      double goal_y,
      double goal_radius_m) {
    sg_ = &sg;
    const std::size_t n_verts =
        static_cast<std::size_t>(sg.vw) * static_cast<std::size_t>(sg.vh);
    vert_u_.assign(n_verts, std::numeric_limits<double>::infinity());
    if (sg.w <= 0 || sg.h <= 0 || !std::isfinite(sg.res) || sg.res <= 1e-6) {
      return;
    }

    int gix = 0;
    int giy = 0;
    if (!grid.worldToGrid(goal_x, goal_y, gix, giy)) {
      return;
    }

    auto vid = [&](int vx, int vy) -> std::size_t {
      return static_cast<std::size_t>(vy) * static_cast<std::size_t>(sg.vw) +
             static_cast<std::size_t>(vx);
    };

    using PQItem = std::pair<double, int>;
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
    auto seedVertex = [&](int vx, int vy, double d0) {
      if (vx < 0 || vx >= sg.vw || vy < 0 || vy >= sg.vh) return;
      const std::size_t v = vid(vx, vy);
      if (d0 < vert_u_[v]) {
        vert_u_[v] = d0;
        pq.push({d0, static_cast<int>(v)});
      }
    };
    auto seedCellCorners = [&](int ix, int iy, double d0) {
      if (ix < 0 || ix >= sg.w || iy < 0 || iy >= sg.h) return;
      if (!sg.cell_feasible[static_cast<std::size_t>(iy) * static_cast<std::size_t>(sg.w) +
                            static_cast<std::size_t>(ix)]) {
        return;
      }
      seedVertex(ix, iy, d0);
      seedVertex(ix + 1, iy, d0);
      seedVertex(ix, iy + 1, d0);
      seedVertex(ix + 1, iy + 1, d0);
    };

    const double clean_r_goal = std::isfinite(goal_radius_m) ? std::max(0.0, goal_radius_m) : 0.0;
    const double seed_rad = clean_r_goal + 0.5 * std::sqrt(2.0) * sg.res + 1e-9;
    const int rad_cells = static_cast<int>(std::ceil(seed_rad / sg.res)) + 1;
    std::size_t seeded_count = 0;
    for (int dy = -rad_cells; dy <= rad_cells; ++dy) {
      const int iy = giy + dy;
      if (iy < 0 || iy >= sg.h) continue;
      const double cy = sg.oy + (static_cast<double>(iy) + 0.5) * sg.res;
      for (int dx = -rad_cells; dx <= rad_cells; ++dx) {
        const int ix = gix + dx;
        if (ix < 0 || ix >= sg.w) continue;
        if (!sg.cell_feasible[static_cast<std::size_t>(iy) * static_cast<std::size_t>(sg.w) +
                              static_cast<std::size_t>(ix)]) {
          continue;
        }
        const double cx = sg.ox + (static_cast<double>(ix) + 0.5) * sg.res;
        if (std::hypot(cx - goal_x, cy - goal_y) <= seed_rad) {
          seedCellCorners(ix, iy, 0.0);
          ++seeded_count;
        }
      }
    }
    if (seeded_count == 0u && grid.at(gix, giy).feasible) {
      seedCellCorners(gix, giy, 0.0);
    }

    static constexpr int kVx[16] = {1, -1, 0, 0, 1, 1, -1, -1, 2, -2, 2, -2, 1, -1, -1, 1};
    static constexpr int kVy[16] = {0, 0, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 2, -2, 2, -2};

    while (!pq.empty()) {
      const auto [d, cur] = pq.top();
      pq.pop();
      if (d > vert_u_[static_cast<std::size_t>(cur)] + 1e-12) {
        continue;
      }
      const int vx = cur % sg.vw;
      const int vy = cur / sg.vw;
      const auto& edges = sg.adj[static_cast<std::size_t>(cur)];
      for (int k = 0; k < 16; ++k) {
        const double ew = edges[static_cast<std::size_t>(k)];
        if (!std::isfinite(ew)) continue;
        const int nx = vx + kVx[k];
        const int ny = vy + kVy[k];
        if (nx < 0 || nx >= sg.vw || ny < 0 || ny >= sg.vh) continue;
        const std::size_t nv = vid(nx, ny);
        const double nd = d + ew;
        if (nd + 1e-12 < vert_u_[nv]) {
          vert_u_[nv] = nd;
          pq.push({nd, static_cast<int>(nv)});
        }
      }
    }
  }

  void build(
      const TraversabilityMap& grid,
      double goal_x,
      double goal_y,
      double goal_radius_m,
      bool use_cost_weights,
      bool erode_substep_cost) {
    owned_sg_ = std::make_unique<StaticHeuristicGraph2D>();
    owned_sg_->buildFromGrid(grid, use_cost_weights, erode_substep_cost);
    solveFromStaticGraph(*owned_sg_, grid, goal_x, goal_y, goal_radius_m);
  }

  double evaluate(double x, double y) const {
    if (sg_ == nullptr || sg_->w <= 0 || sg_->h <= 0 || !std::isfinite(x) || !std::isfinite(y)) {
      return std::numeric_limits<double>::infinity();
    }
    const double fx = (x - sg_->ox) / sg_->res;
    const double fy = (y - sg_->oy) / sg_->res;
    const double flx = std::floor(fx);
    const double fly = std::floor(fy);
    if (!(flx >= 0.0 && flx < static_cast<double>(sg_->w) &&
          fly >= 0.0 && fly < static_cast<double>(sg_->h))) {
      return std::numeric_limits<double>::infinity();
    }
    const int ix = static_cast<int>(flx);
    const int iy = static_cast<int>(fly);
    const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(sg_->w) +
                            static_cast<std::size_t>(ix);
    if (!sg_->cell_feasible[cid]) {
      return std::numeric_limits<double>::infinity();
    }

    const auto vid = [&](int vx, int vy) -> std::size_t {
      return static_cast<std::size_t>(vy) * static_cast<std::size_t>(sg_->vw) +
             static_cast<std::size_t>(vx);
    };
    const double u00 = vert_u_[vid(ix, iy)];
    const double u10 = vert_u_[vid(ix + 1, iy)];
    const double u01 = vert_u_[vid(ix, iy + 1)];
    const double u11 = vert_u_[vid(ix + 1, iy + 1)];
    if (!std::isfinite(u00) || !std::isfinite(u10) ||
        !std::isfinite(u01) || !std::isfinite(u11)) {
      return std::numeric_limits<double>::infinity();
    }

    // Helly-theorem-guaranteed center value uc ensuring ||grad U||_2 <= cell_w on all 4 sub-triangles.
    const double w_d = sg_->cell_w[cid] * sg_->res;
    const double wd2 = w_d * w_d;
    const double rb = std::sqrt(std::max(0.0, wd2 - (u10 - u00) * (u10 - u00)));
    const double rt = std::sqrt(std::max(0.0, wd2 - (u11 - u01) * (u11 - u01)));
    const double rl = std::sqrt(std::max(0.0, wd2 - (u01 - u00) * (u01 - u00)));
    const double rr = std::sqrt(std::max(0.0, wd2 - (u11 - u10) * (u11 - u10)));
    const double lo2 = std::max({(u00 + u10) - rb, (u01 + u11) - rt,
                                 (u00 + u01) - rl, (u10 + u11) - rr});
    const double hi2 = std::min({(u00 + u10) + rb, (u01 + u11) + rt,
                                 (u00 + u01) + rl, (u10 + u11) + rr});
    const double helly_eps = 1e-11 * std::max(1.0, w_d);
    const double uc =
        (lo2 <= hi2 + helly_eps) ? (0.25 * (lo2 + hi2)) : (0.25 * (u00 + u10 + u01 + u11));

    const double u = std::clamp(fx - flx, 0.0, 1.0);
    const double v = std::clamp(fy - fly, 0.0, 1.0);
    const double du = u - 0.5;
    const double dv = v - 0.5;

    double val = uc;
    if (dv <= -std::abs(du)) {
      val = uc + (u10 - u00) * du + (2.0 * uc - u00 - u10) * dv;
    } else if (dv >= std::abs(du)) {
      val = uc + (u11 - u01) * du + (u01 + u11 - 2.0 * uc) * dv;
    } else if (du <= -std::abs(dv)) {
      val = uc + (2.0 * uc - u00 - u01) * du + (u01 - u00) * dv;
    } else {
      val = uc + (u10 + u11 - 2.0 * uc) * du + (u11 - u10) * dv;
    }
    return std::max(0.0, val);
  }

 private:
  const StaticHeuristicGraph2D* sg_ = nullptr;
  std::unique_ptr<StaticHeuristicGraph2D> owned_sg_;
  std::vector<double> vert_u_;
};

// O(1)-reset generation-stamped open-addressing hash table for best_g[stateKey].
// Packs 24-bit generation into the upper bits of key (stateKey <= ~2^32) so each slot is 16 bytes,
// and starts at 131,072 slots (2.0 MB, L3-cache resident), growing only when load exceeds 60%.
class FlatBestGTable {
 public:
  void reset() {
    if (slots_.empty()) {
      cap_ = 1u << 17;  // 131,072 slots = 2.0 MB (fits inside 8 MB L3 cache!)
      mask_ = cap_ - 1u;
      slots_.assign(cap_, Slot{0ull, 0.0});
      gen_ = 1ull;
    } else if (gen_ >= ((1ull << 24) - 2ull)) {
      for (auto& s : slots_) s.tag_key = 0ull;
      gen_ = 1ull;
    } else {
      ++gen_;
    }
    gen_tag_ = gen_ << 40;
    size_ = 0u;
  }

  double get(std::int64_t key) const {
    const std::uint64_t target = gen_tag_ | (static_cast<std::uint64_t>(key) & kKeyMask);
    std::size_t idx = hashKey(key) & mask_;
    while (true) {
      const Slot& s = slots_[idx];
      if (s.tag_key == target) {
        return s.g;
      }
      if ((s.tag_key & kGenMask) != gen_tag_) {
        return std::numeric_limits<double>::infinity();
      }
      idx = (idx + 1u) & mask_;
    }
  }

  void set(std::int64_t key, double g_val) {
    if (size_ * 10u >= cap_ * 6u) {
      grow();
    }
    const std::uint64_t target = gen_tag_ | (static_cast<std::uint64_t>(key) & kKeyMask);
    std::size_t idx = hashKey(key) & mask_;
    while (true) {
      Slot& s = slots_[idx];
      if (s.tag_key == target) {
        s.g = g_val;
        return;
      }
      if ((s.tag_key & kGenMask) != gen_tag_) {
        s.tag_key = target;
        s.g = g_val;
        ++size_;
        return;
      }
      idx = (idx + 1u) & mask_;
    }
  }

 private:
  static constexpr std::uint64_t kKeyMask = (1ull << 40) - 1ull;
  static constexpr std::uint64_t kGenMask = ~kKeyMask;

  struct Slot {
    std::uint64_t tag_key;
    double g;
  };

  static std::size_t hashKey(std::int64_t k) {
    return static_cast<std::size_t>(
        (static_cast<std::uint64_t>(k) * 11400714819323198485ULL) >> 32);
  }

  void grow() {
    const std::size_t old_cap = cap_;
    const std::uint64_t old_gen_tag = gen_tag_;
    std::vector<Slot> old_slots = std::move(slots_);
    cap_ = old_cap * 2u;
    mask_ = cap_ - 1u;
    slots_.assign(cap_, Slot{0ull, 0.0});
    gen_ = 1ull;
    gen_tag_ = gen_ << 40;
    size_ = 0u;
    for (std::size_t i = 0; i < old_cap; ++i) {
      if ((old_slots[i].tag_key & kGenMask) == old_gen_tag) {
        const std::int64_t k = static_cast<std::int64_t>(old_slots[i].tag_key & kKeyMask);
        set(k, old_slots[i].g);
      }
    }
  }

  std::vector<Slot> slots_;
  std::size_t cap_ = 0u;
  std::size_t mask_ = 0u;
  std::size_t size_ = 0u;
  std::uint64_t gen_ = 0ull;
  std::uint64_t gen_tag_ = 0ull;
};

double computeTranslationalSubstepPadM(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    const HybridAStarOptions& opts) {
  const double res = terrain.resolution();
  if (!std::isfinite(res) || res <= 1e-6) {
    return 0.0;
  }
  const double xy_res =
      (std::isfinite(opts.xy_resolution) && opts.xy_resolution > 1e-6) ? opts.xy_resolution : res;
  const double base_step = std::isfinite(opts.step_length) ? opts.step_length : 0.0;
  const int yaw_bins = std::max(36, opts.yaw_bins);
  const double yaw_bin_rad = kTwoPi / static_cast<double>(yaw_bins);
  double step_len = std::max(base_step, 1.5 * xy_res);
  if (std::isfinite(vehicle.min_turning_radius) && vehicle.min_turning_radius > 1e-6) {
    step_len = std::max(step_len, std::min(3.0, 1.15 * yaw_bin_rad * vehicle.min_turning_radius));
  }
  const double raw_nsub = std::ceil(step_len / std::max(0.20, 0.5 * res));
  const int nsub = std::max(
      std::max(1, opts.collision_substeps),
      static_cast<int>(std::clamp(raw_nsub, 1.0, 10000.0)));
  return (std::isfinite(step_len) && step_len > 0.0 && nsub > 0)
             ? (step_len / static_cast<double>(nsub))
             : 0.0;
}

// Build Proposition 1 tight admissible 2D lower-bound cost grid for TerraKinSE2 / SinglePlaneSE2:
// (a) Circumscribed-disk morphological min-erosion of terrain penalty layers (+ substep_pad_m for
//     cross-cell substep chords [p_{m-1}, p_m]) + convex-cone normal lower bound alpha_LB so
//     footprint averages never fall below c_LB(x, y) and straddled bumps or V-valleys/diagonal
//     ramps are never falsely blocked.
// (b) Discretization-exact inscribed-disk hard-obstacle & low-canopy blocking:
//     r_in_safe = max(0, 0.5 * min(L~, W~) - (sqrt(2)/2) * res - 0.5 * hypot(dl, dw)).
TraversabilityMap buildAdmissibleLowerBoundGrid(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    const TraversabilityWeights& weights,
    bool check_overhead_clearance,
    bool single_plane_obstacles_only,
    double substep_pad_m) {
  const int W = terrain.width();
  const int H = terrain.height();
  const double res = terrain.resolution();
  TraversabilityMap grid(W, H, res, terrain.originX(), terrain.originY());
  if (W <= 0 || H <= 0 || !std::isfinite(res) || res <= 1e-6) {
    return grid;
  }

  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  std::array<double, 7> surf_mult_lut{};
  for (int sc = 0; sc < 7; ++sc) {
    surf_mult_lut[static_cast<std::size_t>(sc)] =
        vehicle.surfaceMultiplier(static_cast<SurfaceClass>(sc));
  }

  // Exact 4 center-cell hard-rejection conditions checked unconditionally by evaluatePose:
  std::vector<std::uint8_t> hard_blocked(n_cells, 0u);
  std::vector<std::uint8_t> sample_ok(n_cells, 0u);
  std::vector<double> cell_sm(n_cells, std::numeric_limits<double>::infinity());

  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const std::size_t id = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                             static_cast<std::size_t>(ix);
      const auto& tc = terrain.at(ix, iy);
      const bool low_canopy =
          (!single_plane_obstacles_only && check_overhead_clearance &&
           tc.overhead_clearance < vehicle.height);
      if (!tc.valid || tc.has_vertical_obstacle || tc.surface == SurfaceClass::Obstacle ||
          low_canopy) {
        hard_blocked[id] = 1u;
        continue;
      }
      const int sc_idx = static_cast<int>(tc.surface);
      const double sm = (sc_idx >= 0 && sc_idx < 7)
                            ? surf_mult_lut[static_cast<std::size_t>(sc_idx)]
                            : vehicle.surfaceMultiplier(tc.surface);
      if (sm >= weights.forbidden_surface_threshold) {
        continue;
      }
      sample_ok[id] = 1u;
      cell_sm[id] = std::max(1.0, sm);
    }
  }

  int nl = 3;
  int nw = 3;
  double dl = 0.0;
  double dw = 0.0;
  TraversabilityEvaluator::computeFootprintLattice(
      vehicle.length, vehicle.width, res, nl, nw, dl, dw);

  const double clean_substep_pad_m =
      (std::isfinite(substep_pad_m) && substep_pad_m > 0.0) ? substep_pad_m : 0.0;

  // Exact Euclidean circumscribed erosion radius (in grid cells) covering any point in cell (ix,iy)
  // plus cross-cell substep chord displacement delta_s_v plus footprint half-diagonal plus sample
  // cell-center quantization:
  //   R_circ = 0.5 * hypot(L~, W~) + sqrt(2) * res + delta_s_v.
  const double r_circ_m =
      0.5 * std::hypot(std::max(0.0, vehicle.length), std::max(0.0, vehicle.width)) +
      std::sqrt(2.0) * res + clean_substep_pad_m;
  const double r_circ_cells = r_circ_m / res;

  // Since evaluatePose takes max_surface_mult across all footprint samples, the sample nearest local
  // (0, 0) lies within 0.5 * hypot(dl, dw) of q_m, and q_m lies within delta_s_v of [p_{m-1}, p_m],
  // so eroding cell_sm over R_sm = (0.5 * hypot(dl, dw) + sqrt(2) * res + delta_s_v) / res
  // yields a strict lower bound on max_surface_mult across cross-cell substeps.
  const double r_sm_cells =
      (0.5 * std::hypot(dl, dw) + std::sqrt(2.0) * res + clean_substep_pad_m) / res;
  constexpr double kInf = 1e30;

  std::vector<double> min_sm;
  diskWindowMin2D(cell_sm, W, H, r_sm_cells, min_sm);

  if (single_plane_obstacles_only) {
    for (int iy = 0; iy < H; ++iy) {
      for (int ix = 0; ix < W; ++ix) {
        const std::size_t id = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                               static_cast<std::size_t>(ix);
        auto& out = grid.at(ix, iy);
        if (hard_blocked[id] || min_sm[id] >= 0.5 * kInf) {
          out.feasible = false;
          continue;
        }
        out.feasible = true;
        out.cost = std::max(1.0, min_sm[id]);
      }
    }
  } else {
    std::vector<double> f_rough(n_cells, kInf);
    std::vector<double> f_step(n_cells, kInf);
    std::vector<double> f_unc(n_cells, kInf);
    std::vector<double> f_nx(n_cells, kInf);
    std::vector<double> f_neg_nx(n_cells, kInf);
    std::vector<double> f_ny(n_cells, kInf);
    std::vector<double> f_neg_ny(n_cells, kInf);
    std::vector<double> f_neg_nz(n_cells, kInf);

    for (int iy = 0; iy < H; ++iy) {
      for (int ix = 0; ix < W; ++ix) {
        const std::size_t id = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                               static_cast<std::size_t>(ix);
        if (!sample_ok[id]) continue;
        const auto& tc = terrain.at(ix, iy);
        f_rough[id] = std::max(0.0, tc.roughness);
        f_step[id] = std::max(0.0, tc.step_height);
        f_unc[id] = std::max(0.0, tc.uncertainty);

        Eigen::Vector3d n = tc.normal;
        const double nn = n.norm();
        if (std::isfinite(nn) && nn > 1e-9) {
          n /= nn;
          if (n.z() < 0.0) n = -n;
        } else {
          n = Eigen::Vector3d(0.0, 0.0, 1.0);
        }
        f_nx[id] = n.x();
        f_neg_nx[id] = -n.x();
        f_ny[id] = n.y();
        f_neg_ny[id] = -n.y();
        f_neg_nz[id] = -n.z();
      }
    }

    std::vector<double> min_rough, min_step, min_unc;
    std::vector<double> min_nx, min_neg_nx, min_ny, min_neg_ny, min_neg_nz;
    diskWindowMin2D(f_rough, W, H, r_circ_cells, min_rough);
    diskWindowMin2D(f_step, W, H, r_circ_cells, min_step);
    if (std::abs(weights.uncertainty_weight) > 1e-12) {
      diskWindowMin2D(f_unc, W, H, r_circ_cells, min_unc);
    } else {
      min_unc.assign(n_cells, 0.0);
    }
    diskWindowMin2D(f_nx, W, H, r_circ_cells, min_nx);
    diskWindowMin2D(f_neg_nx, W, H, r_circ_cells, min_neg_nx);
    diskWindowMin2D(f_ny, W, H, r_circ_cells, min_ny);
    diskWindowMin2D(f_neg_ny, W, H, r_circ_cells, min_neg_ny);
    diskWindowMin2D(f_neg_nz, W, H, r_circ_cells, min_neg_nz);

    const double max_pitch = std::max(vehicle.maxPitchRad(), 1e-6);
    const double max_roll = std::max(vehicle.effectiveRollLimitRad(), 1e-6);
    // Exact diagonal-safe slope cap: |pitch| <= p_max and |roll| <= r_max implies alpha_LB <= hypot(p_max, r_max).
    const double max_diag_slope = std::hypot(max_pitch, max_roll);

    for (int iy = 0; iy < H; ++iy) {
      for (int ix = 0; ix < W; ++ix) {
        const std::size_t id = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                               static_cast<std::size_t>(ix);
        auto& out = grid.at(ix, iy);
        if (hard_blocked[id] || min_sm[id] >= 0.5 * kInf || min_rough[id] >= 0.5 * kInf) {
          out.feasible = false;
          continue;
        }

        const double mx_lb = std::max({0.0, min_nx[id], min_neg_nx[id]});
        const double my_lb = std::max({0.0, min_ny[id], min_neg_ny[id]});
        const double mz_ub = std::clamp(-min_neg_nz[id], 1e-6, 1.0);
        const double alpha_lb = std::atan(std::hypot(mx_lb, my_lb) / mz_ub);

        if (alpha_lb > max_diag_slope + 1e-9 ||
            min_step[id] > vehicle.max_step_height + 1e-9 ||
            min_rough[id] > vehicle.max_roughness + 1e-9) {
          out.feasible = false;
          continue;
        }

        const double p_ratio = alpha_lb / max_pitch;
        const double r_ratio = alpha_lb / max_roll;
        const double min_slope_term = std::min(0.5 * p_ratio * p_ratio, 0.8 * r_ratio * r_ratio);
        const double step_ratio =
            (vehicle.max_step_height > 1e-9) ? (min_step[id] / vehicle.max_step_height) : 0.0;
        const double rough_ratio =
            (vehicle.max_roughness > 1e-9) ? (min_rough[id] / vehicle.max_roughness) : 0.0;
        const double unc_val = (min_unc[id] < 0.5 * kInf) ? std::max(0.0, min_unc[id]) : 0.0;

        const double geom_lb =
            1.0 +
            weights.slope_weight * min_slope_term +
            weights.roughness_weight * rough_ratio * rough_ratio +
            weights.step_weight * step_ratio * step_ratio +
            weights.uncertainty_weight * unc_val;

        out.feasible = true;
        out.cost = std::max(1.0, min_sm[id] * geom_lb);
      }
    }
  }

  // Proposition 1(b): Discretization-exact inscribed-disk hard-obstacle & low-canopy blocking:
  //   r_in_safe = max(0.0, 0.5 * min(L~, W~) - (sqrt(2)/2) * res - 0.5 * hypot(dl, dw)).
  const double r_in_safe = std::max(
      0.0,
      0.5 * std::min(std::max(0.0, vehicle.length), std::max(0.0, vehicle.width)) -
          0.5 * std::sqrt(2.0) * res - 0.5 * std::hypot(dl, dw));

  if (r_in_safe >= res - 1e-6) {
    const int rad_cells = static_cast<int>(std::floor(r_in_safe / res + 1e-6));
    const double r_sq = (r_in_safe / res) * (r_in_safe / res) + 1e-9;
    std::vector<std::pair<int, int>> offsets;
    for (int dy = -rad_cells; dy <= rad_cells; ++dy) {
      for (int dx = -rad_cells; dx <= rad_cells; ++dx) {
        if (dx == 0 && dy == 0) continue;
        if (static_cast<double>(dx * dx + dy * dy) <= r_sq) {
          offsets.emplace_back(dx, dy);
        }
      }
    }
    if (!offsets.empty()) {
      for (int iy = 0; iy < H; ++iy) {
        for (int ix = 0; ix < W; ++ix) {
          if (!hard_blocked[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                            static_cast<std::size_t>(ix)]) {
            continue;
          }
          for (const auto& [dx, dy] : offsets) {
            const int nx = ix + dx;
            const int ny = iy + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
              grid.at(nx, ny).feasible = false;
            }
          }
        }
      }
    }
  }

  return grid;
}

struct SearchNode {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double g = 0.0;
  double f = 0.0;
  std::int64_t key = -1;
  int parent = -1;
  int dir = 1;          // +1 forward, -1 reverse, 0 rotate-in-place
  int rot_steps = 1;    // number of 5-deg yaw substeps when dir == 0
  double kappa = 0.0;   // curvature (1/m), or total yaw delta (rad) when dir == 0
  double length = 0.0;  // primitive arc length (or rotation arc-equivalent cost length)
};

}  // namespace

std::string toString(HybridAStarMode mode) {
  switch (mode) {
    case HybridAStarMode::StandardBinary:
      return "standard_binary_hybrid_astar";
    case HybridAStarMode::IsotropicTraversability:
      return "isotropic_traversability_hybrid_astar";
    case HybridAStarMode::VehicleScaledIsotropic:
      return "vehicle_scaled_isotropic_hybrid_astar";
    case HybridAStarMode::SinglePlaneSE2:
      return "single_plane_se2_hybrid_astar";
    case HybridAStarMode::TerraKinSE2:
      return "terrakin_se2_hybrid_astar";
  }
  return "terrakin_se2_hybrid_astar";
}

HybridAStarMode hybridAStarModeFromString(const std::string& name) {
  if (name == "standard_binary_hybrid_astar" || name == "StandardBinary" || name == "binary") {
    return HybridAStarMode::StandardBinary;
  }
  if (name == "isotropic_traversability_hybrid_astar" || name == "IsotropicTraversability" ||
      name == "isotropic") {
    return HybridAStarMode::IsotropicTraversability;
  }
  if (name == "vehicle_scaled_isotropic_hybrid_astar" || name == "VehicleScaledIsotropic" ||
      name == "vehicle_isotropic") {
    return HybridAStarMode::VehicleScaledIsotropic;
  }
  if (name == "single_plane_se2_hybrid_astar" || name == "SinglePlaneSE2" ||
      name == "single_plane_se2") {
    return HybridAStarMode::SinglePlaneSE2;
  }
  return HybridAStarMode::TerraKinSE2;
}

TrajectoryAudit auditTrajectory(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    const TraversabilityEvaluator& evaluator,
    const std::vector<StateSE2>& trajectory,
    double sample_spacing_m) {
  TrajectoryAudit audit;
  if (trajectory.empty()) {
    return audit;
  }

  // Densify trajectory along BOTH linear arc length and yaw rotation steps for exact verification.
  std::vector<StateSE2> dense;
  dense.push_back(trajectory.front());
  double total_len = 0.0;
  double total_turn = 0.0;

  const double safe_spacing =
      std::isfinite(sample_spacing_m) ? std::max(sample_spacing_m, 0.05) : 0.25;
  constexpr double kMaxYawStepRad = 5.0 * kPi / 180.0;
  for (std::size_t i = 1; i < trajectory.size(); ++i) {
    const auto& a = trajectory[i - 1];
    const auto& b = trajectory[i];
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.yaw) ||
        !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.yaw)) {
      dense.push_back(b);
      continue;
    }
    const double seg_len = std::hypot(b.x - a.x, b.y - a.y);
    if (!std::isfinite(seg_len)) {
      dense.push_back(b);
      continue;
    }
    const double dyaw = wrapAngle(b.yaw - a.yaw);
    total_len += seg_len;
    total_turn += std::abs(dyaw);

    const double raw_sub_xy = std::ceil(seg_len / safe_spacing);
    const double raw_sub_yaw = std::ceil(std::abs(dyaw) / kMaxYawStepRad);
    const int n_sub = static_cast<int>(
        std::clamp(std::max(raw_sub_xy, raw_sub_yaw), 1.0, 100000.0));
    for (int k = 1; k <= n_sub; ++k) {
      const double t = static_cast<double>(k) / static_cast<double>(n_sub);
      StateSE2 s;
      s.x = a.x + t * (b.x - a.x);
      s.y = a.y + t * (b.y - a.y);
      s.yaw = wrapAngle(a.yaw + t * dyaw);
      s.speed = a.speed + t * (b.speed - a.speed);
      dense.push_back(s);
    }
  }

  audit.path_length_m = total_len;
  audit.aol_rad_per_m = (total_len > 1e-6) ? (total_turn / total_len) : 0.0;
  audit.total_poses = dense.size();
  audit.min_belly_clearance_m = vehicle.ground_clearance;

  double pitch_sq_sum = 0.0;
  double roll_sq_sum = 0.0;
  std::size_t attitude_cnt = 0;

  for (std::size_t i = 0; i < dense.size(); ++i) {
    const auto pt = evaluator.evaluatePose(terrain, vehicle, dense[i].x, dense[i].y, dense[i].yaw);
    const auto lf_idx = static_cast<std::size_t>(pt.limiting_factor);
    if (lf_idx < audit.limiting_counts.size()) {
      ++audit.limiting_counts[lf_idx];
    }

    const double ds =
        (i > 0) ? std::hypot(dense[i].x - dense[i - 1].x, dense[i].y - dense[i - 1].y) : 0.0;
    if (pt.feasible) {
      ++audit.feasible_poses;
      audit.integrated_true_cost += pt.cost * ds;
    } else {
      ++audit.infeasible_poses;
    }

    // Only accumulate pitch/roll/roughness/belly statistics on poses where evaluatePose
    // reached attitude computation (excludes early rejections where pitch_rad/roll_rad stayed 0).
    if (pt.limiting_factor != LimitingFactor::InvalidTerrain &&
        pt.limiting_factor != LimitingFactor::VerticalObstacle &&
        pt.limiting_factor != LimitingFactor::ObstacleSurface &&
        pt.limiting_factor != LimitingFactor::OverheadClearanceExceeded &&
        pt.limiting_factor != LimitingFactor::SurfaceForbidden &&
        pt.limiting_factor != LimitingFactor::SlopeExceeded) {
      const double p_deg = std::abs(pt.pitch_rad) * kRadToDeg;
      const double r_deg = std::abs(pt.roll_rad) * kRadToDeg;
      audit.max_abs_pitch_deg = std::max(audit.max_abs_pitch_deg, p_deg);
      audit.max_abs_roll_deg = std::max(audit.max_abs_roll_deg, r_deg);
      pitch_sq_sum += p_deg * p_deg;
      roll_sq_sum += r_deg * r_deg;
      ++attitude_cnt;
      audit.max_step_m = std::max(audit.max_step_m, pt.max_step);
      audit.max_roughness_m = std::max(audit.max_roughness_m, pt.max_roughness);
      if (std::isfinite(pt.min_belly_clearance)) {
        audit.min_belly_clearance_m = std::min(audit.min_belly_clearance_m, pt.min_belly_clearance);
      }
    }
  }

  audit.feasible_ratio =
      (audit.total_poses > 0)
          ? (static_cast<double>(audit.feasible_poses) / static_cast<double>(audit.total_poses))
          : 0.0;
  if (attitude_cnt > 0) {
    audit.rms_pitch_deg = std::sqrt(pitch_sq_sum / static_cast<double>(attitude_cnt));
    audit.rms_roll_deg = std::sqrt(roll_sq_sum / static_cast<double>(attitude_cnt));
  }
  return audit;
}

HybridAStarPlanner::HybridAStarPlanner(HybridAStarOptions options)
    : options_(std::move(options)) {}

std::string HybridAStarPlanner::name() const {
  return toString(options_.mode);
}

double HybridAStarPlanner::computeNeutralCorridorDistance2D(
    const TerrainMap& terrain,
    double start_x,
    double start_y,
    double goal_x,
    double goal_y) {
  if (!std::isfinite(start_x) || !std::isfinite(start_y) ||
      !std::isfinite(goal_x) || !std::isfinite(goal_y)) {
    return 0.0;
  }
  const double euclid = std::hypot(goal_x - start_x, goal_y - start_y);
  const int W = terrain.width();
  const int H = terrain.height();
  const double res = terrain.resolution();
  if (W <= 0 || H <= 0 || !std::isfinite(res) || res <= 1e-6) {
    return euclid;
  }
  int six = 0, siy = 0, gix = 0, giy = 0;
  if (!terrain.worldToGrid(start_x, start_y, six, siy) ||
      !terrain.worldToGrid(goal_x, goal_y, gix, giy)) {
    return euclid;
  }
  const std::size_t n = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  auto walkable = [&](int ix, int iy) -> bool {
    const auto& tc = terrain.at(ix, iy);
    return tc.valid && !tc.has_vertical_obstacle && tc.surface != SurfaceClass::Obstacle;
  };
  if (!walkable(six, siy) || !walkable(gix, giy)) {
    return euclid;
  }

  std::vector<double> g_score(n, std::numeric_limits<double>::infinity());
  auto hOctile = [&](int ix, int iy) -> double {
    const double dx = static_cast<double>(std::abs(ix - gix));
    const double dy = static_cast<double>(std::abs(iy - giy));
    const double mn = std::min(dx, dy);
    const double mx = std::max(dx, dy);
    return (mn * std::sqrt(2.0) + (mx - mn)) * res;
  };
  using PQItem = std::pair<double, int>;
  std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
  const int s_id = siy * W + six;
  const int g_id = giy * W + gix;
  g_score[static_cast<std::size_t>(s_id)] = 0.0;
  pq.push({hOctile(six, siy), s_id});

  static constexpr int kDx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  static constexpr int kDy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const double kStep8[8] = {res, res, res, res, res * std::sqrt(2.0), res * std::sqrt(2.0),
                            res * std::sqrt(2.0), res * std::sqrt(2.0)};

  while (!pq.empty()) {
    const auto [f_cur, cur] = pq.top();
    pq.pop();
    if (cur == g_id) {
      return std::max(euclid, g_score[static_cast<std::size_t>(g_id)]);
    }
    const int cx = cur % W;
    const int cy = cur / W;
    const double gc = g_score[static_cast<std::size_t>(cur)];
    if (f_cur > gc + hOctile(cx, cy) + 1e-9) continue;
    for (int k = 0; k < 8; ++k) {
      const int nx = cx + kDx8[k];
      const int ny = cy + kDy8[k];
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      if (!walkable(nx, ny)) continue;
      if (k >= 4 && (!walkable(nx, cy) || !walkable(cx, ny))) continue;
      const double ng = gc + kStep8[k];
      const int nid = ny * W + nx;
      if (ng + 1e-12 < g_score[static_cast<std::size_t>(nid)]) {
        g_score[static_cast<std::size_t>(nid)] = ng;
        pq.push({ng + hOctile(nx, ny), nid});
      }
    }
  }
  return euclid;
}

TraversabilityMap HybridAStarPlanner::buildLowerBoundGrid(
    const TerrainMap& terrain,
    const VehicleModel& vehicle) const {
  const TraversabilityEvaluator evaluator(options_.traversability_weights);
  VehicleModel plan_vehicle = vehicle;
  const double fmargin =
      (std::isfinite(options_.footprint_margin_m) && options_.footprint_margin_m > 0.0)
          ? options_.footprint_margin_m
          : 0.0;
  if (fmargin > 0.0) {
    plan_vehicle.length += 2.0 * fmargin;
    plan_vehicle.width += 2.0 * fmargin;
  }
  if (options_.mode == HybridAStarMode::StandardBinary) {
    return evaluator.evaluateBinaryObstacle(terrain, 0.5 * plan_vehicle.width);
  }
  if (options_.mode == HybridAStarMode::IsotropicTraversability) {
    ReferenceIsotropicOptions ropts = options_.reference_options;
    if (fmargin > 0.0) ropts.inflation_radius_m += fmargin;
    return evaluator.evaluateReferenceIsotropic(terrain, ropts);
  }
  if (options_.mode == HybridAStarMode::VehicleScaledIsotropic) {
    return evaluator.evaluateVehicleScaledIsotropic(terrain, plan_vehicle, 0.5 * plan_vehicle.width);
  }
  const double substep_pad_m = computeTranslationalSubstepPadM(terrain, vehicle, options_);
  if (options_.mode == HybridAStarMode::SinglePlaneSE2) {
    return buildAdmissibleLowerBoundGrid(
        terrain, plan_vehicle, options_.traversability_weights,
        /*check_overhead_clearance=*/false, /*single_plane_obstacles_only=*/true,
        substep_pad_m);
  }
  return buildAdmissibleLowerBoundGrid(
      terrain, plan_vehicle, options_.traversability_weights,
      options_.check_overhead_clearance, /*single_plane_obstacles_only=*/false,
      substep_pad_m);
}

std::vector<double> HybridAStarPlanner::evaluateHeuristicBatch(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    const PlanRequest& request,
    const std::vector<std::pair<double, double>>& query_xy) const {
  std::vector<double> out(query_xy.size(), std::numeric_limits<double>::infinity());
  const double r_goal =
      std::isfinite(options_.goal_xy_tolerance) ? std::max(0.0, options_.goal_xy_tolerance) : 0.0;
  const bool pure_euclid =
      (options_.mode == HybridAStarMode::TerraKinSE2 && !options_.use_anisotropic_heuristic);
  if (pure_euclid) {
    for (std::size_t i = 0; i < query_xy.size(); ++i) {
      out[i] = std::max(
          0.0,
          std::hypot(request.goal.x - query_xy[i].first, request.goal.y - query_xy[i].second) -
              r_goal);
    }
    return out;
  }
  const TraversabilityMap mode_grid = buildLowerBoundGrid(terrain, vehicle);
  const bool use_cost_heuristic = (options_.mode != HybridAStarMode::StandardBinary);
  const bool erode_substep_cost =
      (options_.mode == HybridAStarMode::IsotropicTraversability ||
       options_.mode == HybridAStarMode::VehicleScaledIsotropic);
  VertexHeuristicField2D hfield;
  hfield.build(
      mode_grid, request.goal.x, request.goal.y, r_goal, use_cost_heuristic, erode_substep_cost);
  for (std::size_t i = 0; i < query_xy.size(); ++i) {
    const double x = query_xy[i].first;
    const double y = query_xy[i].second;
    const double euclid_lb =
        std::max(0.0, std::hypot(request.goal.x - x, request.goal.y - y) - r_goal);
    const double d2 = hfield.evaluate(x, y);
    out[i] = std::isfinite(d2) ? std::max(euclid_lb, d2)
                               : std::numeric_limits<double>::infinity();
  }
  return out;
}

PlanResult HybridAStarPlanner::plan(
    const TerrainMap& terrain,
    const TraversabilityMap& /*traversability*/,
    const VehicleModel& vehicle,
    const PlanRequest& request) const {
  const auto t0 = std::chrono::steady_clock::now();
  last_expanded_nodes_ = 0;
  last_effective_max_expansions_ = options_.max_expansions;

  PlanResult result;
  if (terrain.width() <= 0 || terrain.height() <= 0 ||
      !std::isfinite(terrain.resolution()) || terrain.resolution() <= 1e-6 ||
      !std::isfinite(terrain.originX()) || !std::isfinite(terrain.originY()) ||
      !std::isfinite(options_.xy_resolution) || options_.xy_resolution <= 1e-6 ||
      !std::isfinite(options_.step_length) ||
      !std::isfinite(request.start.x) || !std::isfinite(request.start.y) ||
      !std::isfinite(request.start.yaw) || !std::isfinite(request.goal.x) ||
      !std::isfinite(request.goal.y) ||
      (!options_.goal_ignore_yaw && !std::isfinite(request.goal.yaw))) {
    result.message = "Invalid terrain map, xy_resolution, or non-finite start/goal state.";
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }

  // Planner-independent distance-scaled common expansion budget shared across all planners.
  std::size_t effective_max_expansions = options_.max_expansions;
  if (options_.distance_scaled_budget) {
    const double d_2d =
        (std::isfinite(request.reference_corridor_dist_m) &&
         request.reference_corridor_dist_m > 0.0)
            ? request.reference_corridor_dist_m
            : computeNeutralCorridorDistance2D(
                  terrain, request.start.x, request.start.y, request.goal.x, request.goal.y);
    const double scaled = 45000.0 + 750.0 * std::clamp(d_2d, 0.0, 1000.0);
    effective_max_expansions = std::clamp<std::size_t>(
        static_cast<std::size_t>(scaled), 45000u, 150000u);
  }
  last_effective_max_expansions_ = effective_max_expansions;

  const TraversabilityEvaluator evaluator(options_.traversability_weights);

  // Build planning-only vehicle geometry inflated by explicit footprint_margin_m.
  // Kinematics (wheelbase, min_turning_radius) remain identical to the physical vehicle.
  VehicleModel plan_vehicle = vehicle;
  const double fmargin =
      (std::isfinite(options_.footprint_margin_m) && options_.footprint_margin_m > 0.0)
          ? options_.footprint_margin_m
          : 0.0;
  if (fmargin > 0.0) {
    plan_vehicle.length += 2.0 * fmargin;
    plan_vehicle.width += 2.0 * fmargin;
  }

  const bool pure_euclid_heuristic =
      (options_.mode == HybridAStarMode::TerraKinSE2 && !options_.use_anisotropic_heuristic);

  // Compact L3-cache-resident active-road representation:
  //   terra_idx_grid[fid] == 0 -> infeasible (!ok_terra); > 0 -> 1-based index into active_terra (~1.5 MB).
  struct HotTerraCell {
    double nx = 0.0;
    double ny = 0.0;
    double nz = 1.0;
    double step = 0.0;
    double rough = 0.0;
    double max_cell_z = 0.0;
    double sm = 1.0;
    double unc = 0.0;
  };
  struct ElevPoseCell {
    double elevation = 0.0;
    double nx = 0.0;
    double ny = 0.0;
    double nz = 1.0;
    double rough = 0.0;
    double sm = 1.0;
    std::uint8_t valid = 0u;
    std::uint8_t ok_single = 0u;
    std::uint8_t tilted = 0u;
  };

  struct PrecomputedPlannerMap {
    std::uint64_t cache_sig = 0ull;
    TraversabilityMap mode_grid;
    StaticHeuristicGraph2D static_hgraph;
    bool has_hgraph = false;
    double min_possible_cell_cost = 1.0;
    int fast_nl = 3;
    int fast_nw = 3;
    double fast_dl = 0.0;
    double fast_dw = 0.0;
    std::vector<std::uint32_t> terra_idx_grid;
    std::vector<HotTerraCell> active_terra;
    std::vector<ElevPoseCell> elev_cells;
    std::vector<std::pair<double, double>> ellipse_pts;
    std::array<std::pair<double, double>, 8> terra_perim_pts{};
    std::vector<std::pair<double, double>> single_perim_pts;
    double ellipse_sum_lx2 = 0.0;
    double ellipse_sum_ly2 = 0.0;
  };

  auto hashMix64 = [](std::uint64_t& h, std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  auto hashDouble = [&](std::uint64_t& h, double d) {
    std::uint64_t bits = 0ull;
    std::memcpy(&bits, &d, sizeof(double));
    hashMix64(h, bits);
  };

  std::uint64_t sig = 14695981039346656037ULL;
  hashMix64(sig, static_cast<std::uint64_t>(terrain.width()));
  hashMix64(sig, static_cast<std::uint64_t>(terrain.height()));
  hashDouble(sig, terrain.resolution());
  hashDouble(sig, terrain.originX());
  hashDouble(sig, terrain.originY());
  for (const TerrainCell& tc : terrain.cells()) {
    hashDouble(sig, tc.elevation);
    hashDouble(sig, tc.normal.x());
    hashDouble(sig, tc.normal.y());
    hashDouble(sig, tc.normal.z());
    hashDouble(sig, tc.slope_rad);
    hashDouble(sig, tc.roughness);
    hashDouble(sig, tc.step_height);
    hashDouble(sig, tc.uncertainty);
    hashDouble(sig, tc.overhead_clearance);
    const std::uint64_t packed_flags =
        (static_cast<std::uint64_t>(static_cast<std::uint8_t>(tc.surface)) << 2) |
        (tc.has_vertical_obstacle ? 2ull : 0ull) |
        (tc.valid ? 1ull : 0ull);
    hashMix64(sig, packed_flags);
  }
  const double substep_pad_m = computeTranslationalSubstepPadM(terrain, vehicle, options_);
  hashDouble(sig, substep_pad_m);
  hashDouble(sig, options_.step_length);
  hashDouble(sig, options_.xy_resolution);
  hashMix64(sig, static_cast<std::uint64_t>(options_.yaw_bins));
  hashMix64(sig, static_cast<std::uint64_t>(options_.collision_substeps));
  hashDouble(sig, plan_vehicle.min_turning_radius);
  hashMix64(sig, static_cast<std::uint64_t>(options_.mode));
  hashMix64(sig, options_.check_overhead_clearance ? 1ull : 0ull);
  hashMix64(sig, options_.check_belly_clearance ? 1ull : 0ull);
  hashMix64(sig, pure_euclid_heuristic ? 1ull : 0ull);
  hashDouble(sig, plan_vehicle.length);
  hashDouble(sig, plan_vehicle.width);
  hashDouble(sig, plan_vehicle.height);
  hashDouble(sig, plan_vehicle.wheelbase);
  hashDouble(sig, plan_vehicle.track_width);
  hashDouble(sig, plan_vehicle.ground_clearance);
  hashDouble(sig, plan_vehicle.maxPitchRad());
  hashDouble(sig, plan_vehicle.effectiveRollLimitRad());
  hashDouble(sig, plan_vehicle.max_step_height);
  hashDouble(sig, plan_vehicle.max_roughness);
  for (int sc = 0; sc < 7; ++sc) {
    hashDouble(sig, plan_vehicle.surfaceMultiplier(static_cast<SurfaceClass>(sc)));
  }
  hashDouble(sig, options_.traversability_weights.slope_weight);
  hashDouble(sig, options_.traversability_weights.roughness_weight);
  hashDouble(sig, options_.traversability_weights.step_weight);
  hashDouble(sig, options_.traversability_weights.uncertainty_weight);
  hashDouble(sig, options_.traversability_weights.belly_clearance_weight);
  hashDouble(sig, options_.traversability_weights.forbidden_surface_threshold);
  hashDouble(sig, options_.reference_options.c_max);
  hashDouble(sig, options_.reference_options.ref_max_slope_deg);
  hashDouble(sig, options_.reference_options.ref_max_step_m);
  hashDouble(sig, options_.reference_options.ref_max_roughness_m);
  hashDouble(sig, options_.reference_options.inflation_radius_m);
  hashDouble(sig, fmargin);

  static std::mutex s_cache_mtx;
  static std::vector<std::shared_ptr<const PrecomputedPlannerMap>> s_cache_ring;
  std::shared_ptr<const PrecomputedPlannerMap> pmap;
  {
    std::lock_guard<std::mutex> lk(s_cache_mtx);
    for (const auto& entry : s_cache_ring) {
      if (entry && entry->cache_sig == sig) {
        pmap = entry;
        break;
      }
    }
  }

  if (!pmap) {
    auto built = std::make_shared<PrecomputedPlannerMap>();
    built->cache_sig = sig;
    if (!pure_euclid_heuristic) {
      built->mode_grid = buildLowerBoundGrid(terrain, vehicle);
      const bool use_cost_heuristic = (options_.mode != HybridAStarMode::StandardBinary);
      const bool erode_substep_cost =
          (options_.mode == HybridAStarMode::IsotropicTraversability ||
           options_.mode == HybridAStarMode::VehicleScaledIsotropic);
      built->static_hgraph.buildFromGrid(built->mode_grid, use_cost_heuristic, erode_substep_cost);
      built->has_hgraph = true;
    } else if (options_.mode != HybridAStarMode::TerraKinSE2 &&
               options_.mode != HybridAStarMode::SinglePlaneSE2) {
      built->mode_grid = buildLowerBoundGrid(terrain, vehicle);
    }

    built->min_possible_cell_cost = 1.0;
    for (int sc = 0; sc < 7; ++sc) {
      const double sm = plan_vehicle.surfaceMultiplier(static_cast<SurfaceClass>(sc));
      if (std::isfinite(sm) && sm > 0.0) {
        built->min_possible_cell_cost = std::min(built->min_possible_cell_cost, sm);
      }
    }
    if (options_.mode == HybridAStarMode::StandardBinary ||
        options_.mode == HybridAStarMode::IsotropicTraversability) {
      built->min_possible_cell_cost = 1.0;
    }

    if (options_.mode == HybridAStarMode::TerraKinSE2 ||
        options_.mode == HybridAStarMode::SinglePlaneSE2) {
      const int tw_b = terrain.width();
      const int th_b = terrain.height();
      const double res_b = terrain.resolution();
      TraversabilityEvaluator::computeFootprintLattice(
          plan_vehicle.length, plan_vehicle.width, res_b,
          built->fast_nl, built->fast_nw, built->fast_dl, built->fast_dw);

      const double hl = 0.5 * plan_vehicle.length;
      const double hw = 0.5 * plan_vehicle.width;
      const int ml = built->fast_nl / 2;
      const int mw = built->fast_nw / 2;
      const std::array<std::pair<int, int>, 8> t_ij = {{
          {0, 0}, {0, built->fast_nw - 1}, {built->fast_nl - 1, 0}, {built->fast_nl - 1, built->fast_nw - 1},
          {0, mw}, {built->fast_nl - 1, mw}, {ml, 0}, {ml, built->fast_nw - 1}}};
      for (std::size_t bi = 0; bi < 8u; ++bi) {
        built->terra_perim_pts[bi] = {
            -hl + static_cast<double>(t_ij[bi].first) * built->fast_dl,
            -hw + static_cast<double>(t_ij[bi].second) * built->fast_dw};
      }

      const double inv_hl_e = 1.0 / std::max(0.05, hl);
      const double inv_hw_e = 1.0 / std::max(0.05, hw);
      for (int il = 0; il < built->fast_nl; ++il) {
        const double lx = -std::max(0.05, hl) + static_cast<double>(il) * built->fast_dl;
        const double nlx = lx * inv_hl_e;
        for (int iw = 0; iw < built->fast_nw; ++iw) {
          const double ly = -std::max(0.05, hw) + static_cast<double>(iw) * built->fast_dw;
          const double nly = ly * inv_hw_e;
          if (nlx * nlx + nly * nly <= 1.0 + 1e-9) {
            built->ellipse_pts.emplace_back(lx, ly);
            built->ellipse_sum_lx2 += lx * lx;
            built->ellipse_sum_ly2 += ly * ly;
            if (nlx * nlx + nly * nly >= 0.55) {
              built->single_perim_pts.emplace_back(lx, ly);
            }
          }
        }
      }
      if (built->single_perim_pts.size() > 8u) {
        std::vector<std::pair<double, double>> sub8;
        sub8.reserve(8);
        for (std::size_t k = 0; k < 8u; ++k) {
          sub8.push_back(built->single_perim_pts[(k * built->single_perim_pts.size()) / 8u]);
        }
        built->single_perim_pts = std::move(sub8);
      }

      const std::size_t n_tc = static_cast<std::size_t>(tw_b) * static_cast<std::size_t>(th_b);
      built->terra_idx_grid.assign(n_tc, 0u);
      built->active_terra.reserve(n_tc / 6u + 64u);
      built->active_terra.push_back(HotTerraCell{});  // index 0 sentinel
      built->elev_cells.resize(n_tc);
      std::array<double, 7> sm_lut{};
      for (int sc = 0; sc < 7; ++sc) {
        sm_lut[static_cast<std::size_t>(sc)] =
            plan_vehicle.surfaceMultiplier(static_cast<SurfaceClass>(sc));
      }
      const auto& tcells = terrain.cells();
      for (std::size_t id = 0; id < n_tc; ++id) {
        const TerrainCell& tc = tcells[id];
        ElevPoseCell& ec = built->elev_cells[id];
        ec.valid = tc.valid ? 1u : 0u;
        if (!tc.valid) continue;
        ec.elevation = tc.elevation;
        ec.nx = tc.normal.x();
        ec.ny = tc.normal.y();
        ec.nz = tc.normal.z();
        ec.tilted = (ec.nz > 1e-3 && (std::abs(ec.nx) > 1e-12 || std::abs(ec.ny) > 1e-12)) ? 1u : 0u;
        ec.rough = tc.roughness;
        if (tc.has_vertical_obstacle || tc.surface == SurfaceClass::Obstacle) {
          continue;
        }
        const int sc_i = static_cast<int>(tc.surface);
        const double sm = (sc_i >= 0 && sc_i < 7)
                              ? sm_lut[static_cast<std::size_t>(sc_i)]
                              : plan_vehicle.surfaceMultiplier(tc.surface);
        if (sm >= options_.traversability_weights.forbidden_surface_threshold) {
          continue;
        }
        ec.sm = sm;
        ec.ok_single = 1u;
        if (options_.check_overhead_clearance && tc.overhead_clearance < plan_vehicle.height) {
          continue;
        }
        if (tc.step_height > plan_vehicle.max_step_height ||
            tc.roughness > plan_vehicle.max_roughness) {
          continue;
        }
        HotTerraCell hc;
        hc.nx = ec.nx;
        hc.ny = ec.ny;
        hc.nz = ec.nz;
        hc.step = tc.step_height;
        hc.rough = tc.roughness;
        hc.max_cell_z =
            (ec.tilted != 0u)
                ? (ec.elevation + 0.5 * res_b * (std::abs(ec.nx) + std::abs(ec.ny)) / ec.nz + 1e-12)
                : ec.elevation;
        hc.sm = sm;
        hc.unc = tc.uncertainty;
        built->terra_idx_grid[id] = static_cast<std::uint32_t>(built->active_terra.size());
        built->active_terra.push_back(hc);
      }
    }

    {
      std::lock_guard<std::mutex> lk(s_cache_mtx);
      if (s_cache_ring.size() >= 12u) {
        s_cache_ring.erase(s_cache_ring.begin());
      }
      s_cache_ring.push_back(built);
    }
    pmap = std::move(built);
  }

  const TraversabilityMap& mode_grid = pmap->mode_grid;
  VertexHeuristicField2D hfield;
  const double r_goal =
      std::isfinite(options_.goal_xy_tolerance) ? std::max(0.0, options_.goal_xy_tolerance) : 0.0;

  if (!pure_euclid_heuristic && pmap->has_hgraph) {
    hfield.solveFromStaticGraph(
        pmap->static_hgraph, mode_grid, request.goal.x, request.goal.y, r_goal);
  }

  const int tw_fast = terrain.width();
  const int th_fast = terrain.height();
  const double res_fast = terrain.resolution();
  const double inv_res_fast = 1.0 / res_fast;
  const double ox_fast = terrain.originX();
  const double oy_fast = terrain.originY();
  const double min_possible_cell_cost = pmap->min_possible_cell_cost;
  const int fast_nl = pmap->fast_nl;
  const int fast_nw = pmap->fast_nw;
  const double fast_dl = pmap->fast_dl;
  const double fast_dw = pmap->fast_dw;
  const std::uint32_t* terra_idx_ptr = pmap->terra_idx_grid.data();
  const HotTerraCell* active_terra_ptr = pmap->active_terra.data();
  const ElevPoseCell* elev_cells_ptr = pmap->elev_cells.data();
  const double fast_half_l = 0.5 * plan_vehicle.length;
  const double fast_half_w = 0.5 * plan_vehicle.width;
  const double fast_lx0 = -fast_half_l;
  const double fast_ly0 = -fast_half_w;
  const double fast_max_pitch = plan_vehicle.maxPitchRad();
  const double fast_max_roll = plan_vehicle.effectiveRollLimitRad();
  const double fast_wb_half = 0.5 * std::min(plan_vehicle.wheelbase, plan_vehicle.length);
  const double fast_tw_half = 0.5 * std::min(plan_vehicle.track_width, plan_vehicle.width);
  const double tw_fast_d = static_cast<double>(tw_fast);
  const double th_fast_d = static_cast<double>(th_fast);
  const auto& w_cfg = options_.traversability_weights;
  const bool use_unc_w = (std::abs(w_cfg.uncertainty_weight) > 1e-12);

  auto fastCellOkTerra = [&](double wx, double wy) -> bool {
    const double fx = (wx - ox_fast) * inv_res_fast;
    const double fy = (wy - oy_fast) * inv_res_fast;
    if (!(fx >= 0.0 && fx < tw_fast_d && fy >= 0.0 && fy < th_fast_d)) {
      return false;
    }
    const std::size_t id =
        static_cast<std::size_t>(static_cast<int>(fy)) * static_cast<std::size_t>(tw_fast) +
        static_cast<std::size_t>(static_cast<int>(fx));
    return terra_idx_ptr[id] != 0u;
  };

  auto fastCellOkSingle = [&](double wx, double wy) -> bool {
    const double fx = (wx - ox_fast) * inv_res_fast;
    const double fy = (wy - oy_fast) * inv_res_fast;
    if (!(fx >= 0.0 && fx < tw_fast_d && fy >= 0.0 && fy < th_fast_d)) {
      return false;
    }
    const std::size_t id =
        static_cast<std::size_t>(static_cast<int>(fy)) * static_cast<std::size_t>(tw_fast) +
        static_cast<std::size_t>(static_cast<int>(fx));
    return elev_cells_ptr[id].ok_single != 0u;
  };

  auto fastSampleElev = [&](const ElevPoseCell& ec, int ix, int iy, double wx, double wy) -> double {
    if (ec.tilted != 0u) {
      const double cx = ox_fast + (static_cast<double>(ix) + 0.5) * res_fast;
      const double cy = oy_fast + (static_cast<double>(iy) + 0.5) * res_fast;
      return ec.elevation - (ec.nx * (wx - cx) + ec.ny * (wy - cy)) / ec.nz;
    }
    return ec.elevation;
  };

  auto evalState = [&](double x, double y, double yaw, double& cost_out) -> bool {
    if (options_.mode == HybridAStarMode::TerraKinSE2) {
      const double cfx = (x - ox_fast) * inv_res_fast;
      const double cfy = (y - oy_fast) * inv_res_fast;
      if (!(cfx >= 0.0 && cfx < tw_fast_d && cfy >= 0.0 && cfy < th_fast_d)) {
        return false;
      }
      const std::size_t cid =
          static_cast<std::size_t>(static_cast<int>(cfy)) * static_cast<std::size_t>(tw_fast) +
          static_cast<std::size_t>(static_cast<int>(cfx));
      if (terra_idx_ptr[cid] == 0u) return false;

      const double c_yaw = std::cos(yaw);
      const double s_yaw = std::sin(yaw);
      // 8-point perimeter gate (4 corners + 4 mid-edges): also proves all 4 corners lie strictly
      // inside [0, tw_fast) x [0, th_fast), so every convex interior lattice point is in-bounds!
      for (const auto& [plx, ply] : pmap->terra_perim_pts) {
        if (!fastCellOkTerra(x + c_yaw * plx - s_yaw * ply, y + s_yaw * plx + c_yaw * ply)) {
          return false;
        }
      }

      bool wheels_ok = false;
      double z0 = 0.0;
      double ax = 0.0;
      double ay = 0.0;
      if (options_.check_belly_clearance) {
        const std::array<std::pair<double, double>, 4> wloc = {{
            {+fast_wb_half, +fast_tw_half},
            {+fast_wb_half, -fast_tw_half},
            {-fast_wb_half, +fast_tw_half},
            {-fast_wb_half, -fast_tw_half}}};
        double wz[4];
        wheels_ok = true;
        for (std::size_t k = 0; k < 4u; ++k) {
          const double wwx = x + c_yaw * wloc[k].first - s_yaw * wloc[k].second;
          const double wwy = y + s_yaw * wloc[k].first + c_yaw * wloc[k].second;
          const double fx = (wwx - ox_fast) * inv_res_fast;
          const double fy = (wwy - oy_fast) * inv_res_fast;
          if (!(fx >= 0.0 && fx < tw_fast_d && fy >= 0.0 && fy < th_fast_d)) {
            wheels_ok = false;
            break;
          }
          const int wix = static_cast<int>(fx);
          const int wiy = static_cast<int>(fy);
          const ElevPoseCell& wec =
              elev_cells_ptr[static_cast<std::size_t>(wiy) * static_cast<std::size_t>(tw_fast) +
                             static_cast<std::size_t>(wix)];
          if (!wec.valid) {
            wheels_ok = false;
            break;
          }
          wz[k] = fastSampleElev(wec, wix, wiy, wwx, wwy);
        }
        if (wheels_ok) {
          z0 = 0.25 * (wz[0] + wz[1] + wz[2] + wz[3]);
          ax = (fast_wb_half > 1e-6)
                   ? ((0.5 * (wz[0] + wz[1]) - 0.5 * (wz[2] + wz[3])) / (2.0 * fast_wb_half))
                   : 0.0;
          ay = (fast_tw_half > 1e-6)
                   ? ((0.5 * (wz[0] + wz[2]) - 0.5 * (wz[1] + wz[3])) / (2.0 * fast_tw_half))
                   : 0.0;
        }
      }

      double step_sum = 0.0;
      double rough_sum = 0.0;
      double max_sm = 1.0;
      double unc_sum = 0.0;
      double nsum_x = 0.0;
      double nsum_y = 0.0;
      double nsum_z = 0.0;
      double min_belly = plan_vehicle.ground_clearance;
      double max_protrusion_seen = 0.0;
      const int sample_cnt = fast_nl * fast_nw;

      const double step_wx = -s_yaw * fast_dw;
      const double step_wy = c_yaw * fast_dw;

      for (int il = 0; il < fast_nl; ++il) {
        const double lx = fast_lx0 + static_cast<double>(il) * fast_dl;
        const double z_sup_base = z0 + ax * lx;
        double ly = fast_ly0;
        double wx = x + c_yaw * lx - s_yaw * ly;
        double wy = y + s_yaw * lx + c_yaw * ly;
        for (int iw = 0; iw < fast_nw; ++iw, ly += fast_dw, wx += step_wx, wy += step_wy) {
          const int ix = static_cast<int>((wx - ox_fast) * inv_res_fast);
          const int iy = static_cast<int>((wy - oy_fast) * inv_res_fast);
          const std::size_t fid =
              static_cast<std::size_t>(iy) * static_cast<std::size_t>(tw_fast) +
              static_cast<std::size_t>(ix);
          const std::uint32_t tidx = terra_idx_ptr[fid];
          if (tidx == 0u) return false;
          const HotTerraCell& hc = active_terra_ptr[tidx];

          if (hc.sm > max_sm) max_sm = hc.sm;
          step_sum += hc.step;
          rough_sum += hc.rough;
          nsum_x += hc.nx;
          nsum_y += hc.ny;
          nsum_z += hc.nz;
          if (use_unc_w) unc_sum += hc.unc;
          if (wheels_ok) {
            const double z_support = z_sup_base + ay * ly;
            if (hc.max_cell_z > z_support + max_protrusion_seen) {
              const double zs = fastSampleElev(elev_cells_ptr[fid], ix, iy, wx, wy);
              const double prot = zs - z_support;
              if (prot > max_protrusion_seen) {
                max_protrusion_seen = prot;
                min_belly = plan_vehicle.ground_clearance - prot;
                if (min_belly < 0.0) return false;
              }
            }
          }
        }
      }

      const double nnorm = std::sqrt(nsum_x * nsum_x + nsum_y * nsum_y + nsum_z * nsum_z);
      if (sample_cnt == 0 || nnorm < 1e-9) return false;
      double inv_nn = 1.0 / nnorm;
      if (nsum_z < 0.0) inv_nn = -inv_nn;
      const double naz = nsum_z * inv_nn;
      if (naz < 1e-3) return false;
      const double nax = nsum_x * inv_nn;
      const double nay = nsum_y * inv_nn;

      const double pitch_rad = std::atan(-(nax * c_yaw + nay * s_yaw) / naz);
      const double roll_rad = std::atan(-(-nax * s_yaw + nay * c_yaw) / naz);
      if (std::abs(pitch_rad) > fast_max_pitch || std::abs(roll_rad) > fast_max_roll) {
        return false;
      }

      const double inv_sc = 1.0 / static_cast<double>(sample_cnt);
      const double pitch_ratio = (fast_max_pitch > 1e-9) ? (std::abs(pitch_rad) / fast_max_pitch) : 0.0;
      const double roll_ratio = (fast_max_roll > 1e-9) ? (std::abs(roll_rad) / fast_max_roll) : 0.0;
      const double step_ratio =
          (plan_vehicle.max_step_height > 1e-9) ? ((step_sum * inv_sc) / plan_vehicle.max_step_height) : 0.0;
      const double rough_ratio =
          (plan_vehicle.max_roughness > 1e-9) ? ((rough_sum * inv_sc) / plan_vehicle.max_roughness) : 0.0;
      const double belly_ratio =
          (options_.check_belly_clearance && plan_vehicle.ground_clearance > 1e-9)
              ? std::clamp(1.0 - min_belly / plan_vehicle.ground_clearance, 0.0, 1.0)
              : 0.0;
      const double geom_cost =
          1.0 +
          w_cfg.slope_weight * (0.5 * pitch_ratio * pitch_ratio + 0.8 * roll_ratio * roll_ratio) +
          w_cfg.roughness_weight * rough_ratio * rough_ratio +
          w_cfg.step_weight * step_ratio * step_ratio +
          0.35 * w_cfg.belly_clearance_weight * belly_ratio * belly_ratio +
          w_cfg.uncertainty_weight * (unc_sum * inv_sc);
      cost_out = max_sm * geom_cost;
      return true;
    }
    if (options_.mode == HybridAStarMode::SinglePlaneSE2) {
      const double cfx = (x - ox_fast) * inv_res_fast;
      const double cfy = (y - oy_fast) * inv_res_fast;
      if (!(cfx >= 0.0 && cfx < tw_fast_d && cfy >= 0.0 && cfy < th_fast_d)) {
        return false;
      }
      const std::size_t cid =
          static_cast<std::size_t>(static_cast<int>(cfy)) * static_cast<std::size_t>(tw_fast) +
          static_cast<std::size_t>(static_cast<int>(cfx));
      if (!elev_cells_ptr[cid].ok_single) return false;

      const double c_yaw = std::cos(yaw);
      const double s_yaw = std::sin(yaw);
      for (const auto& [plx, ply] : pmap->single_perim_pts) {
        if (!fastCellOkSingle(x + c_yaw * plx - s_yaw * ply, y + s_yaw * plx + c_yaw * ply)) {
          return false;
        }
      }

      const auto& epts = pmap->ellipse_pts;
      const std::size_t n_ep = epts.size();
      if (n_ep < 3u) return false;
      double z_vals[384];
      double sum_z = 0.0;
      double sum_lxz = 0.0;
      double sum_lyz = 0.0;
      double rough_sum = 0.0;
      double max_sm = 1.0;

      for (std::size_t k = 0; k < n_ep; ++k) {
        const double lx = epts[k].first;
        const double ly = epts[k].second;
        const double wx = x + c_yaw * lx - s_yaw * ly;
        const double wy = y + s_yaw * lx + c_yaw * ly;
        const double fx = (wx - ox_fast) * inv_res_fast;
        const double fy = (wy - oy_fast) * inv_res_fast;
        if (!(fx >= 0.0 && fx < tw_fast_d && fy >= 0.0 && fy < th_fast_d)) {
          return false;
        }
        const int ix = static_cast<int>(fx);
        const int iy = static_cast<int>(fy);
        const ElevPoseCell& ec =
            elev_cells_ptr[static_cast<std::size_t>(iy) * static_cast<std::size_t>(tw_fast) +
                           static_cast<std::size_t>(ix)];
        if (!ec.ok_single) return false;
        if (ec.sm > max_sm) max_sm = ec.sm;
        rough_sum += ec.rough;
        const double z_val = fastSampleElev(ec, ix, iy, wx, wy);
        sum_z += z_val;
        sum_lxz += lx * z_val;
        sum_lyz += ly * z_val;
        z_vals[k] = z_val;
      }

      const double inv_n = 1.0 / static_cast<double>(n_ep);
      const double z0 = sum_z * inv_n;
      const double ax = (pmap->ellipse_sum_lx2 > 1e-9) ? (sum_lxz / pmap->ellipse_sum_lx2) : 0.0;
      const double ay = (pmap->ellipse_sum_ly2 > 1e-9) ? (sum_lyz / pmap->ellipse_sum_ly2) : 0.0;

      const double pitch_rad = std::atan(ax);
      const double roll_rad = std::atan(ay);
      if (std::abs(pitch_rad) > fast_max_pitch || std::abs(roll_rad) > fast_max_roll) {
        return false;
      }

      double res_sq_sum = 0.0;
      for (std::size_t k = 0; k < n_ep; ++k) {
        const double dz = z_vals[k] - (z0 + ax * epts[k].first + ay * epts[k].second);
        res_sq_sum += dz * dz;
      }
      const double eff_rough = std::hypot(std::sqrt(res_sq_sum * inv_n), rough_sum * inv_n);
      if (eff_rough > plan_vehicle.max_roughness) {
        return false;
      }

      const double pitch_ratio = (fast_max_pitch > 1e-9) ? (std::abs(pitch_rad) / fast_max_pitch) : 0.0;
      const double roll_ratio = (fast_max_roll > 1e-9) ? (std::abs(roll_rad) / fast_max_roll) : 0.0;
      const double rough_ratio =
          (plan_vehicle.max_roughness > 1e-9) ? (eff_rough / plan_vehicle.max_roughness) : 0.0;
      const double geom_cost =
          1.0 +
          w_cfg.slope_weight * (0.5 * pitch_ratio * pitch_ratio + 0.8 * roll_ratio * roll_ratio) +
          w_cfg.roughness_weight * rough_ratio * rough_ratio;
      cost_out = max_sm * geom_cost;
      return true;
    }
    int ix = 0;
    int iy = 0;
    if (!mode_grid.worldToGrid(x, y, ix, iy)) {
      return false;
    }
    const auto& cell = mode_grid.at(ix, iy);
    if (!cell.feasible) {
      return false;
    }
    cost_out = cell.cost;
    return true;
  };

  // Validate Start at its exact physical heading psi_s.
  double start_cost = 1.0;
  if (!evalState(request.start.x, request.start.y, request.start.yaw, start_cost)) {
    result.message = "Start pose is infeasible under planner mode " + name();
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }

  // Validate Goal: exact heading when !goal_ignore_yaw, or at least one feasible heading bin psi_k
  // when goal_ignore_yaw == true.
  const int yaw_bins = std::max(36, options_.yaw_bins);
  const double yaw_bin_rad = kTwoPi / static_cast<double>(yaw_bins);
  bool goal_pose_ok = false;
  double goal_cost = 1.0;
  if (options_.goal_ignore_yaw) {
    if (std::isfinite(request.goal.yaw) &&
        evalState(request.goal.x, request.goal.y, request.goal.yaw, goal_cost)) {
      goal_pose_ok = true;
    } else {
      for (int k = 0; k < yaw_bins; ++k) {
        const double psi_k = -kPi + static_cast<double>(k) * yaw_bin_rad;
        if (evalState(request.goal.x, request.goal.y, psi_k, goal_cost)) {
          goal_pose_ok = true;
          break;
        }
      }
    }
  } else {
    goal_pose_ok = evalState(request.goal.x, request.goal.y, request.goal.yaw, goal_cost);
  }
  if (!goal_pose_ok) {
    result.message = "Goal pose is infeasible under planner mode " + name();
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }

  auto heuristic = [&](double x, double y) -> double {
    const double euclid_lb =
        std::max(0.0, std::hypot(request.goal.x - x, request.goal.y - y) - r_goal);
    if (pure_euclid_heuristic) {
      return euclid_lb;
    }
    const double d2 = hfield.evaluate(x, y);
    if (!std::isfinite(d2)) {
      return std::numeric_limits<double>::infinity();
    }
    return std::max(euclid_lb, d2);
  };

  // Fast admissible disconnect check: if h(start) == inf on the relaxed 2D field, reject at 0 expansions.
  const double h_start = heuristic(request.start.x, request.start.y);
  if (!std::isfinite(h_start)) {
    result.success = false;
    result.message = "Goal unreachable from start on admissible 2D connectivity grid.";
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }

  // Symmetric forward/reverse primitives + 5-deg-substepped skid-steer in-place rotations.
  struct Primitive {
    int dir;        // +1 forward, -1 reverse, 0 in-place rotation
    int rot_steps;  // number of 1 * yaw_bin_rad substeps when dir == 0
    double kappa;   // curvature (1/m), or total yaw delta (rad) when dir == 0
    double length;  // arc length (m), or proportional rotation arc-equivalent cost length
  };
  std::vector<Primitive> primitives;
  double step_len = std::max(options_.step_length, 1.5 * options_.xy_resolution);
  if (vehicle.min_turning_radius > 1e-6) {
    // Guarantee max-curvature primitive crosses at least 1.15 yaw bins per step (Dolgov 2010).
    step_len = std::max(step_len, std::min(3.0, 1.15 * yaw_bin_rad * vehicle.min_turning_radius));
  }

  if (vehicle.min_turning_radius > 1e-6) {
    // Ackermann: 5 forward curvatures + 5 identical symmetric reverse curvatures.
    const double kmax = 1.0 / vehicle.min_turning_radius;
    const std::array<double, 5> kappas = {-kmax, -0.5 * kmax, 0.0, 0.5 * kmax, kmax};
    for (double k : kappas) {
      primitives.push_back({+1, 1, k, step_len});
    }
    if (options_.allow_reverse) {
      for (double k : kappas) {
        primitives.push_back({-1, 1, k, step_len});
      }
    }
  } else {
    // Skid-steer (R_min == 0, AGV): 3 forward + 3 symmetric reverse + 6 in-place rotations
    // {+-1, +-3, +-9} * yaw_bin_rad (+-5, +-15, +-45 deg at 72 bins), checked at every 5-deg substep.
    const std::array<double, 3> skid_kappas = {-0.5, 0.0, 0.5};
    for (double k : skid_kappas) {
      primitives.push_back({+1, 1, k, step_len});
    }
    if (options_.allow_reverse) {
      for (double k : skid_kappas) {
        primitives.push_back({-1, 1, k, step_len});
      }
    }
    for (const int bins : {1, -1, 3, -3, 9, -9}) {
      const int n_steps = std::abs(bins);
      const double per_step_m = (n_steps == 1) ? 0.20 : 0.195;
      primitives.push_back(
          {0, n_steps, static_cast<double>(bins) * yaw_bin_rad,
           static_cast<double>(n_steps) * per_step_m});
    }
  }

  const double gw_d = std::ceil(terrain.width() * terrain.resolution() / options_.xy_resolution);
  const double gh_d = std::ceil(terrain.height() * terrain.resolution() / options_.xy_resolution);
  if (!std::isfinite(gw_d) || !std::isfinite(gh_d) || gw_d > 1e8 || gh_d > 1e8) {
    result.message = "Discretized SE(2) grid dimensions exceed safe bounds.";
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }
  const int grid_w = std::max(1, static_cast<int>(gw_d));
  const int grid_h = std::max(1, static_cast<int>(gh_d));
  const double inv_xy_res = 1.0 / options_.xy_resolution;
  const double yaw_scale = static_cast<double>(yaw_bins) / kTwoPi;
  const double origin_x = terrain.originX();
  const double origin_y = terrain.originY();

  // Gear-aware state key: (gx, gy, gyaw, gear_bit) where gear_bit = 0 (fwd/rot) or 1 (rev).
  auto stateKey = [&](double x, double y, double yaw, int dir) -> std::int64_t {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw)) {
      return -1;
    }
    const double fx = std::floor((x - origin_x) * inv_xy_res);
    const double fy = std::floor((y - origin_y) * inv_xy_res);
    if (!(fx >= 0.0 && fx < static_cast<double>(grid_w) &&
          fy >= 0.0 && fy < static_cast<double>(grid_h))) {
      return -1;
    }
    const int gx = static_cast<int>(fx);
    const int gy = static_cast<int>(fy);
    const double norm_yaw = wrapAngle(yaw) + kPi;
    const double fyaw = std::floor(norm_yaw * yaw_scale);
    if (!std::isfinite(fyaw)) {
      return -1;
    }
    int gyaw = static_cast<int>(std::clamp(fyaw, 0.0, static_cast<double>(yaw_bins))) % yaw_bins;
    if (gyaw < 0) gyaw += yaw_bins;
    const std::int64_t gear_bit = (dir < 0) ? 1 : 0;
    return ((static_cast<std::int64_t>(gy) * grid_w + gx) * yaw_bins + gyaw) * 2 + gear_bit;
  };

  std::vector<SearchNode> nodes;
  nodes.reserve(16384);

  // Thread-local O(1)-reset generation-stamped open-addressing hash table for best_g[stateKey].
  thread_local FlatBestGTable tl_best_g;
  tl_best_g.reset();

  auto getBestG = [&](std::int64_t k) -> double {
    return tl_best_g.get(k);
  };
  auto setBestG = [&](std::int64_t k, double g_val) {
    tl_best_g.set(k, g_val);
  };

  using OpenItem = std::pair<double, int>;
  std::priority_queue<OpenItem, std::vector<OpenItem>, std::greater<OpenItem>> open;

  SearchNode root;
  root.x = request.start.x;
  root.y = request.start.y;
  root.yaw = wrapAngle(request.start.yaw);
  root.g = 0.0;
  root.f = options_.heuristic_weight * h_start;
  root.parent = -1;
  root.dir = +1;
  root.rot_steps = 1;
  root.kappa = 0.0;
  const std::int64_t root_key = stateKey(root.x, root.y, root.yaw, root.dir);
  if (root_key < 0) {
    result.message = "Start state out of map bounds.";
    result.planning_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
  }
  root.key = root_key;
  nodes.push_back(root);
  setBestG(root_key, 0.0);
  open.push({root.f, 0});

  const double goal_yaw_tol = options_.goal_yaw_tolerance_deg * kPi / 180.0;
  int goal_node_idx = -1;
  std::size_t expansions = 0;

  while (!open.empty() && expansions < effective_max_expansions) {
    if (!options_.deterministic_budget_only && request.timeout_sec > 0.0 &&
        (expansions & 1023u) == 0u) {
      const double elapsed_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (elapsed_sec >= request.timeout_sec) {
        break;
      }
    }

    const auto [f_cur, idx] = open.top();
    (void)f_cur;
    open.pop();
    const SearchNode cur = nodes[static_cast<std::size_t>(idx)];

    if (cur.g > getBestG(cur.key) + 1e-6) {
      continue;
    }

    ++expansions;

    const double dist_to_goal = std::hypot(request.goal.x - cur.x, request.goal.y - cur.y);
    if (dist_to_goal <= r_goal &&
        (options_.goal_ignore_yaw || angleDiff(cur.yaw, request.goal.yaw) <= goal_yaw_tol)) {
      goal_node_idx = idx;
      break;
    }

    for (const auto& prim : primitives) {
      double nx = cur.x;
      double ny = cur.y;
      double nyaw = cur.yaw;
      double edge_cost_sum = 0.0;
      bool edge_ok = true;
      std::int64_t nkey = -1;
      double h_next = 0.0;

      const double switch_pen =
          (cur.parent >= 0 && prim.dir != 0 && cur.dir != 0 && prim.dir != cur.dir)
              ? options_.direction_switch_penalty
              : 0.0;
      const double steer_pen =
          (prim.dir != 0 && cur.dir != 0)
              ? (options_.steer_change_penalty * std::abs(prim.kappa - cur.kappa) * prim.length)
              : 0.0;
      const double dir_mult = (prim.dir < 0) ? options_.reverse_penalty : 1.0;

      if (prim.dir == 0) {
        const double end_yaw = wrapAngle(cur.yaw + prim.kappa);
        nkey = stateKey(nx, ny, end_yaw, prim.dir);
        if (nkey < 0) {
          continue;
        }
        const double lb_ng = cur.g + min_possible_cell_cost * prim.length;
        if (lb_ng >= getBestG(nkey) - 1e-6) {
          continue;
        }
        h_next = heuristic(nx, ny);
        if (!std::isfinite(h_next)) {
          continue;
        }
        // Skid-steer in-place rotation: check evalState at EVERY 1 * yaw_bin_rad (5-deg) substep.
        const int n_rot = std::max(1, prim.rot_steps);
        const double sub_dyaw = prim.kappa / static_cast<double>(n_rot);
        const double sub_rot_len = prim.length / static_cast<double>(n_rot);
        for (int s = 1; s <= n_rot; ++s) {
          nyaw = wrapAngle(cur.yaw + static_cast<double>(s) * sub_dyaw);
          double c = 1.0;
          if (!evalState(nx, ny, nyaw, c)) {
            edge_ok = false;
            break;
          }
          edge_cost_sum += c * sub_rot_len;
        }
      } else {
        const double raw_nsub = std::ceil(prim.length / std::max(0.20, 0.5 * terrain.resolution()));
        const int nsub = std::max(
            std::max(1, options_.collision_substeps),
            static_cast<int>(std::clamp(raw_nsub, 1.0, 10000.0)));
        const double sub_ds = prim.length / static_cast<double>(nsub);

        std::array<StateSE2, 32> stack_sub{};
        std::vector<StateSE2> heap_sub;
        StateSE2* sub_pts = (nsub <= 32) ? stack_sub.data() : nullptr;
        if (nsub > 32) {
          heap_sub.resize(static_cast<std::size_t>(nsub));
          sub_pts = heap_sub.data();
        }
        for (int s = 1; s <= nsub; ++s) {
          const double d_signed = static_cast<double>(prim.dir) * sub_ds;
          const double mid_yaw = nyaw + 0.5 * d_signed * prim.kappa;
          nx += d_signed * std::cos(mid_yaw);
          ny += d_signed * std::sin(mid_yaw);
          nyaw = wrapAngle(nyaw + d_signed * prim.kappa);
          sub_pts[s - 1] = {nx, ny, nyaw, 0.0};
        }

        nkey = stateKey(nx, ny, nyaw, prim.dir);
        if (nkey < 0) {
          continue;
        }
        const double lb_step =
            (min_possible_cell_cost * prim.length) * dir_mult + switch_pen + steer_pen;
        if (cur.g + lb_step >= getBestG(nkey) - 1e-6) {
          continue;
        }
        h_next = heuristic(nx, ny);
        if (!std::isfinite(h_next)) {
          continue;
        }

        // Evaluate endpoint substep first (rejects colliding arcs in 1 check instead of nsub),
        // then intermediate substeps 1..nsub-1, accumulating in exact 1..nsub IEEE-754 order.
        double end_c = 1.0;
        if (!evalState(nx, ny, nyaw, end_c)) {
          edge_ok = false;
        } else {
          for (int s = 0; s < nsub - 1; ++s) {
            double c = 1.0;
            if (!evalState(sub_pts[s].x, sub_pts[s].y, sub_pts[s].yaw, c)) {
              edge_ok = false;
              break;
            }
            edge_cost_sum += c * sub_ds;
          }
          if (edge_ok) {
            edge_cost_sum += end_c * sub_ds;
          }
        }
      }

      if (!edge_ok) {
        continue;
      }

      const double step_cost = edge_cost_sum * dir_mult + switch_pen + steer_pen;
      const double ng = cur.g + step_cost;
      if (ng >= getBestG(nkey) - 1e-6) {
        continue;
      }

      setBestG(nkey, ng);
      SearchNode next;
      next.x = nx;
      next.y = ny;
      next.yaw = nyaw;
      next.g = ng;
      next.f = ng + options_.heuristic_weight * h_next;
      next.key = nkey;
      next.parent = idx;
      next.dir = prim.dir;
      next.rot_steps = prim.rot_steps;
      next.kappa = prim.kappa;
      next.length = prim.length;

      const int next_idx = static_cast<int>(nodes.size());
      nodes.push_back(next);
      open.push({next.f, next_idx});
    }
  }

  last_expanded_nodes_ = expansions;
  result.planning_time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  if (goal_node_idx < 0) {
    result.success = false;
    result.message = "No feasible path found within budget (" + std::to_string(expansions) +
                     " expansions).";
    return result;
  }

  // Reconstruct dense arc trajectory along exact verified motion primitives (including 5-deg turns).
  std::vector<int> chain;
  for (int cur = goal_node_idx; cur >= 0; cur = nodes[static_cast<std::size_t>(cur)].parent) {
    chain.push_back(cur);
  }
  std::reverse(chain.begin(), chain.end());

  std::vector<StateSE2> path;
  if (!chain.empty()) {
    const auto& r0 = nodes[static_cast<std::size_t>(chain.front())];
    path.push_back({r0.x, r0.y, r0.yaw, 1.0});
  }
  for (std::size_t i = 1; i < chain.size(); ++i) {
    const auto& prev = nodes[static_cast<std::size_t>(chain[i - 1])];
    const auto& next = nodes[static_cast<std::size_t>(chain[i])];
    const double spd = (next.dir < 0) ? -1.0 : 1.0;
    if (next.dir == 0) {
      const int n_rot = std::max(1, next.rot_steps);
      const double sub_dyaw = next.kappa / static_cast<double>(n_rot);
      for (int s = 1; s <= n_rot; ++s) {
        path.push_back(
            {prev.x, prev.y, wrapAngle(prev.yaw + static_cast<double>(s) * sub_dyaw), 0.0});
      }
    } else {
      const double arc_len = next.length;
      const double raw_nsub = std::ceil(arc_len / std::max(0.20, 0.5 * terrain.resolution()));
      const int nsub = std::max(
          std::max(1, options_.collision_substeps),
          static_cast<int>(std::clamp(raw_nsub, 1.0, 10000.0)));
      const double sub_ds = arc_len / static_cast<double>(nsub);
      double px = prev.x;
      double py = prev.y;
      double pyaw = prev.yaw;
      for (int s = 1; s <= nsub; ++s) {
        const double d_signed = static_cast<double>(next.dir) * sub_ds;
        const double mid_yaw = pyaw + 0.5 * d_signed * next.kappa;
        px += d_signed * std::cos(mid_yaw);
        py += d_signed * std::sin(mid_yaw);
        pyaw = wrapAngle(pyaw + d_signed * next.kappa);
        path.push_back({px, py, pyaw, spd});
      }
    }
  }
  double path_len = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    path_len += std::hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
  }

  result.success = true;
  result.trajectory = std::move(path);
  result.path_length = path_len;
  result.total_cost = nodes[static_cast<std::size_t>(goal_node_idx)].g;
  result.message = "OK (" + std::to_string(expansions) + " expansions)";
  return result;
}

}  // namespace tkp
