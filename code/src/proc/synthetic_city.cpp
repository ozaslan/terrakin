#include "tkp/proc/synthetic_city.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

namespace tkp {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

struct TerrainField {
  float sx = 160.0f;
  float sy = 160.0f;
  float amp1 = 0.0f, amp2 = 0.0f, amp3 = 0.0f;
  float ph1x = 0.0f, ph1y = 0.0f;
  float ph2x = 0.0f, ph2y = 0.0f;
  float ph3x = 0.0f, ph3y = 0.0f;
  float tilt_x = 0.0f, tilt_y = 0.0f;

  void init(float size_x, float size_y, float max_slope_deg, std::mt19937& rng) {
    sx = std::max(size_x, 40.0f);
    sy = std::max(size_y, 40.0f);
    std::uniform_real_distribution<float> u_ph(0.0f, 2.0f * kPiF);
    std::uniform_real_distribution<float> u_dir(-1.0f, 1.0f);
    ph1x = u_ph(rng); ph1y = u_ph(rng);
    ph2x = u_ph(rng); ph2y = u_ph(rng);
    ph3x = u_ph(rng); ph3y = u_ph(rng);

    const float tan_max = std::tan(std::clamp(max_slope_deg, 0.0f, 22.0f) * kPiF / 180.0f);
    const float L = 0.5f * (sx + sy);
    // Target peak combined gradient ≈ tan_max.
    amp1 = 0.45f * tan_max * (L / (2.0f * kPiF));
    amp2 = 0.25f * tan_max * (L / (4.0f * kPiF));
    amp3 = 0.14f * tan_max * (L / (6.0f * kPiF));
    const float tx = u_dir(rng);
    const float ty = u_dir(rng);
    const float tn = std::max(0.2f, std::hypot(tx, ty));
    tilt_x = 0.25f * tan_max * (tx / tn);
    tilt_y = 0.25f * tan_max * (ty / tn);
  }

  float height(float x, float y) const {
    const float ux = 2.0f * kPiF * x / sx;
    const float uy = 2.0f * kPiF * y / sy;
    const float h1 = amp1 * std::sin(ux + ph1x) * std::cos(uy + ph1y);
    const float h2 = amp2 * std::sin(2.0f * ux + ph2x) * std::sin(2.0f * uy + ph2y);
    const float h3 = amp3 * std::cos(3.0f * ux + 2.0f * uy + ph3x);
    return tilt_x * (x - 0.5f * sx) + tilt_y * (y - 0.5f * sy) + h1 + h2 + h3;
  }

  Eigen::Vector3f normal(float x, float y) const {
    const float eps = 0.15f;
    const float dzdx = (height(x + eps, y) - height(x - eps, y)) / (2.0f * eps);
    const float dzdy = (height(x, y + eps) - height(x, y - eps)) / (2.0f * eps);
    return Eigen::Vector3f(-dzdx, -dzdy, 1.0f).normalized();
  }
};

struct RoadLine {
  bool vertical = true;  // true: runs along Y at base X; false: runs along X at base Y
  float base_coord = 0.0f;
  float half_width = 2.5f;
  float wave_amp = 0.0f;
  float wave_freq = 1.0f;
  float wave_phase = 0.0f;
  bool is_alley = false;
  bool has_bump = false;
  float bump_pos = 0.0f;

  float centerAt(float along) const {
    return base_coord + wave_amp * std::sin(wave_freq * along + wave_phase);
  }

  float slopeAt(float along) const {
    return wave_amp * wave_freq * std::cos(wave_freq * along + wave_phase);
  }
};

struct ShadowVoid {
  float x = 0.0f, y = 0.0f, rx = 1.0f, ry = 1.0f;
};

struct TreeSpec {
  float x = 0.0f, y = 0.0f, z_base = 0.0f;
  float trunk_h = 3.0f;
  float crown_r = 2.6f;
  float crown_z = 4.6f;
};

struct BuildingSpec {
  float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
  float z_base = 0.0f;
  float height = 10.0f;
  bool pitched_roof = false;
  std::array<std::uint8_t, 3> wall_rgb = {185, 178, 168};
  std::array<std::uint8_t, 3> roof_rgb = {125, 92, 82};
};

struct BridgeSpec {
  bool spans_vertical_road = true;
  float cx = 0.0f, cy = 0.0f;
  float length = 12.0f;
  float width = 2.6f;
  float z_deck = 3.0f;
  float z_ground = 0.0f;
};

struct CarSpec {
  float cx = 0.0f, cy = 0.0f, yaw = 0.0f, z_base = 0.0f;
  float length = 4.3f, width = 1.8f, height = 1.45f;
  std::array<std::uint8_t, 3> rgb = {165, 175, 188};
};

inline OctreeVertex makeVert(
    float x, float y, float z,
    std::uint8_t r, std::uint8_t g, std::uint8_t b,
    std::uint8_t cls, const Eigen::Vector3f& n,
    std::uint8_t intensity = 180) {
  OctreeVertex v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.r = r;
  v.g = g;
  v.b = b;
  v.cls = cls;
  v.intensity = intensity;
  v.scalar = z;
  packNormal(v, n);
  return v;
}

}  // namespace

std::vector<OctreeVertex> generateSyntheticCity(
    const SyntheticCityConfig& cfg,
    SyntheticCityStats* out_stats,
    const std::function<void(float)>& progress_cb) {
  std::mt19937 rng(cfg.seed);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::normal_distribution<float> noise_z(0.0f, std::max(0.0f, cfg.lidar_noise_std_m));

  const float sx = std::clamp(cfg.size_x_m, 60.0f, 500.0f);
  const float sy = std::clamp(cfg.size_y_m, 60.0f, 500.0f);
  const int nx_blk = std::clamp(cfg.grid_blocks_x, 2, 6);
  const int ny_blk = std::clamp(cfg.grid_blocks_y, 2, 6);
  const float density = std::clamp(cfg.point_density_m2, 8.0f, 200.0f);
  const float step = 1.0f / std::sqrt(density);

  TerrainField terrain;
  terrain.init(sx, sy, cfg.max_hill_slope_deg, rng);

  // 1. Build structured + organically curved road network (boulevards, streets, narrow alleys).
  std::vector<RoadLine> roads;
  const float margin = 9.0f;
  const float dx_blk = (sx - 2.0f * margin) / static_cast<float>(nx_blk);
  const float dy_blk = (sy - 2.0f * margin) / static_cast<float>(ny_blk);

  const int alley_x_idx = (nx_blk >= 2) ? (1 + static_cast<int>(rng() % static_cast<unsigned>(nx_blk - 1))) : -1;
  const int alley_y_idx = (ny_blk >= 2) ? (1 + static_cast<int>(rng() % static_cast<unsigned>(ny_blk - 1))) : -1;

  for (int i = 0; i <= nx_blk; ++i) {
    RoadLine r;
    r.vertical = true;
    r.base_coord = margin + static_cast<float>(i) * dx_blk;
    const bool outer = (i == 0 || i == nx_blk);
    const bool center = (i == nx_blk / 2);
    r.is_alley = (!outer && i == alley_x_idx && !center);
    r.half_width = 0.5f * (outer || center ? cfg.boulevard_width_m
                                           : (r.is_alley ? cfg.alley_width_m : cfg.street_width_m));
    r.wave_amp = outer ? 0.0f : (1.5f + 2.5f * u01(rng));
    r.wave_freq = (2.0f * kPiF / sy) * (0.7f + 0.6f * u01(rng));
    r.wave_phase = 2.0f * kPiF * u01(rng);
    r.has_bump = (!outer && cfg.speed_bump_height_m > 0.02f && (i % 2 == 1));
    r.bump_pos = margin + (0.28f + 0.44f * u01(rng)) * (sy - 2.0f * margin);
    roads.push_back(r);
  }

  for (int j = 0; j <= ny_blk; ++j) {
    RoadLine r;
    r.vertical = false;
    r.base_coord = margin + static_cast<float>(j) * dy_blk;
    const bool outer = (j == 0 || j == ny_blk);
    const bool center = (j == ny_blk / 2);
    r.is_alley = (!outer && j == alley_y_idx && !center);
    r.half_width = 0.5f * (outer || center ? cfg.boulevard_width_m
                                           : (r.is_alley ? cfg.alley_width_m : cfg.street_width_m));
    r.wave_amp = outer ? 0.0f : (1.5f + 2.5f * u01(rng));
    r.wave_freq = (2.0f * kPiF / sx) * (0.7f + 0.6f * u01(rng));
    r.wave_phase = 2.0f * kPiF * u01(rng);
    r.has_bump = (!outer && cfg.speed_bump_height_m > 0.02f && (j % 2 == 0));
    r.bump_pos = margin + (0.28f + 0.44f * u01(rng)) * (sx - 2.0f * margin);
    roads.push_back(r);
  }

  // Central roundabout at main intersection
  const float rb_cx = roads[static_cast<std::size_t>(nx_blk / 2)].centerAt(0.5f * sy);
  const float rb_cy = roads[static_cast<std::size_t>(nx_blk + 1 + ny_blk / 2)].centerAt(0.5f * sx);
  const float rb_r_in = 4.2f;
  const float rb_r_out = 10.5f;

  auto classifyGroundXY = [&](float x, float y, bool& is_road, bool& is_sidewalk,
                              bool& is_center_stripe, bool& is_alley,
                              float& bump_dz, float& dist_to_road_edge) {
    is_road = false;
    is_sidewalk = false;
    is_center_stripe = false;
    is_alley = false;
    bump_dz = 0.0f;
    dist_to_road_edge = 1e6f;

    if (cfg.include_roundabout) {
      const float dr = std::hypot(x - rb_cx, y - rb_cy);
      if (dr < rb_r_in) {
        is_sidewalk = true;
        dist_to_road_edge = rb_r_in - dr;
        return;
      }
      if (dr <= rb_r_out) {
        is_road = true;
        dist_to_road_edge = std::min(dr - rb_r_in, rb_r_out - dr);
        if (std::abs(dr - 0.5f * (rb_r_in + rb_r_out)) < 0.14f) {
          is_center_stripe = true;
        }
        return;
      }
      if (dr <= rb_r_out + cfg.sidewalk_width_m) {
        is_sidewalk = true;
        dist_to_road_edge = dr - rb_r_out;
      }
    }

    for (const auto& rd : roads) {
      const float along = rd.vertical ? y : x;
      const float perp = rd.vertical ? x : y;
      const float c = rd.centerAt(along);
      const float d = std::abs(perp - c);
      if (d <= rd.half_width) {
        is_road = true;
        is_sidewalk = false;
        is_alley = rd.is_alley;
        dist_to_road_edge = std::min(dist_to_road_edge, rd.half_width - d);
        if (!rd.is_alley && d < 0.13f && std::fmod(along, 6.0f) < 2.8f) {
          is_center_stripe = true;
        }
        if (rd.has_bump && std::abs(along - rd.bump_pos) < 1.8f) {
          const float da = along - rd.bump_pos;
          bump_dz = std::max(bump_dz, cfg.speed_bump_height_m * std::exp(-(da * da) / (2.0f * 0.42f * 0.42f)));
        }
      } else if (d <= rd.half_width + cfg.sidewalk_width_m) {
        is_sidewalk = true;
        dist_to_road_edge = std::min(dist_to_road_edge, d - rd.half_width);
      } else {
        dist_to_road_edge = std::min(dist_to_road_edge, d - rd.half_width);
      }
    }
  };

  auto isBuildableBlock = [&](float x0, float y0, float x1, float y1) -> bool {
    if (x0 < 2.0f || y0 < 2.0f || x1 > sx - 2.0f || y1 > sy - 2.0f) return false;
    const float pad = 0.8f;
    for (int gy = 0; gy <= 4; ++gy) {
      for (int gx = 0; gx <= 4; ++gx) {
        const float px = (x0 - pad) + (x1 - x0 + 2.0f * pad) * (static_cast<float>(gx) / 4.0f);
        const float py = (y0 - pad) + (y1 - y0 + 2.0f * pad) * (static_cast<float>(gy) / 4.0f);
        bool r = false, sw = false, cs = false, al = false;
        float bdz = 0.0f, de = 0.0f;
        classifyGroundXY(px, py, r, sw, cs, al, bdz, de);
        if (r || sw) return false;
      }
    }
    return true;
  };

  // Suggested Start/Goal on opposite corners of the outer boulevard network (reserved clear of cars/shadows).
  const float sx0 = roads.front().centerAt(margin + 6.0f);
  const float sy0 = margin + 6.0f;
  const float gx0 = roads[static_cast<std::size_t>(nx_blk)].centerAt(sy - margin - 6.0f);
  const float gy0 = sy - margin - 6.0f;

  // 2. Place multi-height buildings inside city block parcels (adaptive sub-blocks + setback growth).
  std::vector<BuildingSpec> buildings;
  static constexpr std::array<std::array<std::uint8_t, 3>, 6> kWallPal = {{
      {192, 184, 170}, {175, 160, 148}, {165, 174, 184},
      {198, 176, 152}, {158, 162, 168}, {182, 146, 128}
  }};
  static constexpr std::array<std::array<std::uint8_t, 3>, 4> kRoofPal = {{
      {132, 82, 72}, {108, 114, 122}, {148, 102, 76}, {92, 98, 106}
  }};

  const int sub_x = (dx_blk >= 42.0f) ? 2 : 1;
  const int sub_y = (dy_blk >= 42.0f) ? 2 : 1;
  for (int by = 0; by < ny_blk; ++by) {
    for (int bx = 0; bx < nx_blk; ++bx) {
      const float cell_x0 = margin + static_cast<float>(bx) * dx_blk;
      const float cell_y0 = margin + static_cast<float>(by) * dy_blk;
      const float sub_w = dx_blk / static_cast<float>(sub_x);
      const float sub_h = dy_blk / static_cast<float>(sub_y);

      for (int sy_i = 0; sy_i < sub_y; ++sy_i) {
        for (int sx_i = 0; sx_i < sub_x; ++sx_i) {
          if (u01(rng) > cfg.building_density) continue;
          const float base_cx = cell_x0 + (static_cast<float>(sx_i) + 0.5f) * sub_w;
          const float base_cy = cell_y0 + (static_cast<float>(sy_i) + 0.5f) * sub_h;

          // Find a valid buildable seed inside this sub-parcel (resilient to curved roads & roundabout).
          float cx = base_cx;
          float cy = base_cy;
          bool seed_ok = false;
          static constexpr std::array<std::pair<float, float>, 9> kNudges = {{
              {0.0f, 0.0f}, {-0.14f, 0.0f}, {0.14f, 0.0f},
              {0.0f, -0.14f}, {0.0f, 0.14f}, {-0.14f, -0.14f},
              {0.14f, -0.14f}, {-0.14f, 0.14f}, {0.14f, 0.14f}
          }};
          for (const auto& nd : kNudges) {
            const float tx = base_cx + nd.first * sub_w;
            const float ty = base_cy + nd.second * sub_h;
            if (isBuildableBlock(tx - 2.2f, ty - 2.2f, tx + 2.2f, ty + 2.2f)) {
              cx = tx;
              cy = ty;
              seed_ok = true;
              break;
            }
          }
          if (!seed_ok) continue;

          // Expand footprint outward symmetrically up to target building dimensions while respecting road setbacks.
          const float target_hx = std::clamp(sub_w * (0.28f + 0.14f * u01(rng)), 3.2f, 11.5f);
          const float target_hy = std::clamp(sub_h * (0.28f + 0.14f * u01(rng)), 3.2f, 11.5f);
          float hx = 2.2f;
          float hy = 2.2f;
          bool grew = true;
          while (grew) {
            grew = false;
            if (hx + 0.5f <= target_hx &&
                isBuildableBlock(cx - (hx + 0.5f), cy - hy, cx + (hx + 0.5f), cy + hy)) {
              hx += 0.5f;
              grew = true;
            }
            if (hy + 0.5f <= target_hy &&
                isBuildableBlock(cx - hx, cy - (hy + 0.5f), cx + hx, cy + (hy + 0.5f))) {
              hy += 0.5f;
              grew = true;
            }
          }

          const float x0 = cx - hx;
          const float x1 = cx + hx;
          const float y0 = cy - hy;
          const float y1 = cy + hy;
          if ((x1 - x0) < 4.5f || (y1 - y0) < 4.5f) continue;

          // Prevent overlap with already-placed buildings.
          bool b_overlap = false;
          for (const auto& other : buildings) {
            if (x0 < other.x1 + 1.5f && x1 > other.x0 - 1.5f &&
                y0 < other.y1 + 1.5f && y1 > other.y0 - 1.5f) {
              b_overlap = true;
              break;
            }
          }
          if (b_overlap) continue;

          BuildingSpec b;
          b.x0 = x0; b.y0 = y0; b.x1 = x1; b.y1 = y1;
          b.z_base = std::min({terrain.height(x0, y0), terrain.height(x1, y0),
                               terrain.height(x0, y1), terrain.height(x1, y1)}) - 0.3f;
          b.height = 6.5f + 15.5f * u01(rng);
          b.pitched_roof = (u01(rng) < 0.45f);
          b.wall_rgb = kWallPal[rng() % kWallPal.size()];
          b.roof_rgb = kRoofPal[rng() % kRoofPal.size()];
          buildings.push_back(b);
        }
      }
    }
  }

  // 3. Place street-side trees on sidewalks (trunks on curb, canopies hanging OVER roads!).
  std::vector<TreeSpec> trees;
  for (int attempt = 0; attempt < cfg.tree_count * 12 &&
                        static_cast<int>(trees.size()) < cfg.tree_count; ++attempt) {
    const float tx = 4.0f + (sx - 8.0f) * u01(rng);
    const float ty = 4.0f + (sy - 8.0f) * u01(rng);
    bool r = false, sw = false, cs = false, al = false;
    float bdz = 0.0f, de = 0.0f;
    classifyGroundXY(tx, ty, r, sw, cs, al, bdz, de);
    if (!sw || de > cfg.sidewalk_width_m * 0.85f) continue;

    bool too_close = false;
    for (const auto& other : trees) {
      if (std::hypot(tx - other.x, ty - other.y) < 5.5f) { too_close = true; break; }
    }
    if (too_close) continue;
    for (const auto& b : buildings) {
      if (tx >= b.x0 - 1.5f && tx <= b.x1 + 1.5f && ty >= b.y0 - 1.5f && ty <= b.y1 + 1.5f) {
        too_close = true;
        break;
      }
    }
    if (too_close) continue;

    TreeSpec t;
    t.x = tx;
    t.y = ty;
    t.z_base = terrain.height(tx, ty) + cfg.curb_height_m;
    t.trunk_h = 2.6f + 1.4f * u01(rng);
    t.crown_r = 2.2f + 1.4f * u01(rng);
    t.crown_z = t.z_base + t.trunk_h + 0.55f * t.crown_r;
    trees.push_back(t);
  }

  // 4. Place 1-2 overhead pedestrian skybridges across secondary roads.
  std::vector<BridgeSpec> bridges;
  if (cfg.bridge_clearance_m > 1.5f && roads.size() >= 4) {
    for (std::size_t ri = 1; ri + 1 < roads.size() && bridges.size() < 2; ++ri) {
      const auto& rd = roads[ri];
      if (rd.is_alley) continue;
      const float span_len = rd.vertical ? sy : sx;
      const float along = margin + (0.30f + 0.40f * u01(rng)) * (span_len - 2.0f * margin);
      const float perp = rd.centerAt(along);
      const float bx = rd.vertical ? perp : along;
      const float by = rd.vertical ? along : perp;
      if (cfg.include_roundabout && std::hypot(bx - rb_cx, by - rb_cy) < rb_r_out + 6.0f) {
        continue;
      }
      BridgeSpec br;
      br.spans_vertical_road = rd.vertical;
      br.cx = bx;
      br.cy = by;
      br.length = 2.0f * (rd.half_width + cfg.sidewalk_width_m + 0.8f);
      br.width = 2.6f;
      br.z_ground = terrain.height(bx, by);
      br.z_deck = br.z_ground + cfg.bridge_clearance_m;
      bridges.push_back(br);
    }
  }

  // 5. Place parked cars parallel to road edges (creating realistic narrowings & obstacle clusters).
  std::vector<CarSpec> cars;
  static constexpr std::array<std::array<std::uint8_t, 3>, 6> kCarPal = {{
      {195, 200, 208}, {45, 72, 128}, {178, 42, 42},
      {225, 228, 232}, {68, 74, 82}, {48, 124, 96}
  }};
  for (int attempt = 0; attempt < cfg.parked_car_count * 10 &&
                        static_cast<int>(cars.size()) < cfg.parked_car_count; ++attempt) {
    const auto& rd = roads[rng() % roads.size()];
    if (rd.is_alley || rd.half_width < 2.2f) continue;
    const float span_len = rd.vertical ? sy : sx;
    const float along = margin + 6.0f + (span_len - 2.0f * margin - 12.0f) * u01(rng);
    const float side = (u01(rng) < 0.5f) ? -1.0f : 1.0f;
    const float offset = side * (rd.half_width - 1.15f);
    const float cx = rd.vertical ? (rd.centerAt(along) + offset) : along;
    const float cy = rd.vertical ? along : (rd.centerAt(along) + offset);
    if (cfg.include_roundabout && std::hypot(cx - rb_cx, cy - rb_cy) < rb_r_out + 5.0f) continue;
    if (std::hypot(cx - sx0, cy - sy0) < 6.5f || std::hypot(cx - gx0, cy - gy0) < 6.5f) continue;

    bool overlap = false;
    for (const auto& other : cars) {
      if (std::hypot(cx - other.cx, cy - other.cy) < 6.5f) { overlap = true; break; }
    }
    if (overlap) continue;

    const float sl = rd.slopeAt(along);
    CarSpec car;
    car.cx = cx;
    car.cy = cy;
    car.yaw = rd.vertical ? std::atan2(1.0f, sl) : std::atan2(sl, 1.0f);
    car.z_base = terrain.height(cx, cy);
    car.rgb = kCarPal[rng() % kCarPal.size()];
    cars.push_back(car);
  }

  // 6. Random small LiDAR occlusion shadow patches (kept clear of suggested start/goal pads).
  std::vector<ShadowVoid> shadows;
  for (int i = 0; i < std::clamp(cfg.shadow_hole_count, 0, 40); ++i) {
    ShadowVoid sv;
    sv.x = 6.0f + (sx - 12.0f) * u01(rng);
    sv.y = 6.0f + (sy - 12.0f) * u01(rng);
    if (std::hypot(sv.x - sx0, sv.y - sy0) < 6.0f || std::hypot(sv.x - gx0, sv.y - gy0) < 6.0f) {
      continue;
    }
    sv.rx = 0.6f + 0.9f * u01(rng);
    sv.ry = 0.6f + 0.9f * u01(rng);
    shadows.push_back(sv);
  }

  // 7. OpenMP-parallel ground / road / sidewalk / curb-wall / grass sampling.
  const int gx_n = static_cast<int>(std::ceil(sx / step));
  const int gy_n = static_cast<int>(std::ceil(sy / step));
  std::vector<std::vector<OctreeVertex>> row_chunks(static_cast<std::size_t>(gy_n));
  std::vector<std::size_t> row_road(static_cast<std::size_t>(gy_n), 0);
  std::vector<std::size_t> row_sw(static_cast<std::size_t>(gy_n), 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
  for (int iy = 0; iy < gy_n; ++iy) {
    std::mt19937 lrng(cfg.seed ^ (static_cast<std::uint32_t>(iy) * 2654435761u));
    std::uniform_real_distribution<float> lu(0.0f, 1.0f);
    std::normal_distribution<float> lnz(0.0f, std::max(0.0f, cfg.lidar_noise_std_m));

    auto& out = row_chunks[static_cast<std::size_t>(iy)];
    out.reserve(static_cast<std::size_t>(gx_n));

    for (int ix = 0; ix < gx_n; ++ix) {
      const float x = (static_cast<float>(ix) + 0.15f + 0.70f * lu(lrng)) * step;
      const float y = (static_cast<float>(iy) + 0.15f + 0.70f * lu(lrng)) * step;
      if (x >= sx || y >= sy) continue;

      // Skip inside building footprints (ground is occluded under buildings).
      bool under_bldg = false;
      for (const auto& b : buildings) {
        if (x > b.x0 + 0.1f && x < b.x1 - 0.1f && y > b.y0 + 0.1f && y < b.y1 - 0.1f) {
          under_bldg = true;
          break;
        }
      }
      if (under_bldg) continue;

      // Skip random scan shadow holes.
      bool in_shadow = false;
      for (const auto& sh : shadows) {
        const float dx = (x - sh.x) / sh.rx;
        const float dy = (y - sh.y) / sh.ry;
        if (dx * dx + dy * dy < 1.0f && lu(lrng) < 0.85f) {
          in_shadow = true;
          break;
        }
      }
      if (in_shadow) continue;

      // Canopy attenuation over ground returns underneath trees.
      bool under_tree = false;
      for (const auto& t : trees) {
        if (std::hypot(x - t.x, y - t.y) < t.crown_r) {
          under_tree = true;
          break;
        }
      }
      if (under_tree && lu(lrng) > cfg.canopy_penetration) continue;

      bool is_road = false, is_sw = false, is_stripe = false, is_alley = false;
      float bump_dz = 0.0f, dist_edge = 0.0f;
      classifyGroundXY(x, y, is_road, is_sw, is_stripe, is_alley, bump_dz, dist_edge);

      float z = terrain.height(x, y);
      const Eigen::Vector3f tn = terrain.normal(x, y);
      std::uint8_t r = 92, g = 128, b = 74, cls = 3, inten = 140;

      if (is_road) {
        z += bump_dz;
        cls = 1;
        inten = is_stripe ? 240 : 195;
        if (bump_dz > 0.04f) {
          const bool yellow = (static_cast<int>(std::floor((x + y) * 2.0f)) & 1) == 0;
          r = yellow ? 215 : 55;
          g = yellow ? 178 : 58;
          b = yellow ? 38 : 62;
        } else if (is_stripe) {
          r = 228; g = 230; b = 232;
        } else if (is_alley) {
          r = 118; g = 110; b = 100;
        } else {
          const int jitter = static_cast<int>((lu(lrng) - 0.5f) * 14.0f);
          r = static_cast<std::uint8_t>(std::clamp(66 + jitter, 40, 100));
          g = static_cast<std::uint8_t>(std::clamp(70 + jitter, 42, 105));
          b = static_cast<std::uint8_t>(std::clamp(76 + jitter, 46, 112));
        }
        ++row_road[static_cast<std::size_t>(iy)];
      } else if (is_sw) {
        z += cfg.curb_height_m;
        cls = 2;
        inten = 205;
        const int jitter = static_cast<int>((lu(lrng) - 0.5f) * 12.0f);
        r = static_cast<std::uint8_t>(std::clamp(168 + jitter, 140, 200));
        g = static_cast<std::uint8_t>(std::clamp(170 + jitter, 142, 202));
        b = static_cast<std::uint8_t>(std::clamp(174 + jitter, 145, 206));
        ++row_sw[static_cast<std::size_t>(iy)];

        // Sample crisp vertical curb face points right along the road-sidewalk boundary.
        if (dist_edge < step * 1.1f && cfg.curb_height_m > 0.04f) {
          out.push_back(makeVert(
              x, y, terrain.height(x, y) + 0.5f * cfg.curb_height_m + lnz(lrng),
              140, 142, 146, 6, Eigen::Vector3f(1.0f, 0.0f, 0.0f), 175));
        }
      } else {
        // Natural park / grass / soil lot with mild micro-roughness.
        z += cfg.curb_height_m + 0.03f * (lu(lrng) - 0.5f);
        cls = 3;
        const int jitter = static_cast<int>((lu(lrng) - 0.5f) * 24.0f);
        r = static_cast<std::uint8_t>(std::clamp(88 + jitter, 50, 130));
        g = static_cast<std::uint8_t>(std::clamp(126 + jitter, 80, 170));
        b = static_cast<std::uint8_t>(std::clamp(68 + jitter, 40, 105));
      }

      out.push_back(makeVert(x, y, z + lnz(lrng), r, g, b, cls, tn, inten));
    }
  }

  std::vector<OctreeVertex> cloud;
  std::size_t base_total = 0;
  SyntheticCityStats stats;
  for (int iy = 0; iy < gy_n; ++iy) {
    base_total += row_chunks[static_cast<std::size_t>(iy)].size();
    stats.road_points += row_road[static_cast<std::size_t>(iy)];
    stats.sidewalk_points += row_sw[static_cast<std::size_t>(iy)];
  }
  cloud.reserve(base_total + base_total / 2 + 50000);
  for (auto& rc : row_chunks) {
    cloud.insert(cloud.end(), rc.begin(), rc.end());
  }
  if (progress_cb) progress_cb(0.55f);

  // 8. Sample 3D buildings (all 4 textured facades + flat/pitched roofs).
  const float bstep = std::max(step * 1.15f, 0.18f);
  for (const auto& b : buildings) {
    const float z_top = b.z_base + b.height;
    const float bw = b.x1 - b.x0;
    const float bh = b.y1 - b.y0;

    // 4 vertical facades
    auto sampleWall = [&](float ax, float ay, float bx_w, float by_w, const Eigen::Vector3f& wn) {
      const float len = std::hypot(bx_w - ax, by_w - ay);
      const int nu = std::max(2, static_cast<int>(std::ceil(len / bstep)));
      const int nv = std::max(2, static_cast<int>(std::ceil(b.height / (bstep * 1.4f))));
      for (int iv = 0; iv < nv; ++iv) {
        const float v_frac = (static_cast<float>(iv) + 0.5f) / static_cast<float>(nv);
        const float z = b.z_base + v_frac * b.height;
        const bool window_row = (std::fmod(z - b.z_base, 3.2f) > 1.2f &&
                                 std::fmod(z - b.z_base, 3.2f) < 2.4f);
        for (int iu = 0; iu < nu; ++iu) {
          const float u_frac = (static_cast<float>(iu) + 0.5f) / static_cast<float>(nu);
          const float x = ax + u_frac * (bx_w - ax);
          const float y = ay + u_frac * (by_w - ay);
          const bool win = window_row && (std::fmod(u_frac * len, 2.4f) > 0.6f &&
                                          std::fmod(u_frac * len, 2.4f) < 1.8f);
          const std::uint8_t wr = win ? 55 : b.wall_rgb[0];
          const std::uint8_t wg = win ? 78 : b.wall_rgb[1];
          const std::uint8_t wb = win ? 105 : b.wall_rgb[2];
          cloud.push_back(makeVert(x, y, z + noise_z(rng), wr, wg, wb, 6, wn, win ? 90 : 185));
          ++stats.building_points;
        }
      }
    };
    sampleWall(b.x0, b.y0, b.x1, b.y0, Eigen::Vector3f(0.0f, -1.0f, 0.0f));
    sampleWall(b.x1, b.y0, b.x1, b.y1, Eigen::Vector3f(1.0f, 0.0f, 0.0f));
    sampleWall(b.x1, b.y1, b.x0, b.y1, Eigen::Vector3f(0.0f, 1.0f, 0.0f));
    sampleWall(b.x0, b.y1, b.x0, b.y0, Eigen::Vector3f(-1.0f, 0.0f, 0.0f));

    // Roof surface (flat or pitched gable)
    const int rnx = std::max(2, static_cast<int>(std::ceil(bw / bstep)));
    const int rny = std::max(2, static_cast<int>(std::ceil(bh / bstep)));
    const float ridge_h = b.pitched_roof ? std::min(3.0f, 0.25f * std::min(bw, bh)) : 0.0f;
    for (int ry = 0; ry < rny; ++ry) {
      const float fy = (static_cast<float>(ry) + 0.5f) / static_cast<float>(rny);
      const float y = b.y0 + fy * bh;
      for (int rx = 0; rx < rnx; ++rx) {
        const float fx = (static_cast<float>(rx) + 0.5f) / static_cast<float>(rnx);
        const float x = b.x0 + fx * bw;
        const float pitch_dz = b.pitched_roof ? (ridge_h * (1.0f - 2.0f * std::abs(fx - 0.5f))) : 0.0f;
        const Eigen::Vector3f rn = b.pitched_roof
                                       ? Eigen::Vector3f((fx < 0.5f ? -1.0f : 1.0f) * 0.35f, 0.0f, 1.0f).normalized()
                                       : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        cloud.push_back(makeVert(
            x, y, z_top + pitch_dz + noise_z(rng),
            b.roof_rgb[0], b.roof_rgb[1], b.roof_rgb[2], 6, rn, 175));
        ++stats.building_points;
      }
    }
  }
  stats.buildings_placed = static_cast<int>(buildings.size());

  // 9. Sample 3D street-side trees (cylindrical trunks + multi-lobe volumetric canopy crowns).
  for (const auto& t : trees) {
    // Trunk (cls = 6 solid obstacle)
    const int tn_z = std::max(8, static_cast<int>(std::ceil(t.trunk_h / 0.18f)));
    for (int iz = 0; iz < tn_z; ++iz) {
      const float z = t.z_base + (static_cast<float>(iz) / static_cast<float>(tn_z)) * t.trunk_h;
      for (int ia = 0; ia < 8; ++ia) {
        const float a = 2.0f * kPiF * static_cast<float>(ia) / 8.0f + 0.2f * u01(rng);
        const float r_tr = 0.20f;
        cloud.push_back(makeVert(
            t.x + r_tr * std::cos(a), t.y + r_tr * std::sin(a), z,
            96, 68, 46, 6, Eigen::Vector3f(std::cos(a), std::sin(a), 0.0f), 130));
        ++stats.car_trunk_points;
      }
    }
    // Canopy foliage crown (cls = 4 overhead canopy!)
    const int n_fol = static_cast<int>(std::clamp(t.crown_r * t.crown_r * density * 0.9f, 120.0f, 1400.0f));
    for (int k = 0; k < n_fol; ++k) {
      const float cos_th = -1.0f + 2.0f * u01(rng);
      const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
      const float phi = 2.0f * kPiF * u01(rng);
      const float rad = t.crown_r * (0.45f + 0.55f * std::cbrt(u01(rng)));
      const float px = t.x + rad * sin_th * std::cos(phi);
      const float py = t.y + rad * sin_th * std::sin(phi);
      const float pz = t.crown_z + rad * 0.78f * cos_th;
      const int g_var = static_cast<int>((u01(rng) - 0.5f) * 45.0f);
      cloud.push_back(makeVert(
          px, py, pz,
          static_cast<std::uint8_t>(std::clamp(44 + g_var / 2, 20, 85)),
          static_cast<std::uint8_t>(std::clamp(118 + g_var, 70, 175)),
          static_cast<std::uint8_t>(std::clamp(42 + g_var / 2, 20, 80)),
          4, Eigen::Vector3f(sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th), 115));
      ++stats.canopy_bridge_points;
    }
  }
  stats.trees_placed = static_cast<int>(trees.size());

  // 10. Sample overhead pedestrian skybridges (deck + parapets + sidewalk support pillars).
  for (const auto& br : bridges) {
    const int nl = std::max(8, static_cast<int>(std::ceil(br.length / step)));
    const int nw = std::max(4, static_cast<int>(std::ceil(br.width / step)));
    for (int il = 0; il < nl; ++il) {
      const float fl = (static_cast<float>(il) + 0.5f) / static_cast<float>(nl) - 0.5f;
      for (int iw = 0; iw < nw; ++iw) {
        const float fw = (static_cast<float>(iw) + 0.5f) / static_cast<float>(nw) - 0.5f;
        const float dx = br.spans_vertical_road ? (fl * br.length) : (fw * br.width);
        const float dy = br.spans_vertical_road ? (fw * br.width) : (fl * br.length);
        // Bottom soffit + top walkway deck (cls = 4 overhead structure)
        cloud.push_back(makeVert(
            br.cx + dx, br.cy + dy, br.z_deck + noise_z(rng),
            162, 168, 178, 4, Eigen::Vector3f(0.0f, 0.0f, -1.0f), 185));
        cloud.push_back(makeVert(
            br.cx + dx, br.cy + dy, br.z_deck + 0.42f + noise_z(rng),
            188, 192, 198, 4, Eigen::Vector3f(0.0f, 0.0f, 1.0f), 195));
        stats.canopy_bridge_points += 2;
        // Side safety railings
        if (iw == 0 || iw == nw - 1) {
          for (float rz = 0.5f; rz <= 1.25f; rz += 0.35f) {
            cloud.push_back(makeVert(
                br.cx + dx, br.cy + dy, br.z_deck + rz,
                110, 125, 145, 4, Eigen::Vector3f(0.0f, 0.0f, 1.0f), 170));
            ++stats.canopy_bridge_points;
          }
        }
      }
    }
    // Two sidewalk support columns at ends (cls = 6 solid obstacle)
    for (const float end_s : {-0.46f, 0.46f}) {
      const float px = br.cx + (br.spans_vertical_road ? end_s * br.length : 0.0f);
      const float py = br.cy + (br.spans_vertical_road ? 0.0f : end_s * br.length);
      for (float z = br.z_ground; z <= br.z_deck; z += 0.22f) {
        for (int ia = 0; ia < 8; ++ia) {
          const float a = 2.0f * kPiF * static_cast<float>(ia) / 8.0f;
          cloud.push_back(makeVert(
              px + 0.35f * std::cos(a), py + 0.35f * std::sin(a), z,
              150, 154, 160, 6, Eigen::Vector3f(std::cos(a), std::sin(a), 0.0f), 180));
          ++stats.building_points;
        }
      }
    }
  }
  stats.bridges_placed = static_cast<int>(bridges.size());

  // 11. Sample parked cars (two-box automotive shells, cls = 6).
  const float cstep = std::max(step * 1.1f, 0.16f);
  for (const auto& car : cars) {
    const float cyaw = std::cos(car.yaw);
    const float syaw = std::sin(car.yaw);
    auto pushCarPt = [&](float lx, float ly, float lz, const Eigen::Vector3f& ln) {
      const float wx = car.cx + cyaw * lx - syaw * ly;
      const float wy = car.cy + syaw * lx + cyaw * ly;
      const float wz = car.z_base + lz;
      const Eigen::Vector3f wn(cyaw * ln.x() - syaw * ln.y(),
                               syaw * ln.x() + cyaw * ln.y(), ln.z());
      cloud.push_back(makeVert(wx, wy, wz + noise_z(rng), car.rgb[0], car.rgb[1], car.rgb[2], 6, wn, 210));
      ++stats.car_trunk_points;
    };
    const float hl = 0.5f * car.length;
    const float hw = 0.5f * car.width;
    for (float lx = -hl; lx <= hl; lx += cstep) {
      const bool cabin = (lx >= -0.45f * hl && lx <= 0.35f * hl);
      const float top_h = cabin ? car.height : (0.58f * car.height);
      for (float ly = -hw; ly <= hw; ly += cstep) {
        pushCarPt(lx, ly, top_h, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
      }
      for (float lz = 0.25f; lz <= top_h; lz += cstep) {
        pushCarPt(lx, -hw, lz, Eigen::Vector3f(0.0f, -1.0f, 0.0f));
        pushCarPt(lx, hw, lz, Eigen::Vector3f(0.0f, 1.0f, 0.0f));
      }
    }
  }
  stats.cars_placed = static_cast<int>(cars.size());

  // 12. Inject small fraction of stray LiDAR outliers (testing outlier-immune ground/cone filters).
  const std::size_t n_out = static_cast<std::size_t>(
      static_cast<float>(cloud.size()) * std::clamp(cfg.outlier_ratio, 0.0f, 0.02f));
  for (std::size_t k = 0; k < n_out; ++k) {
    const float ox = sx * u01(rng);
    const float oy = sy * u01(rng);
    const float base_z = terrain.height(ox, oy);
    const float oz = base_z + ((u01(rng) < 0.5f) ? (-1.5f - 3.5f * u01(rng)) : (18.0f + 12.0f * u01(rng)));
    cloud.push_back(makeVert(ox, oy, oz, 220, 60, 220, 6, Eigen::Vector3f(0.0f, 0.0f, 1.0f), 60));
  }

  // Shift Z so minimum terrain elevation starts near 0 m for clean visualization.
  float min_gnd_z = std::numeric_limits<float>::infinity();
  for (const auto& v : cloud) {
    if (v.cls == 1) min_gnd_z = std::min(min_gnd_z, v.z);
  }
  if (std::isfinite(min_gnd_z)) {
    for (auto& v : cloud) {
      v.z -= min_gnd_z;
      v.scalar = v.z;
    }
  }

  // Suggested Start/Goal elevation after Z shift (on opposite corners of the outer boulevard network).
  stats.suggested_start = Eigen::Vector3f(sx0, sy0, terrain.height(sx0, sy0) - (std::isfinite(min_gnd_z) ? min_gnd_z : 0.0f));
  stats.suggested_goal = Eigen::Vector3f(gx0, gy0, terrain.height(gx0, gy0) - (std::isfinite(min_gnd_z) ? min_gnd_z : 0.0f));
  stats.total_points = cloud.size();

  if (out_stats) *out_stats = stats;
  if (progress_cb) progress_cb(1.0f);
  return cloud;
}

}  // namespace tkp
