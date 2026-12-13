#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/rising_plane_ground.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct EvalMetrics {
  std::uint64_t tp = 0;
  std::uint64_t fp = 0;
  std::uint64_t fn = 0;
  std::uint64_t tn = 0;

  double precision() const { return (tp + fp > 0) ? (100.0 * tp / (tp + fp)) : 0.0; }
  double recall() const { return (tp + fn > 0) ? (100.0 * tp / (tp + fn)) : 0.0; }
  double f1() const {
    const double p = precision(), r = recall();
    return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
  }
  double iou() const { return (tp + fp + fn > 0) ? (100.0 * tp / (tp + fp + fn)) : 0.0; }
};

void runAndEvaluate(
    const std::string& label,
    const tkp::OctreeStore& store,
    const tkp::RisingPlaneOptions& opts) {
  std::cout << "\n========================================================================\n"
            << "CONFIG: " << label << "\n"
            << "  scales=" << opts.num_scales
            << ", fine_tile=" << opts.tile_size_m << "m"
            << ", fine_subcell=" << opts.subcell_size_m << "m"
            << ", overlap=" << (opts.overlap_ratio * 100.0f) << "%"
            << ", lift=" << opts.upward_lift_ratio
            << ", g_band=" << opts.ground_band_m << "m"
            << ", raw_polish=" << (opts.raw_point_polish ? "ON" : "OFF") << "\n";

  const auto t0 = std::chrono::steady_clock::now();
  const auto res = tkp::fitRisingRigidPlanesOnOctree(store, opts);
  const double fit_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();

  for (const auto& lv : res.pyramid_levels) {
    std::cout << "  [Scale " << lv.scale_idx << "] h=" << std::fixed << std::setprecision(2)
              << lv.subcell_size_m << "m, L=" << lv.tile_size_m << "m ("
              << lv.tiles_x << "x" << lv.tiles_y << " tiles, valid=" << lv.valid_tiles
              << ", bridged=" << lv.bridged_tiles << ", corr_up=" << lv.corridor_up_m
              << "m, pts=" << lv.gated_points << ") in " << std::setprecision(1)
              << lv.total_ms << " ms\n";
  }

  // Evaluate on ALL points in the .tkoc (measuring runtime + confusion against GOOSE semantic cls labels).
  const auto t_eval0 = std::chrono::steady_clock::now();
  std::uint64_t tot_ground = 0, tot_obs = 0, tot_canopy = 0, tot_under = 0, tot_uncov = 0;
  std::uint64_t gt_cls1 = 0, gt_cls2 = 0, gt_cls4 = 0, gt_cls6 = 0;
  std::uint64_t pred_g_on_cls1 = 0, pred_g_on_cls2 = 0, pred_g_on_cls4 = 0, pred_g_on_cls6 = 0;
  double sum_h_cls1 = 0.0, sum_h_cls2 = 0.0, sum_h_cls4 = 0.0, sum_h_cls6 = 0.0;
  std::uint64_t cls1_below = 0, cls1_above = 0;
  EvalMetrics strict_bare;   // GT positive = cls 1 (bare gravel/road/soil/leaves); GT neg = cls 4, 6
  EvalMetrics full_terrain;  // GT positive = cls 1 or 2 (bare ground + low/high grass); GT neg = cls 4, 6

  std::vector<tkp::OctreeVertex> buf;
  const std::size_t n_nodes = store.nodes().size();
  for (std::size_t nid = 0; nid < n_nodes; ++nid) {
    if (!store.readNodeVertices(static_cast<std::uint32_t>(nid), buf)) continue;
    std::vector<std::uint8_t> gt_cls(buf.size());
    for (std::size_t i = 0; i < buf.size(); ++i) gt_cls[i] = buf[i].cls;

    std::size_t cg = 0, co = 0, cc = 0, cu = 0, cv = 0;
    tkp::classifyPointsWithRisingPlanes(res, buf, &cg, &co, &cc, &cu, &cv);
    tot_ground += cg;
    tot_obs += co;
    tot_canopy += cc;
    tot_under += cu;
    tot_uncov += cv;

    for (std::size_t i = 0; i < buf.size(); ++i) {
      const std::uint8_t gt = gt_cls[i];
      if (gt == 0u) continue;  // Unlabeled frame or void (ego_vehicle/outlier/sky)
      const bool pred_g = (buf[i].cls == 1u);
      const double h = static_cast<double>(buf[i].scalar);

      if (gt == 1u) {
        ++gt_cls1;
        sum_h_cls1 += h;
        if (pred_g) {
          ++pred_g_on_cls1;
          ++strict_bare.tp;
          ++full_terrain.tp;
        } else {
          if (h < -static_cast<double>(opts.below_ground_tol_m)) ++cls1_below;
          else ++cls1_above;
          ++strict_bare.fn;
          ++full_terrain.fn;
        }
      } else if (gt == 2u) {
        ++gt_cls2;
        sum_h_cls2 += h;
        if (pred_g) {
          ++pred_g_on_cls2;
          ++full_terrain.tp;
        } else {
          ++full_terrain.fn;
        }
      } else if (gt == 4u) {
        ++gt_cls4;
        sum_h_cls4 += h;
        if (pred_g) {
          ++pred_g_on_cls4;
          ++strict_bare.fp;
          ++full_terrain.fp;
        } else {
          ++strict_bare.tn;
          ++full_terrain.tn;
        }
      } else if (gt == 6u) {
        ++gt_cls6;
        sum_h_cls6 += h;
        if (pred_g) {
          ++pred_g_on_cls6;
          ++strict_bare.fp;
          ++full_terrain.fp;
        } else {
          ++strict_bare.tn;
          ++full_terrain.tn;
        }
      }
    }
  }
  const double eval_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_eval0).count();

  std::cout << std::fixed << std::setprecision(1)
            << "  Timing: fit=" << fit_ms << " ms (bin=" << res.binning_ms
            << " ms, solve=" << res.solve_ms << " ms, raw_polish=" << res.raw_polish_ms
            << " ms), classify_18.7M=" << eval_ms << " ms\n"
            << "  Tiles: valid=" << res.valid_tiles << ", bridged=" << res.bridged_tiles
            << ", raw_polished=" << res.raw_polished_tiles
            << ", mean_slope=" << std::setprecision(2) << res.mean_slope_deg
            << " deg, max_slope=" << res.max_slope_deg
            << " deg, mean_rms=" << (res.mean_contact_rms_m * 100.0) << " cm\n"
            << "  All-Map Counts (" << res.total_points << " pts): ground=" << tot_ground
            << ", obstacle=" << tot_obs << ", canopy=" << tot_canopy
            << ", underground=" << tot_under << ", uncovered=" << tot_uncov << "\n";

  const std::uint64_t total_labeled = gt_cls1 + gt_cls2 + gt_cls4 + gt_cls6;
  if (total_labeled > 0) {
    std::cout << "  GOOSE Official Semantic GT (" << total_labeled << " labeled pts, excl. ego_vehicle/void):\n"
              << "    GT cls=1 (gravel/leaves):       " << gt_cls1
              << " -> pred_ground=" << std::setprecision(2)
              << (gt_cls1 ? 100.0 * pred_g_on_cls1 / gt_cls1 : 0.0) << "% (mean_h="
              << (gt_cls1 ? sum_h_cls1 / gt_cls1 : 0.0) << "m, miss_below=" << cls1_below
              << ", miss_above=" << cls1_above << ")\n"
              << "    GT cls=2 (low_grass/high_grass):" << gt_cls2
              << " -> pred_ground="
              << (gt_cls2 ? 100.0 * pred_g_on_cls2 / gt_cls2 : 0.0) << "% (mean_h="
              << (gt_cls2 ? sum_h_cls2 / gt_cls2 : 0.0) << "m)\n"
              << "    GT cls=4 (forest/bush):         " << gt_cls4
              << " -> false_ground="
              << (gt_cls4 ? 100.0 * pred_g_on_cls4 / gt_cls4 : 0.0) << "% (mean_h="
              << (gt_cls4 ? sum_h_cls4 / gt_cls4 : 0.0) << "m)\n"
              << "    GT cls=6 (trunk/debris/person): " << gt_cls6
              << " -> false_ground="
              << (gt_cls6 ? 100.0 * pred_g_on_cls6 / gt_cls6 : 0.0) << "% (mean_h="
              << (gt_cls6 ? sum_h_cls6 / gt_cls6 : 0.0) << "m)\n"
              << "    [Strict Bare Ground: cls=1 vs {4,6}]    Prec=" << strict_bare.precision()
              << "%  Rec=" << strict_bare.recall()
              << "%  F1=" << strict_bare.f1()
              << "%  IoU=" << strict_bare.iou() << "%\n"
              << "    [Full Terrain: cls={1,2} vs {4,6}]      Prec=" << full_terrain.precision()
              << "%  Rec=" << full_terrain.recall()
              << "%  F1=" << full_terrain.f1()
              << "%  IoU=" << full_terrain.iou() << "%\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <input.tkoc>\n";
    return 1;
  }

  tkp::OctreeStore store;
  if (!store.open(argv[1])) {
    std::cerr << "Failed to open .tkoc file: " << argv[1] << "\n";
    return 1;
  }

  std::cout << "Opened " << argv[1] << " (" << store.header().total_points
            << " points, " << store.header().node_count << " nodes)\n";

  // 1. Single-scale baseline (L=6m, h=0.40m, no pyramid, no raw polish)
  {
    tkp::RisingPlaneOptions opts;
    opts.num_scales = 1;
    opts.tile_size_m = 6.0f;
    opts.subcell_size_m = 0.40f;
    opts.raw_point_polish = false;
    runAndEvaluate("Single-Scale (L=6m, h=0.40m, no raw polish)", store, opts);
  }

  // 2. 3-Scale Scale-Space Pyramid (2.0m/16m -> 1.0m/8m -> 0.5m/4m) without raw polish
  {
    tkp::RisingPlaneOptions opts;
    opts.num_scales = 3;
    opts.tile_size_m = 4.0f;
    opts.subcell_size_m = 0.50f;
    opts.raw_point_polish = false;
    runAndEvaluate("3-Scale Pyramid (2m/16m -> 1m/8m -> 0.5m/4m, no raw polish)", store, opts);
  }

  // 3. 3-Scale Scale-Space Pyramid + Area-Balanced Raw-Point Polish (default!)
  {
    tkp::RisingPlaneOptions opts;
    opts.num_scales = 3;
    opts.tile_size_m = 4.0f;
    opts.subcell_size_m = 0.50f;
    opts.raw_point_polish = true;
    runAndEvaluate("3-Scale Pyramid (2m/16m -> 1m/8m -> 0.5m/4m) + Raw-Point Polish", store, opts);
  }

  // 4. 4-Scale Fine Pyramid (2.0m/16m -> 1.0m/8m -> 0.5m/4m -> 0.25m/2m) + Raw-Point Polish
  {
    tkp::RisingPlaneOptions opts;
    opts.num_scales = 4;
    opts.tile_size_m = 2.0f;
    opts.subcell_size_m = 0.25f;
    opts.raw_point_polish = true;
    runAndEvaluate("4-Scale Fine Pyramid (2m/16m -> ... -> 0.25m/2m) + Raw-Point Polish", store, opts);
  }

  return 0;
}
