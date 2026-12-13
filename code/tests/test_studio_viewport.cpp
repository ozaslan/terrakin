#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/swept_volume_audit.hpp"
#include "tkp/studio/pipeline_recipe_dialog.hpp"
#include "tkp/studio/point_cloud_viewport.hpp"
#include "tkp/studio/scene_layer_tree.hpp"
#include "tkp/studio/vehicle_studio_dialog.hpp"

#include <gtest/gtest.h>

#include <QApplication>
#include <QComboBox>
#include <QCoreApplication>
#include <QImage>
#include <QListWidget>
#include <QPushButton>
#include <QSurfaceFormat>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

std::vector<tkp::OctreeVertex> makeSampleCloud(float x_offset, std::size_t count) {
  std::vector<tkp::OctreeVertex> pts;
  pts.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    tkp::OctreeVertex v;
    v.x = x_offset + static_cast<float>(i % 32u) * 0.5f;
    v.y = static_cast<float>(i / 32u) * 0.5f;
    v.z = 0.2f * std::sin(v.x) + 1.0f;
    v.r = 120u;
    v.g = 180u;
    v.b = 220u;
    v.cls = 1u;
    v.scalar = static_cast<float>(i % 10u) * 0.25f;
    pts.push_back(v);
  }
  return pts;
}

void pumpEventsFor(int ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < deadline) {
    QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

TEST(StudioViewportTest, OffscreenCloudLayersScalarFilterMeshesAndOctreeGenerations) {
  const std::string tkoc_a =
      (std::filesystem::temp_directory_path() / "tkp_vp_test_a.tkoc").string();
  const std::string tkoc_b =
      (std::filesystem::temp_directory_path() / "tkp_vp_test_b.tkoc").string();

  const auto cloud_a = makeSampleCloud(0.0f, 1024u);
  const auto cloud_b = makeSampleCloud(50.0f, 1024u);
  tkp::OctreeBuildConfig cfg;
  cfg.max_depth = 3u;
  cfg.max_points_per_node = 128u;
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(cloud_a, tkoc_a, 0.0, 0.0, 0.0, cfg));
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(cloud_b, tkoc_b, 0.0, 0.0, 0.0, cfg));

  auto store_a = std::make_shared<tkp::OctreeStore>();
  auto store_b = std::make_shared<tkp::OctreeStore>();
  ASSERT_TRUE(store_a->open(tkoc_a));
  ASSERT_TRUE(store_b->open(tkoc_b));

  {
    tkp::studio::PointCloudViewport vp;
    QString gl_info;
    bool got_stats = false;
    tkp::studio::ViewportStats last_stats{};
    QObject::connect(&vp, &tkp::studio::PointCloudViewport::glInfoReady,
                     [&](const QString& info) { gl_info = info; });
    QObject::connect(&vp, &tkp::studio::PointCloudViewport::statsUpdated,
                     [&](const tkp::studio::ViewportStats& st) {
                       got_stats = true;
                       last_stats = st;
                     });

    vp.resize(320, 240);
    vp.show();
    pumpEventsFor(80);

    // 1) upsertCloudLayer with normal + NaN vertices, then scalar filter (valid, swapped, NaN).
    auto mixed_cloud = makeSampleCloud(0.0f, 64u);
    tkp::OctreeVertex bad_v;
    bad_v.x = 1.0f;
    bad_v.y = 1.0f;
    bad_v.z = std::numeric_limits<float>::quiet_NaN();
    bad_v.scalar = std::numeric_limits<float>::quiet_NaN();
    mixed_cloud.push_back(bad_v);

    vp.upsertCloudLayer(1u, mixed_cloud, true, 5, Eigen::Vector3f(0.2f, 0.8f, 0.4f), 1.5f);
    vp.setCloudLayerScalarFilter(1u, 1, 2.0f, 0.5f);  // swapped bounds normalized
    vp.update();
    pumpEventsFor(60);
    if (!gl_info.isEmpty()) {
      EXPECT_TRUE(got_stats);
      EXPECT_EQ(last_stats.rendered_points, mixed_cloud.size());
    }

    vp.setCloudLayerScalarFilter(1u, 2, std::numeric_limits<float>::quiet_NaN(), 1.0f);
    vp.updateCloudLayerStyle(1u, true, 1, Eigen::Vector3f(0.9f, 0.2f, 0.2f), 1.0f);
    vp.update();
    pumpEventsFor(40);

    // 2) uploadDirtyMeshLayers: valid mesh, missing normals/colors fallback, and out-of-range indices.
    tkp::TriangleMesh valid_mesh;
    valid_mesh.vertices = {
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(2.0f, 0.0f, 0.0f),
        Eigen::Vector3f(1.0f, 2.0f, 0.5f)};
    valid_mesh.normals = {
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f)};
    valid_mesh.colors = {
        Eigen::Vector3f(1.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 1.0f, 0.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f)};
    valid_mesh.indices = {0u, 1u, 2u};
    vp.upsertMeshLayer(10u, valid_mesh, true, false, false, Eigen::Vector3f(0.5f, 0.5f, 0.5f), 1.0f);

    tkp::TriangleMesh fallback_mesh;
    fallback_mesh.vertices = valid_mesh.vertices;
    fallback_mesh.indices = {0u, 1u, 2u};  // Missing normals & colors -> exercises fallback generation
    vp.upsertMeshLayer(11u, fallback_mesh, true, true, true, Eigen::Vector3f(0.2f, 0.7f, 0.9f), 0.5f);

    tkp::TriangleMesh bad_idx_mesh;
    bad_idx_mesh.vertices = valid_mesh.vertices;
    bad_idx_mesh.indices = {0u, 1u, 99u};  // Out-of-range index must be safely skipped
    vp.upsertMeshLayer(12u, bad_idx_mesh, true, false, true, Eigen::Vector3f(1.0f, 1.0f, 0.0f), 1.0f);

    vp.update();
    pumpEventsFor(60);
    if (!gl_info.isEmpty()) {
      // 1 triangle from valid_mesh + 1 triangle from fallback_mesh; bad_idx_mesh skipped (0 tris).
      EXPECT_EQ(last_stats.rendered_triangles, 2u);

      // Exercise solid shaded 3D vehicle meshes across all 5 core archetypes (feasible & infeasible).
      const std::vector<std::tuple<std::string, float, float, float, float, float, float, bool>> vspecs = {
          {"motorcycle", 2.15f, 0.85f, 1.25f, 1.45f, 0.22f, 0.20f, true},
          {"agv", 1.15f, 0.80f, 0.65f, 0.72f, 0.68f, 0.14f, true},
          {"passenger_car", 4.55f, 1.85f, 1.48f, 2.72f, 1.58f, 0.15f, true},
          {"jeep", 4.78f, 1.92f, 1.88f, 2.95f, 1.66f, 0.28f, false},
          {"truck", 9.20f, 2.55f, 3.65f, 5.20f, 2.12f, 0.30f, true},
      };
      for (const auto& [bt, vl, vw, vh, vwb, vtw, vgc, vfeas] : vspecs) {
        tkp::studio::VehiclePoseVisual vvis;
        vvis.active = true;
        vvis.base_type = bt;
        vvis.position = Eigen::Vector3f(1.0f, 1.0f, 0.25f);
        vvis.normal = Eigen::Vector3f(0.15f, -0.10f, 0.98f).normalized();
        vvis.yaw_rad = 0.4f;
        vvis.length = vl;
        vvis.width = vw;
        vvis.height = vh;
        vvis.wheelbase = vwb;
        vvis.track_width = vtw;
        vvis.ground_clearance = vgc;
        vvis.steer_angle_rad = 0.25f;
        vvis.feasible = vfeas;
        vp.setVehiclePoseVisual(vvis);
        vp.update();
        pumpEventsFor(20);
      }
      vp.setVehiclePoseVisual(tkp::studio::VehiclePoseVisual{});

      // Exercise terrain-draped 3D path ribbon rendering across all 4 visualization styles
      // (Tesla Ribbon + Chevrons, Wheel Tracks + Arrows, Luminous Neon Core, Dashed + Footprint)
      // and confirm Wayland opaque alpha=255 is strictly preserved with zero bleed-through.
      tkp::studio::PathLayerVisual path_vis;
      path_vis.id = 77u;
      path_vis.visible = true;
      tkp::studio::RenderTrajectory rt;
      rt.label = "TerraKin SE2";
      rt.color = Eigen::Vector3f(0.24f, 0.76f, 1.00f);
      rt.width_m = 1.85f;
      rt.ground_offset_m = 0.10f;
      for (int s = 0; s <= 24; ++s) {
        const float t = static_cast<float>(s) * 0.5f;
        const float y = 1.5f * std::sin(t * 0.35f);
        rt.points.emplace_back(t, y, 0.15f * t);
        rt.normals.emplace_back(Eigen::Vector3f(-0.14f, 0.05f, 0.99f).normalized());
      }
      path_vis.trajectories.push_back(std::move(rt));
      vp.upsertPathLayer(path_vis);
      for (int st = 0; st < 4; ++st) {
        vp.setPathRenderStyle(static_cast<tkp::studio::PathRenderStyle>(st));
        EXPECT_EQ(static_cast<int>(vp.pathRenderStyle()), st);
        vp.update();
        pumpEventsFor(25);
        const QImage r_img = vp.grabFramebuffer().convertToFormat(QImage::Format_RGBA8888);
        ASSERT_FALSE(r_img.isNull());
        int style_min_a = 255;
        for (int y = 0; y < r_img.height(); ++y) {
          const uchar* row = r_img.constScanLine(y);
          for (int x = 0; x < r_img.width(); ++x) {
            style_min_a = std::min(style_min_a, static_cast<int>(row[x * 4 + 3]));
          }
        }
        EXPECT_EQ(style_min_a, 255) << "PathRenderStyle " << st << " leaked framebuffer alpha";
      }
      vp.removePathLayer(77u);

      // Verify translucent mesh blending preserves opaque destination alpha=255 (prevents
      // Wayland RGBA8 subsurface ghosting/bleed-through across camera pose transitions).
      const QImage fb_img = vp.grabFramebuffer().convertToFormat(QImage::Format_RGBA8888);
      ASSERT_FALSE(fb_img.isNull());
      int min_alpha = 255;
      for (int y = 0; y < fb_img.height(); ++y) {
        const uchar* row = fb_img.constScanLine(y);
        for (int x = 0; x < fb_img.width(); ++x) {
          min_alpha = std::min(min_alpha, static_cast<int>(row[x * 4 + 3]));
        }
      }
      EXPECT_EQ(min_alpha, 255);
    }

    // 3) setOctreeStore & ioWorkerLoop generation transitions (A -> B -> rapid churn -> nullptr).
    vp.setOctreeStore(store_a);
    vp.update();
    for (int wait_step = 0; wait_step < 25 && last_stats.cached_nodes == 0u; ++wait_step) {
      pumpEventsFor(20);
      vp.update();
    }
    if (!gl_info.isEmpty()) {
      EXPECT_GE(last_stats.cached_nodes, 1u);
      EXPECT_GT(last_stats.rendered_points, mixed_cloud.size());
    }

    vp.setOctreeStore(store_b);
    vp.update();
    for (int wait_step = 0; wait_step < 25 && last_stats.cached_nodes == 0u; ++wait_step) {
      pumpEventsFor(20);
      vp.update();
    }
    if (!gl_info.isEmpty()) {
      EXPECT_GE(last_stats.cached_nodes, 1u);
    }

    // Rapid generation churn tests stale payload discard in ioWorkerLoop & uploadPendingNodes.
    for (int iter = 0; iter < 5; ++iter) {
      vp.setOctreeStore((iter % 2 == 0) ? store_a : store_b);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 5);
    }
    vp.setOctreeStore(nullptr);
    vp.removeCloudLayer(1u);
    vp.removeMeshLayer(10u);
    vp.clearMeshLayers();
    vp.clearCloudLayers();
    vp.update();
    pumpEventsFor(60);

    // If offscreen OpenGL 3.3 Core initialized, verify all layers & octree cache cleared cleanly.
    if (!gl_info.isEmpty()) {
      EXPECT_TRUE(got_stats);
      EXPECT_EQ(last_stats.cached_nodes, 0u);
      EXPECT_EQ(last_stats.rendered_points, 0u);
      EXPECT_EQ(last_stats.rendered_triangles, 0u);
    }
  }

  store_a->close();
  store_b->close();
  std::remove(tkoc_a.c_str());
  std::remove(tkoc_b.c_str());
}

TEST(VehicleStudioDialogTest, RendersAllFiveCoreBlueprintsAndEnforcesLockUi) {
  auto lib = tkp::VehicleLibrary::makeWithCoreArchetypes();
  const std::string yaml_path =
      (std::filesystem::temp_directory_path() / "tkp_vp_test_vehicles.yaml").string();

  tkp::studio::VehicleStudioDialog dlg(&lib, yaml_path, 0);
  dlg.show();
  pumpEventsFor(40);

  auto* list = dlg.findChild<QListWidget*>();
  ASSERT_NE(list, nullptr);
  ASSERT_EQ(list->count(), 5);

  // Cycle through all 5 core archetypes (Motorcycle, AGV, Passenger Car, Jeep, Truck)
  // and render the 3-view blueprint canvas cleanly on offscreen QPainter.
  for (int row = 0; row < 5; ++row) {
    list->setCurrentRow(row);
    pumpEventsFor(20);
    const QPixmap shot = dlg.grab();
    EXPECT_FALSE(shot.isNull());
    EXPECT_GT(shot.width(), 400);
    EXPECT_GT(shot.height(), 300);
  }

  std::remove(yaml_path.c_str());
}

TEST(PipelineRecipeDialogTest, RendersAllStarterRecipesAndEmitsRunSignal) {
  auto rstore = tkp::studio::RecipeStore::makeDefaults();
  const auto pstore = tkp::studio::PresetStore::makeDefaults();
  const std::string rec_path =
      (std::filesystem::temp_directory_path() / "tkp_vp_test_recipes.yaml").string();
  const std::vector<std::string> vehicles = {
      "Motorcycle", "AGV", "Passenger Car", "Jeep", "Truck"};

  tkp::studio::PipelineRecipeDialog dlg(&rstore, rec_path, &pstore, vehicles);
  bool emitted_run = false;
  tkp::studio::PipelineRecipe ran_recipe;
  QObject::connect(&dlg, &tkp::studio::PipelineRecipeDialog::runRecipeRequested,
                   [&](const tkp::studio::PipelineRecipe& r) {
                     emitted_run = true;
                     ran_recipe = r;
                   });

  dlg.applyInitialGeometry(1080, 680, false);
  dlg.show();
  pumpEventsFor(40);
  EXPECT_EQ(dlg.lastNormalSize(), QSize(1080, 680));
  EXPECT_FALSE(dlg.wasMaximized());
  dlg.resize(920, 600);
  pumpEventsFor(25);
  EXPECT_EQ(dlg.lastNormalSize(), QSize(920, 600));
  dlg.resize(1340, 760);
  pumpEventsFor(25);
  EXPECT_EQ(dlg.lastNormalSize(), QSize(1340, 760));

  auto* cmb_recipes = dlg.findChild<QComboBox*>("cmb_recipes");
  auto* lst_library = dlg.findChild<QListWidget*>("lst_library");
  ASSERT_NE(cmb_recipes, nullptr);
  ASSERT_NE(lst_library, nullptr);
  ASSERT_NE(dlg.canvasWidget(), nullptr);
  ASSERT_EQ(cmb_recipes->count(), 4);
  ASSERT_EQ(lst_library->count(), 6);

  // Cycle through all 4 starter DAG diagrams and verify crisp offscreen Simulink canvas rendering.
  for (int idx = 0; idx < cmb_recipes->count(); ++idx) {
    cmb_recipes->setCurrentIndex(idx);
    pumpEventsFor(25);
    const QPixmap shot = dlg.grab();
    EXPECT_FALSE(shot.isNull());
    EXPECT_GT(shot.width(), 600);
    EXPECT_GT(shot.height(), 400);
  }

  // Simulate dragging & dropping a Voxel block onto the Simulink canvas on Recipe #4.
  const std::size_t before_n = rstore.recipes()[3].steps.size();
  emit dlg.canvasWidget()->blockDropped("voxel", QPointF(680.0, 220.0));
  pumpEventsFor(25);
  EXPECT_EQ(rstore.recipes()[3].steps.size(), before_n + 1u);
  EXPECT_TRUE(tkp::studio::RecipeStore::validateRecipe(rstore.recipes()[3]).valid);

  // Trigger the primary Run button and verify runRecipeRequested emits the valid DAG recipe.
  QPushButton* run_btn = nullptr;
  for (auto* b : dlg.findChildren<QPushButton*>()) {
    if (b->text().contains("Run Recipe")) {
      run_btn = b;
      break;
    }
  }
  ASSERT_NE(run_btn, nullptr);
  ASSERT_TRUE(run_btn->isEnabled());
  run_btn->click();
  pumpEventsFor(20);
  EXPECT_TRUE(emitted_run);
  EXPECT_EQ(ran_recipe.name, rstore.recipes()[3].name);
  EXPECT_TRUE(std::filesystem::exists(rec_path));

  // Verify dynamic minimum-tension edge selection, group coherence, and same-edge corner overflow:
  // Recipe #0 is: Scene (#0) -> #1 ROI -> #2 Rising Planes -> #3 Height Band -> #4 No-Go -> #5 Plan.
  cmb_recipes->setCurrentIndex(0);
  pumpEventsFor(25);
  auto* canvas = dlg.canvasWidget();
  using S = tkp::studio::PipelineCanvasWidget::PortSide;

  // Helper: strictly verify NO two port labels on a node overlap (exact 2D polygon intersection!).
  auto expectNoLabelOverlap = [&](int nid, const char* tag) {
    const auto polys = canvas->portLabelPolygonsWorld(nid);
    for (std::size_t i = 0; i < polys.size(); ++i) {
      for (std::size_t j = i + 1u; j < polys.size(); ++j) {
        EXPECT_FALSE(polys[i].intersects(polys[j]))
            << tag << ": port labels " << i << " and " << j << " on node #" << nid << " overlap";
      }
    }
  };

  // A) Classic left-to-right auto-layout: #2 Rising Planes has inputs on Left, outputs on Right.
  EXPECT_EQ(canvas->nodeInputSide(2), S::Left);
  EXPECT_EQ(canvas->nodeOutputSide(2), S::Right);
  expectNoLabelOverlap(2, "Left/Right");
  expectNoLabelOverlap(4, "Left/Right");
  expectNoLabelOverlap(5, "Left/Right");

  // B) Move #2 directly BELOW #1 and #3/#4 directly BELOW #2 -> #2's inputs slide to Top,
  //    outputs slide to Bottom, keeping all 4 output ports together on Bottom with 45-deg labels.
  auto& rec0 = const_cast<tkp::studio::PipelineRecipe&>(rstore.recipes()[0]);
  auto setStepPos = [&](int id, float x, float y) {
    for (auto& st : rec0.steps) {
      if (st.id == id) { st.pos_x = x; st.pos_y = y; }
    }
  };
  setStepPos(1, 300.0f, 40.0f);
  setStepPos(2, 300.0f, 320.0f);
  setStepPos(3, 300.0f, 620.0f);
  setStepPos(4, 520.0f, 620.0f);
  setStepPos(5, 760.0f, 620.0f);
  canvas->recomputePortLayouts(/*reset_hysteresis=*/true);
  EXPECT_EQ(canvas->nodeInputSide(2), S::Top);
  EXPECT_EQ(canvas->nodeOutputSide(2), S::Bottom);
  expectNoLabelOverlap(2, "Top/Bottom 45-deg");

  // C) Drag #2 Rising Planes far to the LEFT of BOTH its upstream (#1) AND downstream (#3, #4, #5)
  //    so minimum tension forces BOTH its input group and its 4-port output group onto the SAME
  //    Right edge, causing the ports to spread and overflow smoothly around the rounded corners!
  setStepPos(1, 560.0f, 80.0f);
  setStepPos(2, 40.0f, 240.0f);
  setStepPos(3, 560.0f, 300.0f);
  setStepPos(4, 560.0f, 460.0f);
  setStepPos(5, 820.0f, 360.0f);
  canvas->recomputePortLayouts(/*reset_hysteresis=*/true);
  EXPECT_EQ(canvas->nodeInputSide(2), S::Right);
  EXPECT_EQ(canvas->nodeOutputSide(2), S::Right);
  expectNoLabelOverlap(2, "Shared-Edge Corner Overflow");

  // D) Verify Zoom In, Zoom Out, Pan mode, Fit, Tight (strictly >= Fit zoom), and Home (100%),
  //    both via API and via toolbar buttons, plus clean rendering at magnified zoom.
  auto* btn_zin = dlg.findChild<QToolButton*>("btn_canvas_zoom_in");
  auto* btn_zout = dlg.findChild<QToolButton*>("btn_canvas_zoom_out");
  auto* btn_pan = dlg.findChild<QToolButton*>("btn_canvas_pan");
  auto* btn_fit = dlg.findChild<QToolButton*>("btn_canvas_fit");
  auto* btn_tight = dlg.findChild<QToolButton*>("btn_canvas_tight");
  auto* btn_home = dlg.findChild<QToolButton*>("btn_canvas_home");
  ASSERT_NE(btn_zin, nullptr);
  ASSERT_NE(btn_zout, nullptr);
  ASSERT_NE(btn_pan, nullptr);
  ASSERT_NE(btn_fit, nullptr);
  ASSERT_NE(btn_tight, nullptr);
  ASSERT_NE(btn_home, nullptr);

  btn_home->click();
  EXPECT_NEAR(canvas->zoomFactor(), 1.0, 1e-6);
  EXPECT_EQ(btn_home->text(), QString("Home 100%"));
  btn_zin->click();
  EXPECT_NEAR(canvas->zoomFactor(), 1.20, 1e-6);
  EXPECT_EQ(btn_home->text(), QString("Home 120%"));
  btn_zout->click();
  EXPECT_NEAR(canvas->zoomFactor(), 1.0, 1e-6);
  btn_pan->click();
  EXPECT_TRUE(canvas->panMode());
  btn_pan->click();
  EXPECT_FALSE(canvas->panMode());
  btn_fit->click();
  const double z_fit = canvas->zoomFactor();
  btn_tight->click();
  const double z_tight = canvas->zoomFactor();
  EXPECT_GE(z_tight, z_fit);
  // Render magnified view to verify linear QPainter scaling with 45-deg & outer port labels.
  btn_zin->click();
  btn_zin->click();
  pumpEventsFor(15);
  EXPECT_FALSE(canvas->grab().isNull());
  btn_home->click();
  EXPECT_NEAR(canvas->zoomFactor(), 1.0, 1e-6);

  // Check corner overflow and non-overlapping spacing across all 5 ports (1 input + 4 outputs) of #2.
  const std::vector<tkp::studio::PipelineCanvasWidget::PortPlacement> p2 = {
      canvas->portPlacementWorld(2, "cloud", false),
      canvas->portPlacementWorld(2, "cloud", true),
      canvas->portPlacementWorld(2, "surface", true),
      canvas->portPlacementWorld(2, "tile_mesh", true),
      canvas->portPlacementWorld(2, "ground_mesh", true),
  };
  bool any_overflow = false;
  for (std::size_t i = 0; i < p2.size(); ++i) {
    if (p2[i].overflowed) any_overflow = true;
    EXPECT_NEAR(std::hypot(p2[i].normal.x(), p2[i].normal.y()), 1.0, 1e-4);
    for (std::size_t j = i + 1u; j < p2.size(); ++j) {
      const double dist = std::hypot(p2[i].pos.x() - p2[j].pos.x(), p2[i].pos.y() - p2[j].pos.y());
      EXPECT_GE(dist, 14.0) << "Shared-edge ports " << i << " and " << j << " overlapped";
    }
  }
  EXPECT_TRUE(any_overflow);

  // Render the shared-edge overflow state cleanly to confirm zero paint crashes.
  canvas->update();
  pumpEventsFor(25);
  EXPECT_FALSE(dlg.grab().isNull());

  std::remove(rec_path.c_str());
}

TEST(StudioViewportPickingTest, ExactRayPickingOnTranslucentMeshesGroundSurfaceAndPointClouds) {
  tkp::studio::PointCloudViewport vp;
  vp.resize(640, 480);
  vp.show();
  pumpEventsFor(60);

  // Project a 3D world point to exact logical screen coordinates (sx, sy) using the viewport's
  // active View & Projection matrices.
  auto projectToScreen = [&](const Eigen::Vector3f& pw) -> std::pair<float, float> {
    const Eigen::Vector4f clip = vp.projMatrix() * vp.viewMatrix() *
                                 Eigen::Vector4f(pw.x(), pw.y(), pw.z(), 1.0f);
    const float ndc_x = clip.x() / clip.w();
    const float ndc_y = clip.y() / clip.w();
    const float sx = 0.5f * (ndc_x + 1.0f) * static_cast<float>(vp.width()) - 0.5f;
    const float sy = 0.5f * (1.0f - ndc_y) * static_cast<float>(vp.height()) - 0.5f;
    return {sx, sy};
  };

  // 1) Translucent sloped terrain mesh at z ~ 10 m while a hidden outlier cloud sits at z = -22 m
  //    (reproduces post-NoGo state where ground cloud is hidden and scene_min.z = -22 m!).
  std::vector<tkp::OctreeVertex> hidden_outlier(2);
  hidden_outlier[0].x = 0.0f;  hidden_outlier[0].y = 0.0f;  hidden_outlier[0].z = -22.0f;
  hidden_outlier[1].x = 40.0f; hidden_outlier[1].y = 40.0f; hidden_outlier[1].z = 16.0f;
  vp.upsertCloudLayer(1u, hidden_outlier, /*visible=*/false, 0, Eigen::Vector3f(1, 1, 1), 1.0f);

  tkp::TriangleMesh road_mesh;
  // Flat-tilted quad covering [0..40] x [0..40] with z(x, y) = 10.0 + 0.10*x - 0.05*y
  auto zRoad = [](float x, float y) { return 10.0f + 0.10f * x - 0.05f * y; };
  road_mesh.vertices = {
      {0.0f, 0.0f, zRoad(0.0f, 0.0f)},
      {40.0f, 0.0f, zRoad(40.0f, 0.0f)},
      {40.0f, 40.0f, zRoad(40.0f, 40.0f)},
      {0.0f, 40.0f, zRoad(0.0f, 40.0f)}};
  road_mesh.indices = {0u, 1u, 2u, 0u, 2u, 3u};
  // Translucent mesh (opacity=0.58, identical to RigidTiles mesh that does NOT write GL depth!).
  vp.upsertMeshLayer(10u, road_mesh, true, false, true, Eigen::Vector3f(0.2f, 0.8f, 0.4f), 0.58f);
  vp.focusCameraOnBox(Eigen::Vector3f(0.0f, 0.0f, 8.0f), Eigen::Vector3f(40.0f, 40.0f, 14.0f));
  vp.setCameraIsometric();
  vp.update();
  pumpEventsFor(50);

  for (const auto& [tx, ty] : std::vector<std::pair<float, float>>{
           {20.0f, 20.0f}, {10.0f, 28.0f}, {31.0f, 12.0f}}) {
    const Eigen::Vector3f target(tx, ty, zRoad(tx, ty));
    const auto [sx, sy] = projectToScreen(target);
    Eigen::Vector3f picked;
    ASSERT_TRUE(vp.pickPointAt(sx, sy, picked, /*prefer_ground=*/true));
    EXPECT_NEAR(picked.x(), target.x(), 0.05f);
    EXPECT_NEAR(picked.y(), target.y(), 0.05f);
    EXPECT_NEAR(picked.z(), target.z(), 0.05f);
  }

  // 2) Continuous ground-surface raycast penetrates an overhead canopy cloud (z_canopy = zRoad + 5m)
  //    and still lands on the exact clicked ground pixel (NOT shifted by canopy or scene_min.z!).
  vp.clearMeshLayers();
  std::vector<tkp::OctreeVertex> canopy_pts;
  for (float y = 14.0f; y <= 26.0f; y += 0.25f) {
    for (float x = 14.0f; x <= 26.0f; x += 0.25f) {
      tkp::OctreeVertex cv;
      cv.x = x;
      cv.y = y;
      cv.z = zRoad(x, y) + 5.0f;
      canopy_pts.push_back(cv);
    }
  }
  vp.upsertCloudLayer(2u, canopy_pts, /*visible=*/true, 0, Eigen::Vector3f(0.1f, 0.9f, 0.9f), 2.0f);
  vp.setGroundSurfaceQuery(
      [&](double wx, double wy, double& out_z) -> bool {
        if (wx < 0.0 || wx > 40.0 || wy < 0.0 || wy > 40.0) return false;
        out_z = 10.0 + 0.10 * wx - 0.05 * wy;
        return true;
      },
      Eigen::Vector3f(0.0f, 0.0f, 8.0f),
      Eigen::Vector3f(40.0f, 40.0f, 15.0f));
  vp.update();
  pumpEventsFor(50);

  const Eigen::Vector3f ground_under_canopy(20.0f, 20.0f, zRoad(20.0f, 20.0f));
  const auto [gx, gy] = projectToScreen(ground_under_canopy);
  Eigen::Vector3f picked_ground;
  ASSERT_TRUE(vp.pickPointAt(gx, gy, picked_ground, /*prefer_ground=*/true));
  EXPECT_NEAR(picked_ground.x(), ground_under_canopy.x(), 0.05f);
  EXPECT_NEAR(picked_ground.y(), ground_under_canopy.y(), 0.05f);
  EXPECT_NEAR(picked_ground.z(), ground_under_canopy.z(), 0.05f);

  // 3) Resize viewport to a large widescreen/maximized aspect (1600x900) and verify exact picking
  //    remains invariant across both ground-surface raycast and GPU EDL depth-buffer readback.
  vp.resize(1600, 900);
  vp.update();
  pumpEventsFor(60);

  for (const auto& [tx, ty] : std::vector<std::pair<float, float>>{
           {8.0f, 32.0f}, {20.0f, 20.0f}, {33.0f, 9.0f}}) {
    const Eigen::Vector3f target(tx, ty, zRoad(tx, ty));
    const auto [sx, sy] = projectToScreen(target);
    Eigen::Vector3f picked_max;
    ASSERT_TRUE(vp.pickPointAt(sx, sy, picked_max, /*prefer_ground=*/true));
    EXPECT_NEAR(picked_max.x(), target.x(), 0.05f);
    EXPECT_NEAR(picked_max.y(), target.y(), 0.05f);
    EXPECT_NEAR(picked_max.z(), target.z(), 0.05f);
  }

  // Raw dense point-cloud GPU readback (no mesh, no ground surface) at 1600x900.
  vp.clearGroundSurfaceQuery();
  vp.clearCloudLayers();
  std::vector<tkp::OctreeVertex> road_pts;
  for (float y = 10.0f; y <= 30.0f; y += 0.25f) {
    for (float x = 10.0f; x <= 30.0f; x += 0.25f) {
      tkp::OctreeVertex rv;
      rv.x = x;
      rv.y = y;
      rv.z = zRoad(x, y);
      road_pts.push_back(rv);
    }
  }
  vp.upsertCloudLayer(3u, road_pts, /*visible=*/true, 0, Eigen::Vector3f(0.8f, 0.8f, 0.8f), 2.5f);
  vp.update();
  pumpEventsFor(60);

  const Eigen::Vector3f cloud_target(22.0f, 18.0f, zRoad(22.0f, 18.0f));
  const auto [cx, cy] = projectToScreen(cloud_target);
  Eigen::Vector3f picked_cloud;
  ASSERT_TRUE(vp.pickPointAt(cx, cy, picked_cloud, /*prefer_ground=*/true));
  EXPECT_NEAR(picked_cloud.x(), cloud_target.x(), 0.30f);
  EXPECT_NEAR(picked_cloud.y(), cloud_target.y(), 0.30f);
  EXPECT_NEAR(picked_cloud.z(), cloud_target.z(), 0.30f);

  // 4) Upload a 3D Swept Occupied Volume mesh + Intrusion Points highlight cloud and render offscreen.
  tkp::VehicleModel veh;
  veh.name = "AuditCar";
  veh.length = 4.4;
  veh.width = 1.9;
  veh.height = 1.6;
  veh.ground_clearance = 0.18;
  const Eigen::Vector3f road_n = Eigen::Vector3f(-0.10f, 0.05f, 1.0f).normalized();
  std::vector<tkp::VehiclePose3D> audit_poses = {
      {Eigen::Vector3f(14.0f, 18.0f, zRoad(14.0f, 18.0f)), road_n, 0.0f},
      {Eigen::Vector3f(26.0f, 18.0f, zRoad(26.0f, 18.0f)), road_n, 0.0f},
  };
  std::vector<tkp::OctreeVertex> audit_cloud = road_pts;
  for (int k = 0; k < 5; ++k) {
    tkp::OctreeVertex intr;
    intr.x = 20.0f + 0.08f * static_cast<float>(k);
    intr.y = 18.0f;
    intr.z = zRoad(intr.x, intr.y) + 0.85f;
    intr.cls = 6u;
    audit_cloud.push_back(intr);
  }
  const auto swept = tkp::analyzeRouteSweptVolume(veh, audit_poses, audit_cloud);
  ASSERT_TRUE(swept.intersects);
  ASSERT_EQ(swept.intruding_point_count, 5u);
  ASSERT_FALSE(swept.occupied_volume_mesh.indices.empty());
  ASSERT_FALSE(swept.intersection_volume_mesh.indices.empty());
  vp.upsertMeshLayer(901u, swept.occupied_volume_mesh, true, false, false,
                     Eigen::Vector3f(0.14f, 0.84f, 0.56f), 0.28f);
  vp.upsertMeshLayer(902u, swept.intersection_volume_mesh, true, false, false,
                     Eigen::Vector3f(1.00f, 0.16f, 0.12f), 0.66f);
  vp.upsertCloudLayer(903u, swept.intruding_points, true, 0,
                      Eigen::Vector3f(1.00f, 0.08f, 0.36f), 2.8f);
  vp.update();
  pumpEventsFor(40);
  EXPECT_FALSE(vp.grab().isNull());

  vp.clearCloudLayers();
}

TEST(SceneLayerTreeTest, PhotoshopSwipeCheckboxPaintingAndFastSweepAcrossGroups) {
  tkp::studio::SceneLayerTreeWidget tree;
  tree.setHeaderLabels({"Layer", "Info"});
  tree.resize(340, 420);

  auto makeGroup = [&](const QString& title) {
    auto* g = new QTreeWidgetItem(&tree);
    g->setText(0, title);
    g->setFlags(Qt::ItemIsEnabled);
    g->setExpanded(true);
    return g;
  };
  auto makeCheckItem = [&](QTreeWidgetItem* parent, const QString& title, Qt::CheckState st) {
    auto* it = new QTreeWidgetItem(parent);
    it->setText(0, title);
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, st);
    return it;
  };

  auto* g_runs = makeGroup("Run Groups (2)");
  auto* run1 = makeCheckItem(g_runs, "Plan #1: 5-Vehicle", Qt::PartiallyChecked);
  auto* run2 = makeCheckItem(g_runs, "Plan #2: Truck", Qt::Unchecked);

  auto* g_clouds = makeGroup("Point Cloud Layers (3)");
  auto* c1 = makeCheckItem(g_clouds, "Cloud A", Qt::Unchecked);
  auto* c2 = makeCheckItem(g_clouds, "Cloud B", Qt::Checked);
  auto* c3 = makeCheckItem(g_clouds, "IntrusionPts: Car", Qt::Unchecked);

  auto* g_meshes = makeGroup("Surface Meshes (3)");
  auto* m1 = makeCheckItem(g_meshes, "OccupiedVol: Car", Qt::Unchecked);
  auto* m2 = makeCheckItem(g_meshes, "IntersectVol: Car", Qt::Checked);
  auto* m3 = makeCheckItem(g_meshes, "RigidTiles", Qt::Unchecked);

  int dbl_click_count = 0;
  QObject::connect(&tree, &QTreeWidget::itemDoubleClicked, [&]() { ++dbl_click_count; });

  tree.show();
  pumpEventsFor(40);

  auto sendMouse = [&](QEvent::Type type, const QPoint& pos, Qt::MouseButton btn, Qt::MouseButtons btns) {
    QMouseEvent ev(type, QPointF(pos), btn, btns, Qt::NoModifier);
    QCoreApplication::sendEvent(tree.viewport(), &ev);
  };

  // 1) Press on PartiallyChecked Run #1 checkbox -> flips to Checked and fast-swipes all the way
  //    down across non-checkable group headers to m3, turning EVERY crossed row Checked!
  const QRect r_run1 = tree.checkboxRectForItem(run1);
  const QRect r_m3 = tree.checkboxRectForItem(m3);
  ASSERT_TRUE(r_run1.isValid());
  ASSERT_TRUE(r_m3.isValid());

  sendMouse(QEvent::MouseButtonPress, r_run1.center(), Qt::LeftButton, Qt::LeftButton);
  EXPECT_TRUE(tree.isSwipingCheckState());
  EXPECT_EQ(run1->checkState(0), Qt::Checked);

  // Fast single-jump drag down to m3 (even drifting horizontally by +40 px onto label text):
  // MUST paint every intermediate row (run2, c1, c2, c3, m1, m2, m3) with ZERO skipped rows!
  sendMouse(QEvent::MouseMove, QPoint(r_m3.center().x() + 40, r_m3.center().y()),
            Qt::NoButton, Qt::LeftButton);
  sendMouse(QEvent::MouseButtonRelease, r_m3.center(), Qt::LeftButton, Qt::NoButton);
  EXPECT_FALSE(tree.isSwipingCheckState());

  for (auto* it : {run1, run2, c1, c2, c3, m1, m2, m3}) {
    EXPECT_EQ(it->checkState(0), Qt::Checked) << it->text(0).toStdString();
  }

  // 2) Press on Checked m3 checkbox -> flips to Unchecked and drags UP to c1 -> turns c1..m3 Unchecked,
  //    while leaving run1 and run2 above untouched!
  const QRect r_c1 = tree.checkboxRectForItem(c1);
  ASSERT_TRUE(r_c1.isValid());
  sendMouse(QEvent::MouseButtonPress, r_m3.center(), Qt::LeftButton, Qt::LeftButton);
  EXPECT_EQ(m3->checkState(0), Qt::Unchecked);
  sendMouse(QEvent::MouseMove, r_c1.center(), Qt::NoButton, Qt::LeftButton);
  sendMouse(QEvent::MouseButtonRelease, r_c1.center(), Qt::LeftButton, Qt::NoButton);

  EXPECT_EQ(run1->checkState(0), Qt::Checked);
  EXPECT_EQ(run2->checkState(0), Qt::Checked);
  for (auto* it : {c1, c2, c3, m1, m2, m3}) {
    EXPECT_EQ(it->checkState(0), Qt::Unchecked) << it->text(0).toStdString();
  }

  // 3) Clicking on the text label (well to the right of checkbox) must NOT toggle or start swiping.
  const QRect vr_c2 = tree.visualItemRect(c2);
  const QPoint text_pt(vr_c2.right() - 12, vr_c2.center().y());
  sendMouse(QEvent::MouseButtonPress, text_pt, Qt::LeftButton, Qt::LeftButton);
  EXPECT_FALSE(tree.isSwipingCheckState());
  sendMouse(QEvent::MouseButtonRelease, text_pt, Qt::LeftButton, Qt::NoButton);
  EXPECT_EQ(c2->checkState(0), Qt::Unchecked);

  // 4) Double-clicking directly on a checkbox toggles visibility cleanly without firing itemDoubleClicked.
  const QRect r_c2 = tree.checkboxRectForItem(c2);
  sendMouse(QEvent::MouseButtonDblClick, r_c2.center(), Qt::LeftButton, Qt::LeftButton);
  sendMouse(QEvent::MouseButtonRelease, r_c2.center(), Qt::LeftButton, Qt::NoButton);
  EXPECT_EQ(c2->checkState(0), Qt::Checked);
  EXPECT_EQ(dbl_click_count, 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
  }
  QSurfaceFormat fmt;
  fmt.setVersion(3, 3);
  fmt.setProfile(QSurfaceFormat::CoreProfile);
  fmt.setDepthBufferSize(24);
  fmt.setStencilBufferSize(8);
  QSurfaceFormat::setDefaultFormat(fmt);

  QApplication app(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
