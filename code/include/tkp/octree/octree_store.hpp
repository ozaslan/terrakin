#pragma once

#include "tkp/terrain/terrain_map.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tkp {

#pragma pack(push, 1)
// 24-byte GPU-aligned interleaved vertex stored in .tkoc octree files and uploaded directly to VBOs.
struct OctreeVertex {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  std::uint8_t r = 180;
  std::uint8_t g = 185;
  std::uint8_t b = 195;
  std::uint8_t cls = 0;       // SurfaceClass or segment/cluster ID
  std::int8_t nx = 0;         // snorm8 normal [-127, 127], (0,0,0) = uncomputed
  std::int8_t ny = 0;
  std::int8_t nz = 0;
  std::uint8_t intensity = 128;
  float scalar = 0.0f;        // Generic scalar channel (slope, roughness, trav cost, etc.)
};

struct OctreeHeader {
  char magic[4];              // "TKOC"
  std::uint32_t version;      // 1
  std::uint64_t total_points;
  std::uint32_t node_count;
  std::uint32_t max_depth;
  double origin_x;            // Global CRS origin (subtracted from vertices for float32 precision)
  double origin_y;
  double origin_z;
  float bbox_min[3];
  float bbox_max[3];
  float root_center[3];
  float root_half_size;
  float scalar_min;
  float scalar_max;
};

struct OctreeNodeMeta {
  std::uint32_t node_id = 0;
  std::int32_t parent_id = -1;
  std::int32_t children[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  std::uint32_t depth = 0;
  std::uint32_t point_count = 0;
  std::uint64_t data_offset = 0;  // Byte offset into .tkoc file
  float bbox_min[3] = {0.0f, 0.0f, 0.0f};
  float bbox_max[3] = {0.0f, 0.0f, 0.0f};
  float spacing = 1.0f;           // Approximate inter-point spacing at this LOD level (m)
};
#pragma pack(pop)

static_assert(sizeof(OctreeVertex) == 24, "OctreeVertex must be exactly 24 bytes.");
static_assert(sizeof(OctreeHeader) == 96, "OctreeHeader must be exactly 96 bytes.");
static_assert(sizeof(OctreeNodeMeta) == 84, "OctreeNodeMeta must be exactly 84 bytes.");

inline void packNormal(OctreeVertex& v, const Eigen::Vector3f& n) {
  const float len = n.norm();
  if (!n.allFinite() || !std::isfinite(len) || len < 1e-6f) {
    v.nx = v.ny = v.nz = 0;
    return;
  }
  const Eigen::Vector3f u = n / len;
  v.nx = static_cast<std::int8_t>(std::max(-127.0f, std::min(127.0f, std::round(u.x() * 127.0f))));
  v.ny = static_cast<std::int8_t>(std::max(-127.0f, std::min(127.0f, std::round(u.y() * 127.0f))));
  v.nz = static_cast<std::int8_t>(std::max(-127.0f, std::min(127.0f, std::round(u.z() * 127.0f))));
}

inline Eigen::Vector3f unpackNormal(const OctreeVertex& v) {
  return Eigen::Vector3f(
      static_cast<float>(v.nx) / 127.0f,
      static_cast<float>(v.ny) / 127.0f,
      static_cast<float>(v.nz) / 127.0f);
}

struct OctreeBuildConfig {
  std::uint32_t max_points_per_node = 40000;
  std::uint32_t max_depth = 7;
};

// Out-of-core hierarchical LOD Octree reader using thread-safe pread() on POSIX.
class OctreeStore {
 public:
  OctreeStore() = default;
  ~OctreeStore();

  OctreeStore(const OctreeStore&) = delete;
  OctreeStore& operator=(const OctreeStore&) = delete;
  OctreeStore(OctreeStore&& other) noexcept;
  OctreeStore& operator=(OctreeStore&& other) noexcept;

  bool open(const std::string& tkoc_path);
  void close();
  bool isOpen() const { return fd_ >= 0; }

  const std::string& path() const { return path_; }
  const OctreeHeader& header() const { return header_; }
  const std::vector<OctreeNodeMeta>& nodes() const { return nodes_; }

  // Thread-safe out-of-core read of one octree node's packed vertex payload via pread().
  bool readNodeVertices(std::uint32_t node_id, std::vector<OctreeVertex>& out) const;

  // Extracts all vertices within a 3D ROI bounding box (capped to max_points via deterministic stride).
  std::vector<OctreeVertex> extractRoiVertices(
      const Eigen::Vector3f& roi_min,
      const Eigen::Vector3f& roi_max,
      std::size_t max_points = 3000000) const;

  // Builds a hierarchical .tkoc LOD file directly from an in-memory vertex vector.
  static bool buildFromVertices(
      const std::vector<OctreeVertex>& vertices,
      const std::string& out_tkoc_path,
      double origin_x = 0.0,
      double origin_y = 0.0,
      double origin_z = 0.0,
      const OctreeBuildConfig& cfg = OctreeBuildConfig{},
      const std::function<void(float)>& progress_cb = nullptr);

  // Convenience builder from .tkpc point cloud file.
  static bool buildFromTkpc(
      const std::string& tkpc_path,
      const std::string& out_tkoc_path,
      const OctreeBuildConfig& cfg = OctreeBuildConfig{},
      const std::function<void(float)>& progress_cb = nullptr);

  // Native C++ builder from binary little-endian or ASCII .ply point cloud file.
  static bool buildFromPly(
      const std::string& ply_path,
      const std::string& out_tkoc_path,
      const OctreeBuildConfig& cfg = OctreeBuildConfig{},
      const std::function<void(float)>& progress_cb = nullptr);

 private:
  int fd_ = -1;
  std::string path_;
  OctreeHeader header_{};
  std::vector<OctreeNodeMeta> nodes_;
};

}  // namespace tkp

