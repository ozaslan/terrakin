#include "tkp/io/point_cloud_io.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace tkp {

namespace {

#pragma pack(push, 1)
struct TkpcHeader {
  char magic[4];
  std::uint32_t version;
  std::uint64_t num_points;
  double origin_x;
  double origin_y;
  double origin_z;
};

struct TkpcPointRecord {
  float x;
  float y;
  float z;
  std::uint8_t surface;
  std::uint8_t flags;
  std::uint16_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(TkpcHeader) == 40, "Unexpected TkpcHeader size.");
static_assert(sizeof(TkpcPointRecord) == 16, "Unexpected TkpcPointRecord size.");

}  // namespace

std::vector<TerrainPoint> loadPointCloudTkpc(
    const std::string& path,
    PointCloudMetadata* metadata) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open .tkpc file: " + path);
  }

  TkpcHeader header{};
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  if (!in || std::memcmp(header.magic, "TKPC", 4) != 0) {
    throw std::runtime_error("Invalid TKPC magic header in file: " + path);
  }
  if (header.version != 1u) {
    throw std::runtime_error("Unsupported TKPC version in file: " + path);
  }

  in.seekg(0, std::ios::end);
  const std::streampos file_end = in.tellg();
  in.seekg(static_cast<std::streamoff>(sizeof(header)), std::ios::beg);
  const std::uint64_t payload_bytes =
      (file_end > static_cast<std::streampos>(sizeof(header)))
          ? static_cast<std::uint64_t>(file_end - static_cast<std::streampos>(sizeof(header)))
          : 0u;
  if (header.num_points > payload_bytes / sizeof(TkpcPointRecord)) {
    throw std::runtime_error("Truncated or corrupt TKPC point count in file: " + path);
  }

  if (metadata != nullptr) {
    metadata->point_count = header.num_points;
    metadata->origin_x = header.origin_x;
    metadata->origin_y = header.origin_y;
    metadata->origin_z = header.origin_z;
  }

  std::vector<TkpcPointRecord> raw(static_cast<std::size_t>(header.num_points));
  if (!raw.empty()) {
    in.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(raw.size() * sizeof(TkpcPointRecord)));
    if (!in) {
      throw std::runtime_error("Truncated TKPC point payload in file: " + path);
    }
  }

  std::vector<TerrainPoint> points;
  points.reserve(raw.size());
  for (const auto& r : raw) {
    TerrainPoint p;
    p.x = static_cast<double>(r.x);
    p.y = static_cast<double>(r.y);
    p.z = static_cast<double>(r.z);
    p.surface = (r.surface <= static_cast<std::uint8_t>(SurfaceClass::Obstacle))
                    ? static_cast<SurfaceClass>(r.surface)
                    : SurfaceClass::Unknown;
    p.is_last_return = (r.flags & 0x01u) != 0u;
    points.push_back(p);
  }
  return points;
}

void saveTerrainMapCsv(const TerrainMap& terrain, const std::string& csv_path) {
  std::ofstream out(csv_path);
  if (!out) {
    throw std::runtime_error("Failed to open terrain CSV for writing: " + csv_path);
  }
  out << "ix,iy,x,y,valid,elevation,nx,ny,nz,slope_deg,roughness,step_height,"
         "uncertainty,obstacle_height,overhead_clearance,has_vertical_obstacle,surface\n";
  out << std::fixed << std::setprecision(4);
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
  for (int iy = 0; iy < terrain.height(); ++iy) {
    for (int ix = 0; ix < terrain.width(); ++ix) {
      const auto& c = terrain.at(ix, iy);
      const auto xy = terrain.gridToWorld(ix, iy);
      const double ov = std::isfinite(c.overhead_clearance) ? c.overhead_clearance : 99.0;
      out << ix << ',' << iy << ',' << xy.x() << ',' << xy.y() << ','
          << (c.valid ? 1 : 0) << ',' << c.elevation << ','
          << c.normal.x() << ',' << c.normal.y() << ',' << c.normal.z() << ','
          << (c.slope_rad * kRadToDeg) << ',' << c.roughness << ','
          << c.step_height << ',' << c.uncertainty << ','
          << c.obstacle_height << ',' << ov << ','
          << (c.has_vertical_obstacle ? 1 : 0) << ','
          << static_cast<int>(c.surface) << '\n';
    }
  }
}

void saveTraversabilityMapCsv(const TraversabilityMap& trav, const std::string& csv_path) {
  std::ofstream out(csv_path);
  if (!out) {
    throw std::runtime_error("Failed to open traversability CSV for writing: " + csv_path);
  }
  out << "ix,iy,feasible,cost,limiting_factor\n";
  out << std::fixed << std::setprecision(4);
  for (int iy = 0; iy < trav.height(); ++iy) {
    for (int ix = 0; ix < trav.width(); ++ix) {
      const auto& c = trav.at(ix, iy);
      out << ix << ',' << iy << ',' << (c.feasible ? 1 : 0) << ','
          << (std::isfinite(c.cost) ? c.cost : -1.0) << ','
          << static_cast<int>(c.limiting_factor) << '\n';
    }
  }
}

void saveTrajectoryCsv(const std::vector<StateSE2>& trajectory, const std::string& csv_path) {
  std::ofstream out(csv_path);
  if (!out) {
    throw std::runtime_error("Failed to open trajectory CSV for writing: " + csv_path);
  }
  out << "idx,x,y,yaw,speed\n";
  out << std::fixed << std::setprecision(5);
  for (std::size_t i = 0; i < trajectory.size(); ++i) {
    const auto& s = trajectory[i];
    out << i << ',' << s.x << ',' << s.y << ',' << s.yaw << ',' << s.speed << '\n';
  }
}

}  // namespace tkp

