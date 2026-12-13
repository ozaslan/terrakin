#include "tkp/octree/octree_store.hpp"

#include "tkp/io/point_cloud_io.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace tkp {

namespace {

bool readExactPread(int fd, void* dst, std::size_t nbytes, std::uint64_t offset) {
  auto* ptr = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  while (done < nbytes) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - done) {
      return false;
    }
    const ssize_t r = ::pread(
        fd, ptr + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (r == 0) {
      return false;
    }
    done += static_cast<std::size_t>(r);
  }
  return true;
}

bool aabbIntersects(
    const float a_min[3], const float a_max[3],
    const Eigen::Vector3f& b_min, const Eigen::Vector3f& b_max) {
  return a_min[0] <= b_max.x() && a_max[0] >= b_min.x() &&
         a_min[1] <= b_max.y() && a_max[1] >= b_min.y() &&
         a_min[2] <= b_max.z() && a_max[2] >= b_min.z();
}

struct BuildNode {
  OctreeNodeMeta meta;
  Eigen::Vector3f center = Eigen::Vector3f::Zero();
  float half_size = 1.0f;
  std::vector<std::uint32_t> local_indices;
  std::vector<std::uint32_t> child_indices;
};

}  // namespace

OctreeStore::~OctreeStore() {
  close();
}

OctreeStore::OctreeStore(OctreeStore&& other) noexcept
    : fd_(other.fd_),
      path_(std::move(other.path_)),
      header_(other.header_),
      nodes_(std::move(other.nodes_)) {
  other.fd_ = -1;
}

OctreeStore& OctreeStore::operator=(OctreeStore&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = other.fd_;
    path_ = std::move(other.path_);
    header_ = other.header_;
    nodes_ = std::move(other.nodes_);
    other.fd_ = -1;
  }
  return *this;
}

bool OctreeStore::open(const std::string& tkoc_path) {
  close();
  fd_ = ::open(tkoc_path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    return false;
  }

  struct stat st{};
  if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(OctreeHeader))) {
    close();
    return false;
  }
  const std::uint64_t file_size = static_cast<std::uint64_t>(st.st_size);

  OctreeHeader hdr{};
  if (!readExactPread(fd_, &hdr, sizeof(hdr), 0) ||
      std::memcmp(hdr.magic, "TKOC", 4) != 0 ||
      hdr.version != 1u ||
      hdr.node_count == 0u) {
    close();
    return false;
  }

  const std::uint64_t max_possible_nodes =
      (file_size - sizeof(OctreeHeader)) / sizeof(OctreeNodeMeta);
  if (static_cast<std::uint64_t>(hdr.node_count) > max_possible_nodes) {
    close();
    return false;
  }

  std::vector<OctreeNodeMeta> metas(hdr.node_count);
  if (!readExactPread(
          fd_, metas.data(), metas.size() * sizeof(OctreeNodeMeta), sizeof(OctreeHeader))) {
    close();
    return false;
  }

  // Validate per-node data bounds, child indices, and total point count against file size.
  std::uint64_t sum_points = 0;
  for (std::size_t i = 0; i < metas.size(); ++i) {
    const auto& m = metas[i];
    const std::uint64_t byte_len = static_cast<std::uint64_t>(m.point_count) * sizeof(OctreeVertex);
    if (m.data_offset > file_size || byte_len > file_size - m.data_offset) {
      close();
      return false;
    }
    if (sum_points > std::numeric_limits<std::uint64_t>::max() - m.point_count) {
      close();
      return false;
    }
    sum_points += m.point_count;
    for (int c = 0; c < 8; ++c) {
      const std::int32_t cid = m.children[c];
      if (cid >= 0 && static_cast<std::size_t>(cid) >= metas.size()) {
        close();
        return false;
      }
    }
  }
  if (hdr.total_points != sum_points) {
    close();
    return false;
  }

  path_ = tkoc_path;
  header_ = hdr;
  nodes_ = std::move(metas);
  return true;
}

void OctreeStore::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  path_.clear();
  nodes_.clear();
}

bool OctreeStore::readNodeVertices(
    std::uint32_t node_id, std::vector<OctreeVertex>& out) const {
  if (fd_ < 0 || node_id >= nodes_.size()) {
    out.clear();
    return false;
  }
  const auto& meta = nodes_[node_id];
  out.resize(meta.point_count);
  if (meta.point_count == 0u) {
    return true;
  }
  if (!readExactPread(
          fd_,
          out.data(),
          static_cast<std::size_t>(meta.point_count) * sizeof(OctreeVertex),
          meta.data_offset)) {
    out.clear();
    return false;
  }
  return true;
}

std::vector<OctreeVertex> OctreeStore::extractRoiVertices(
    const Eigen::Vector3f& roi_min,
    const Eigen::Vector3f& roi_max,
    std::size_t max_points) const {
  std::vector<OctreeVertex> result;
  if (fd_ < 0 || nodes_.empty()) {
    return result;
  }

  // BFS traversal collects intersecting nodes in coarse-to-fine LOD order so even if
  // capped at max_points, spatial coverage across the entire ROI remains uniform.
  std::queue<std::uint32_t> q;
  std::vector<std::uint8_t> visited(nodes_.size(), 0u);
  if (aabbIntersects(nodes_[0].bbox_min, nodes_[0].bbox_max, roi_min, roi_max)) {
    visited[0] = 1u;
    q.push(0);
  }

  std::vector<OctreeVertex> buf;
  while (!q.empty() && result.size() < max_points) {
    const std::uint32_t nid = q.front();
    q.pop();
    const auto& meta = nodes_[nid];

    if (readNodeVertices(nid, buf)) {
      for (const auto& v : buf) {
        if (v.x >= roi_min.x() && v.x <= roi_max.x() &&
            v.y >= roi_min.y() && v.y <= roi_max.y() &&
            v.z >= roi_min.z() && v.z <= roi_max.z()) {
          result.push_back(v);
          if (result.size() >= max_points) {
            break;
          }
        }
      }
    }

    for (int c = 0; c < 8; ++c) {
      const int cid = meta.children[c];
      if (cid >= 0 &&
          static_cast<std::size_t>(cid) < nodes_.size() &&
          !visited[static_cast<std::size_t>(cid)] &&
          aabbIntersects(
              nodes_[static_cast<std::size_t>(cid)].bbox_min,
              nodes_[static_cast<std::size_t>(cid)].bbox_max,
              roi_min, roi_max)) {
        visited[static_cast<std::size_t>(cid)] = 1u;
        q.push(static_cast<std::uint32_t>(cid));
      }
    }
  }
  return result;
}

bool OctreeStore::buildFromVertices(
    const std::vector<OctreeVertex>& vertices,
    const std::string& out_tkoc_path,
    double origin_x,
    double origin_y,
    double origin_z,
    const OctreeBuildConfig& cfg,
    const std::function<void(float)>& progress_cb) {
  if (vertices.empty()) {
    return false;
  }

  const std::size_t max_pts_per_node = std::max<std::size_t>(1u, cfg.max_points_per_node);

  Eigen::Vector3f bmin(
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity());
  Eigen::Vector3f bmax(
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity());
  float smin = std::numeric_limits<float>::infinity();
  float smax = -std::numeric_limits<float>::infinity();

  std::vector<std::uint32_t> valid_indices;
  valid_indices.reserve(vertices.size());
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const auto& v = vertices[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
      continue;
    }
    valid_indices.push_back(static_cast<std::uint32_t>(i));
    bmin.x() = std::min(bmin.x(), v.x);
    bmin.y() = std::min(bmin.y(), v.y);
    bmin.z() = std::min(bmin.z(), v.z);
    bmax.x() = std::max(bmax.x(), v.x);
    bmax.y() = std::max(bmax.y(), v.y);
    bmax.z() = std::max(bmax.z(), v.z);
    if (std::isfinite(v.scalar)) {
      smin = std::min(smin, v.scalar);
      smax = std::max(smax, v.scalar);
    }
  }
  if (valid_indices.empty()) {
    return false;
  }
  if (!std::isfinite(smin) || !std::isfinite(smax)) {
    smin = 0.0f;
    smax = 1.0f;
  } else if (!(smax > smin)) {
    smax = smin + 1.0f;
  }

  const Eigen::Vector3f root_center = 0.5f * (bmin + bmax);
  const Eigen::Vector3f span = bmax - bmin;
  const float root_half = 0.5f * std::max({span.x(), span.y(), span.z(), 1.0f}) * 1.001f;

  // Hierarchical additive octree: each interior node keeps up to max_pts_per_node
  // spatially stratified samples, and pushes remaining points into its 8 child octants.
  std::vector<BuildNode> bnodes;
  bnodes.reserve(1024);

  const std::size_t total_valid_points = valid_indices.size();
  BuildNode root;
  root.meta.node_id = 0;
  root.meta.parent_id = -1;
  root.meta.depth = 0;
  root.center = root_center;
  root.half_size = root_half;
  root.child_indices = std::move(valid_indices);
  bnodes.push_back(std::move(root));

  std::uint32_t max_depth_seen = 0;
  std::size_t processed_points = 0;

  for (std::size_t ni = 0; ni < bnodes.size(); ++ni) {
    const std::uint32_t depth = bnodes[ni].meta.depth;
    max_depth_seen = std::max(max_depth_seen, depth);
    const float half = bnodes[ni].half_size;
    const Eigen::Vector3f center = bnodes[ni].center;

    std::vector<std::uint32_t> pts = std::move(bnodes[ni].child_indices);

    // Compute tight AABB of all points in this subtree for exact frustum culling.
    Eigen::Vector3f nmin(
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity());
    Eigen::Vector3f nmax(
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity());
    for (const std::uint32_t idx : pts) {
      const auto& v = vertices[idx];
      nmin.x() = std::min(nmin.x(), v.x);
      nmin.y() = std::min(nmin.y(), v.y);
      nmin.z() = std::min(nmin.z(), v.z);
      nmax.x() = std::max(nmax.x(), v.x);
      nmax.y() = std::max(nmax.y(), v.y);
      nmax.z() = std::max(nmax.z(), v.z);
    }
    bnodes[ni].meta.bbox_min[0] = nmin.x();
    bnodes[ni].meta.bbox_min[1] = nmin.y();
    bnodes[ni].meta.bbox_min[2] = nmin.z();
    bnodes[ni].meta.bbox_max[0] = nmax.x();
    bnodes[ni].meta.bbox_max[1] = nmax.y();
    bnodes[ni].meta.bbox_max[2] = nmax.z();
    bnodes[ni].meta.spacing = (2.0f * half) / 64.0f;

    if (pts.size() <= max_pts_per_node || depth >= cfg.max_depth || half <= 1e-6f) {
      bnodes[ni].local_indices = std::move(pts);
      processed_points += bnodes[ni].local_indices.size();
    } else {
      // Deterministic stratified subsample into this node; remainder descends to 8 octants.
      const std::size_t n_pts = pts.size();
      const std::size_t keep_target = max_pts_per_node;
      std::vector<std::uint32_t> local_keep;
      local_keep.reserve(keep_target);
      std::array<std::vector<std::uint32_t>, 8> octant_pts;

      // Golden-ratio stride spreads selected points evenly across original scan order.
      std::vector<std::uint8_t> kept_flag(n_pts, 0u);
      const double step = static_cast<double>(n_pts) / static_cast<double>(keep_target);
      for (std::size_t k = 0; k < keep_target; ++k) {
        const std::size_t pos =
            std::min(n_pts - 1, static_cast<std::size_t>(static_cast<double>(k) * step));
        if (!kept_flag[pos]) {
          kept_flag[pos] = 1u;
          local_keep.push_back(pts[pos]);
        }
      }

      for (std::size_t i = 0; i < n_pts; ++i) {
        if (kept_flag[i]) {
          continue;
        }
        const std::uint32_t idx = pts[i];
        const auto& v = vertices[idx];
        const int oct =
            ((v.x >= center.x()) ? 1 : 0) |
            ((v.y >= center.y()) ? 2 : 0) |
            ((v.z >= center.z()) ? 4 : 0);
        octant_pts[static_cast<std::size_t>(oct)].push_back(idx);
      }

      processed_points += local_keep.size();
      bnodes[ni].local_indices = std::move(local_keep);

      const float child_half = 0.5f * half;
      for (int oct = 0; oct < 8; ++oct) {
        auto& bucket = octant_pts[static_cast<std::size_t>(oct)];
        if (bucket.empty()) {
          continue;
        }
        const std::uint32_t cid = static_cast<std::uint32_t>(bnodes.size());
        bnodes[ni].meta.children[oct] = static_cast<std::int32_t>(cid);

        BuildNode child;
        child.meta.node_id = cid;
        child.meta.parent_id = static_cast<std::int32_t>(ni);
        child.meta.depth = depth + 1;
        child.half_size = child_half;
        child.center = Eigen::Vector3f(
            center.x() + ((oct & 1) ? child_half : -child_half),
            center.y() + ((oct & 2) ? child_half : -child_half),
            center.z() + ((oct & 4) ? child_half : -child_half));
        child.child_indices = std::move(bucket);
        bnodes.push_back(std::move(child));
      }
    }

    if (progress_cb && (ni & 15u) == 0u) {
      progress_cb(0.8f * static_cast<float>(processed_points) /
                  static_cast<float>(std::max<std::size_t>(1, vertices.size())));
    }
  }

  // Assign file offsets and serialize header + node metadata table + contiguous vertex blobs.
  std::uint64_t cur_offset =
      sizeof(OctreeHeader) + bnodes.size() * sizeof(OctreeNodeMeta);
  for (auto& bn : bnodes) {
    bn.meta.point_count = static_cast<std::uint32_t>(bn.local_indices.size());
    bn.meta.data_offset = cur_offset;
    cur_offset += static_cast<std::uint64_t>(bn.meta.point_count) * sizeof(OctreeVertex);
  }

  OctreeHeader hdr{};
  std::memcpy(hdr.magic, "TKOC", 4);
  hdr.version = 1u;
  hdr.total_points = total_valid_points;
  hdr.node_count = static_cast<std::uint32_t>(bnodes.size());
  hdr.max_depth = max_depth_seen;
  hdr.origin_x = origin_x;
  hdr.origin_y = origin_y;
  hdr.origin_z = origin_z;
  hdr.bbox_min[0] = bmin.x();
  hdr.bbox_min[1] = bmin.y();
  hdr.bbox_min[2] = bmin.z();
  hdr.bbox_max[0] = bmax.x();
  hdr.bbox_max[1] = bmax.y();
  hdr.bbox_max[2] = bmax.z();
  hdr.root_center[0] = root_center.x();
  hdr.root_center[1] = root_center.y();
  hdr.root_center[2] = root_center.z();
  hdr.root_half_size = root_half;
  hdr.scalar_min = smin;
  hdr.scalar_max = smax;

  std::ofstream out(out_tkoc_path, std::ios::binary);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (const auto& bn : bnodes) {
    out.write(reinterpret_cast<const char*>(&bn.meta), sizeof(OctreeNodeMeta));
  }

  std::vector<OctreeVertex> chunk;
  for (std::size_t ni = 0; ni < bnodes.size(); ++ni) {
    const auto& indices = bnodes[ni].local_indices;
    chunk.resize(indices.size());
    for (std::size_t k = 0; k < indices.size(); ++k) {
      chunk[k] = vertices[indices[k]];
    }
    if (!chunk.empty()) {
      out.write(
          reinterpret_cast<const char*>(chunk.data()),
          static_cast<std::streamsize>(chunk.size() * sizeof(OctreeVertex)));
    }
    if (progress_cb && (ni & 31u) == 0u) {
      progress_cb(0.8f + 0.2f * static_cast<float>(ni + 1) /
                             static_cast<float>(bnodes.size()));
    }
  }

  if (progress_cb) {
    progress_cb(1.0f);
  }
  return static_cast<bool>(out);
}

bool OctreeStore::buildFromTkpc(
    const std::string& tkpc_path,
    const std::string& out_tkoc_path,
    const OctreeBuildConfig& cfg,
    const std::function<void(float)>& progress_cb) {
  PointCloudMetadata meta{};
  const auto pts = loadPointCloudTkpc(tkpc_path, &meta);
  if (pts.empty()) {
    return false;
  }
  std::vector<OctreeVertex> verts;
  verts.reserve(pts.size());
  for (const auto& p : pts) {
    OctreeVertex v;
    v.x = static_cast<float>(p.x);
    v.y = static_cast<float>(p.y);
    v.z = static_cast<float>(p.z);
    v.cls = static_cast<std::uint8_t>(p.surface);
    v.intensity = p.is_last_return ? 220 : 120;
    v.scalar = v.z;
    verts.push_back(v);
  }
  return buildFromVertices(
      verts, out_tkoc_path, meta.origin_x, meta.origin_y, meta.origin_z, cfg, progress_cb);
}

namespace {

enum class PlyScalarType {
  Unknown = 0,
  Int8,
  Uint8,
  Int16,
  Uint16,
  Int32,
  Uint32,
  Float32,
  Float64
};

struct PlyProp {
  std::string name;
  PlyScalarType type = PlyScalarType::Unknown;
  std::size_t size = 0;
  std::size_t offset = 0;
};

PlyScalarType parsePlyType(const std::string& tok, std::size_t& out_sz) {
  if (tok == "char" || tok == "int8") { out_sz = 1; return PlyScalarType::Int8; }
  if (tok == "uchar" || tok == "uint8") { out_sz = 1; return PlyScalarType::Uint8; }
  if (tok == "short" || tok == "int16") { out_sz = 2; return PlyScalarType::Int16; }
  if (tok == "ushort" || tok == "uint16") { out_sz = 2; return PlyScalarType::Uint16; }
  if (tok == "int" || tok == "int32") { out_sz = 4; return PlyScalarType::Int32; }
  if (tok == "uint" || tok == "uint32") { out_sz = 4; return PlyScalarType::Uint32; }
  if (tok == "float" || tok == "float32") { out_sz = 4; return PlyScalarType::Float32; }
  if (tok == "double" || tok == "float64") { out_sz = 8; return PlyScalarType::Float64; }
  out_sz = 0;
  return PlyScalarType::Unknown;
}

double readPlyNumber(const std::uint8_t* p, PlyScalarType t) {
  switch (t) {
    case PlyScalarType::Int8: { std::int8_t v = 0; std::memcpy(&v, p, 1); return static_cast<double>(v); }
    case PlyScalarType::Uint8: return static_cast<double>(*p);
    case PlyScalarType::Int16: { std::int16_t v = 0; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    case PlyScalarType::Uint16: { std::uint16_t v = 0; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    case PlyScalarType::Int32: { std::int32_t v = 0; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    case PlyScalarType::Uint32: { std::uint32_t v = 0; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    case PlyScalarType::Float32: { float v = 0.0f; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    case PlyScalarType::Float64: { double v = 0.0; std::memcpy(&v, p, 8); return v; }
    default: return 0.0;
  }
}

// Official GOOSE 64-class label_key mapping verified against goose_label_mapping.csv
// from https://goose-dataset.de/storage/goose_3d_val.zip.
std::uint8_t mapGooseLabelToStudioClass(std::uint8_t lbl) {
  // Void: 0=undefined, 8=ego_vehicle, 53=sky, 56=outlier
  if (lbl == 0u || lbl == 8u || lbl == 53u || lbl == 56u) return 0u;
  // Bare drivable ground / terrain / road / fallen leaves:
  //   2=snow, 3=cobble, 5=leaves, 7=bikeway, 9=pedestrian_crossing, 11=road_marking,
  //   21=sidewalk, 23=asphalt, 24=gravel, 26=rail_track, 31=soil
  if (lbl == 2u || lbl == 3u || lbl == 5u || lbl == 7u || lbl == 9u ||
      lbl == 11u || lbl == 21u || lbl == 23u || lbl == 24u || lbl == 26u || lbl == 31u) {
    return 1u;
  }
  // Low ground-cover vegetation (drivable grass/moss/crops):
  //   18=moss, 30=crops, 50=low_grass, 51=high_grass, 62=tree_root
  if (lbl == 18u || lbl == 30u || lbl == 50u || lbl == 51u || lbl == 62u) {
    return 2u;
  }
  // Overhanging forest / bush / crown / hedge / scenery vegetation:
  //   16=forest, 17=bush, 27=tree_crown, 52=scenery_vegetation, 59=hedge
  if (lbl == 16u || lbl == 17u || lbl == 27u || lbl == 52u || lbl == 59u) {
    return 4u;
  }
  // Solid obstacles (28=tree_trunk, 29=debris, 22=curb, 14=person, 40=rock, buildings, vehicles, poles, etc.)
  return 6u;
}

}  // namespace

bool OctreeStore::buildFromPly(
    const std::string& ply_path,
    const std::string& out_tkoc_path,
    const OctreeBuildConfig& cfg,
    const std::function<void(float)>& progress_cb) {
  std::ifstream ifs(ply_path, std::ios::binary);
  if (!ifs) {
    return false;
  }

  std::string line;
  if (!std::getline(ifs, line)) return false;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "ply") return false;

  bool is_binary_le = false;
  bool is_ascii = false;
  bool in_vertex_elem = false;
  bool saw_end_header = false;
  std::size_t vertex_count = 0;
  std::vector<PlyProp> props;
  std::size_t row_bytes = 0;

  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "end_header") {
      saw_end_header = true;
      break;
    }

    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "format") {
      std::string fmt;
      iss >> fmt;
      if (fmt == "binary_little_endian") is_binary_le = true;
      else if (fmt == "ascii") is_ascii = true;
    } else if (tok == "element") {
      std::string ename;
      std::size_t ecount = 0;
      iss >> ename >> ecount;
      in_vertex_elem = (ename == "vertex");
      if (in_vertex_elem) {
        vertex_count = ecount;
      }
    } else if (tok == "property" && in_vertex_elem) {
      std::string ptype, pname;
      iss >> ptype >> pname;
      if (ptype == "list") return false;
      std::size_t sz = 0;
      const PlyScalarType st = parsePlyType(ptype, sz);
      if (st == PlyScalarType::Unknown || sz == 0) return false;
      props.push_back(PlyProp{pname, st, sz, row_bytes});
      row_bytes += sz;
    }
  }

  if (!saw_end_header || (!is_binary_le && !is_ascii) || vertex_count == 0 || props.empty() || row_bytes == 0) {
    return false;
  }

  int ix = -1, iy = -1, iz = -1;
  int ir = -1, ig = -1, ib = -1;
  int inx = -1, iny = -1, inz = -1;
  int iint = -1, ilbl = -1, icls = -1, iscal = -1;
  for (int i = 0; i < static_cast<int>(props.size()); ++i) {
    const auto& nm = props[static_cast<std::size_t>(i)].name;
    if (nm == "x") ix = i;
    else if (nm == "y") iy = i;
    else if (nm == "z") iz = i;
    else if (nm == "red" || nm == "r") ir = i;
    else if (nm == "green" || nm == "g") ig = i;
    else if (nm == "blue" || nm == "b") ib = i;
    else if (nm == "nx") inx = i;
    else if (nm == "ny") iny = i;
    else if (nm == "nz") inz = i;
    else if (nm == "intensity") iint = i;
    else if (nm == "label_key") ilbl = i;
    else if (nm == "label" || nm == "classification" || nm == "cls") icls = i;
    else if (nm == "scalar") iscal = i;
  }
  if (ix < 0 || iy < 0 || iz < 0) {
    return false;
  }

  const std::streampos data_pos = ifs.tellg();
  ifs.seekg(0, std::ios::end);
  const std::streampos end_pos = ifs.tellg();
  ifs.seekg(data_pos);
  const std::size_t remaining_bytes =
      (end_pos > data_pos) ? static_cast<std::size_t>(end_pos - data_pos) : 0u;
  const std::size_t max_reserve =
      is_binary_le ? std::min(vertex_count, remaining_bytes / row_bytes)
                   : std::min(vertex_count, remaining_bytes / 5u + 1u);

  std::vector<OctreeVertex> verts;
  verts.reserve(max_reserve);

  auto clampPlyByte = [](double val, std::uint8_t fallback = 0u) -> std::uint8_t {
    if (!std::isfinite(val)) return fallback;
    return static_cast<std::uint8_t>(std::clamp(val, 0.0, 255.0));
  };

  if (is_binary_le) {
    constexpr std::size_t kBatchPts = 65536;
    std::vector<std::uint8_t> buf(kBatchPts * row_bytes);
    std::size_t read_done = 0;
    while (read_done < vertex_count) {
      const std::size_t batch = std::min(kBatchPts, vertex_count - read_done);
      ifs.read(reinterpret_cast<char*>(buf.data()),
               static_cast<std::streamsize>(batch * row_bytes));
      const std::size_t got_pts = static_cast<std::size_t>(ifs.gcount()) / row_bytes;
      if (got_pts == 0) break;

      for (std::size_t k = 0; k < got_pts; ++k) {
        const std::uint8_t* row = buf.data() + k * row_bytes;
        const float px = static_cast<float>(readPlyNumber(row + props[ix].offset, props[ix].type));
        const float py = static_cast<float>(readPlyNumber(row + props[iy].offset, props[iy].type));
        const float pz = static_cast<float>(readPlyNumber(row + props[iz].offset, props[iz].type));
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;

        OctreeVertex v;
        v.x = px;
        v.y = py;
        v.z = pz;
        if (ir >= 0 && ig >= 0 && ib >= 0) {
          v.r = clampPlyByte(readPlyNumber(row + props[ir].offset, props[ir].type), v.r);
          v.g = clampPlyByte(readPlyNumber(row + props[ig].offset, props[ig].type), v.g);
          v.b = clampPlyByte(readPlyNumber(row + props[ib].offset, props[ib].type), v.b);
        }
        if (iint >= 0) {
          v.intensity = clampPlyByte(readPlyNumber(row + props[iint].offset, props[iint].type), v.intensity);
        }
        if (ilbl >= 0) {
          const auto raw_lbl = clampPlyByte(readPlyNumber(row + props[ilbl].offset, props[ilbl].type), 0u);
          v.cls = mapGooseLabelToStudioClass(raw_lbl);
        } else if (icls >= 0) {
          v.cls = clampPlyByte(readPlyNumber(row + props[icls].offset, props[icls].type), 0u);
        }
        if (inx >= 0 && iny >= 0 && inz >= 0) {
          const Eigen::Vector3f n(
              static_cast<float>(readPlyNumber(row + props[inx].offset, props[inx].type)),
              static_cast<float>(readPlyNumber(row + props[iny].offset, props[iny].type)),
              static_cast<float>(readPlyNumber(row + props[inz].offset, props[inz].type)));
          if (n.allFinite() && n.squaredNorm() > 1e-6f) packNormal(v, n);
        }
        if (iscal >= 0) {
          const float sc = static_cast<float>(readPlyNumber(row + props[iscal].offset, props[iscal].type));
          v.scalar = std::isfinite(sc) ? sc : pz;
        } else {
          v.scalar = pz;
        }
        verts.push_back(v);
      }

      read_done += got_pts;
      if (progress_cb) {
        progress_cb(0.25f * static_cast<float>(read_done) / static_cast<float>(vertex_count));
      }
    }
  } else {
    std::vector<double> vals(props.size(), 0.0);
    std::size_t parsed_rows = 0;
    while (parsed_rows < vertex_count && std::getline(ifs, line)) {
      const char* cur = line.c_str();
      char* endptr = nullptr;
      bool row_ok = true;
      for (std::size_t p = 0; p < props.size(); ++p) {
        vals[p] = std::strtod(cur, &endptr);
        if (endptr == cur) {
          row_ok = false;
          break;
        }
        cur = endptr;
      }
      if (!row_ok) {
        continue;  // Skip blank or malformed lines rather than reusing stale values.
      }
      ++parsed_rows;
      const float px = static_cast<float>(vals[ix]);
      const float py = static_cast<float>(vals[iy]);
      const float pz = static_cast<float>(vals[iz]);
      if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
      OctreeVertex v;
      v.x = px;
      v.y = py;
      v.z = pz;
      if (ir >= 0 && ig >= 0 && ib >= 0) {
        v.r = clampPlyByte(vals[ir], v.r);
        v.g = clampPlyByte(vals[ig], v.g);
        v.b = clampPlyByte(vals[ib], v.b);
      }
      if (iint >= 0) v.intensity = clampPlyByte(vals[iint], v.intensity);
      if (ilbl >= 0) v.cls = mapGooseLabelToStudioClass(clampPlyByte(vals[ilbl], 0u));
      else if (icls >= 0) v.cls = clampPlyByte(vals[icls], 0u);
      if (inx >= 0 && iny >= 0 && inz >= 0 &&
          std::isfinite(vals[inx]) && std::isfinite(vals[iny]) && std::isfinite(vals[inz])) {
        const Eigen::Vector3f n(
            static_cast<float>(vals[inx]),
            static_cast<float>(vals[iny]),
            static_cast<float>(vals[inz]));
        if (n.allFinite() && n.squaredNorm() > 1e-6f) packNormal(v, n);
      }
      if (iscal >= 0 && std::isfinite(vals[iscal])) {
        const float sc = static_cast<float>(vals[iscal]);
        v.scalar = std::isfinite(sc) ? sc : v.z;
      } else {
        v.scalar = v.z;
      }
      verts.push_back(v);
    }
  }

  if (verts.empty()) {
    return false;
  }

  auto nested_cb = [&](float p) {
    if (progress_cb) progress_cb(0.25f + 0.75f * p);
  };
  return buildFromVertices(verts, out_tkoc_path, 0.0, 0.0, 0.0, cfg, nested_cb);
}

}  // namespace tkp

