#include "tkp/octree/octree_store.hpp"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void printUsage(const char* prog) {
  std::cout << "Usage: " << prog
            << " <input.ply> <output.tkoc> [--max-depth 7] [--max-pts-per-node 40000]\n";
}

std::uint32_t parseUint32Strict(const std::string& raw, const std::string& opt, bool allow_zero) {
  if (raw.empty() || !std::isdigit(static_cast<unsigned char>(raw[0]))) {
    throw std::invalid_argument("Option '" + opt + "' expects an unsigned integer, got '" + raw + "'.");
  }
  std::size_t pos = 0;
  unsigned long val = 0;
  try {
    val = std::stoul(raw, &pos, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid unsigned integer '" + raw + "' for option '" + opt + "'.");
  }
  if (pos != raw.size() || val > static_cast<unsigned long>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument("Out-of-range unsigned integer '" + raw + "' for option '" + opt + "'.");
  }
  if (!allow_zero && val == 0ul) {
    throw std::invalid_argument("Option '" + opt + "' must be >= 1.");
  }
  return static_cast<std::uint32_t>(val);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        printUsage(argv[0]);
        return 0;
      }
    }
    if (argc < 3) {
      printUsage(argv[0]);
      return 2;
    }

    const std::string in_ply = argv[1];
    const std::string out_tkoc = argv[2];
    if (in_ply.empty() || in_ply[0] == '-' || out_tkoc.empty() || out_tkoc[0] == '-') {
      throw std::invalid_argument("Expected positional <input.ply> <output.tkoc> before optional flags.");
    }

    tkp::OctreeBuildConfig cfg;
    for (int i = 3; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--max-depth") {
        if (i + 1 >= argc) {
          throw std::invalid_argument("Option '--max-depth' requires a value.");
        }
        cfg.max_depth = parseUint32Strict(argv[++i], arg, true);
        if (cfg.max_depth > 20u) {
          throw std::invalid_argument("Option '--max-depth' must be <= 20.");
        }
      } else if (arg == "--max-pts-per-node") {
        if (i + 1 >= argc) {
          throw std::invalid_argument("Option '--max-pts-per-node' requires a value.");
        }
        cfg.max_points_per_node = parseUint32Strict(argv[++i], arg, false);
      } else {
        throw std::invalid_argument("Unknown option '" + arg + "'.");
      }
    }

    if (const auto parent = std::filesystem::path(out_tkoc).parent_path(); !parent.empty()) {
      std::filesystem::create_directories(parent);
    }

    std::cout << "Indexing PLY -> TKOC Octree...\n"
              << "  Input PLY:   " << in_ply << "\n"
              << "  Output TKOC: " << out_tkoc << "\n"
              << "  Config:      max_depth=" << cfg.max_depth
              << ", max_pts_per_node=" << cfg.max_points_per_node << "\n";

    const auto t0 = std::chrono::steady_clock::now();
    if (!tkp::OctreeStore::buildFromPly(in_ply, out_tkoc, cfg)) {
      std::cerr << "Error: Failed to convert PLY to TKOC.\n";
      return 1;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    tkp::OctreeStore verify;
    if (!verify.open(out_tkoc)) {
      std::cerr << "Error: Output TKOC failed verification open.\n";
      return 1;
    }
    const auto& h = verify.header();
    const double mb = static_cast<double>(std::filesystem::file_size(out_tkoc)) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Done in " << sec << " s!\n"
              << "  Total points: " << h.total_points << "\n"
              << "  Octree nodes: " << h.node_count << " (max depth " << h.max_depth << ")\n"
              << "  Bounds (m):   X[" << h.bbox_min[0] << ", " << h.bbox_max[0] << "] "
              << "Y[" << h.bbox_min[1] << ", " << h.bbox_max[1] << "] "
              << "Z[" << h.bbox_min[2] << ", " << h.bbox_max[2] << "]\n"
              << "  TKOC size:    " << mb << " MiB\n";
    return 0;
  } catch (const std::invalid_argument& e) {
    std::cerr << "Error: " << e.what() << '\n';
    printUsage(argv[0]);
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
