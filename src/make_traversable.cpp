// make_traversable MESH [--seed X Y Z]... [--clearance M] [--step M] [--slope DEG] [--grid M]
// Writes <MESH without extension>.traversable, the file the mesh particle filter needs next to its map: one byte
// per triangle, 1 = the robot can drive there. --seed: a point on the ground the robot can be at, in the mesh
// frame; repeat it for floors the ground does not lead to. Without one, the largest connected surface is taken.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>

#include "composite_sensing/traversable.hpp"

int main(int argc, char ** argv)
{
  using namespace composite_sensing;
  try {
    std::string path;
    TraversableParams prm;
    for (int a = 1; a < argc; ++a) {
      const std::string k = argv[a];
      const auto number = [&] {
          if (++a >= argc) {
            throw std::runtime_error(k + " needs a value");
          }
          return std::stod(argv[a]);
        };
      if (k == "--seed") {
        const double x = number();
        const double y = number();
        prm.seeds.emplace_back(x, y, number());
      } else if (k == "--clearance") {
        prm.clearance_m = number();
      } else if (k == "--step") {
        prm.max_step_m = number();
      } else if (k == "--slope") {
        prm.max_slope_deg = number();
      } else if (k == "--grid") {
        prm.grid_m = number();
      } else if (path.empty() && k[0] != '-') {
        path = k;
      } else {
        throw std::runtime_error("unknown argument " + k);
      }
    }
    if (path.empty()) {
      throw std::runtime_error("usage: make_traversable MESH [--seed X Y Z]... [--clearance M] [--step M] "
        "[--slope DEG] [--grid M]");
    }
    // The same loader as the particle filter: same triangle order.
    const TriangleMesh mesh = TriangleMesh::load(path);
    const auto map = VulkanMeshRaycaster::create(mesh);
    const std::vector<uint8_t> t = label_traversable(mesh, *map, prm);
    const std::string out = traversable_path(path);
    std::ofstream f(out, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(t.data()), static_cast<std::streamsize>(t.size()));
    f.close();
    if (!f) {
      throw std::runtime_error("cannot write " + out);
    }
    const size_t n = std::accumulate(t.begin(), t.end(), size_t{0});
    std::printf("%s: %zu of %zu triangles traversable\n", out.c_str(), n, t.size());
    return n > 0 ? 0 : 1;
  } catch (const std::exception & e) {
    std::fprintf(stderr, "make_traversable: %s\n", e.what());
    return 1;
  }
}
