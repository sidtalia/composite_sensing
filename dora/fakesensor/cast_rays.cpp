// cast MESH RAYS.bin OUT.bin: closest-hit t per ray (float, -1 = miss), Vulkan RT.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "composite_sensing/vulkan_mesh_raycaster.hpp"
using namespace composite_sensing;
int main(int, char ** argv)
{
  auto m = VulkanMeshRaycaster::create(std::string(argv[1]));
  for (int a = 2; argv[a] && argv[a + 1]; a += 2) {
    std::ifstream f(argv[a], std::ios::binary | std::ios::ate);
    const size_t n = f.tellg() / sizeof(Ray); f.seekg(0);
    std::vector<Ray> rays(n); f.read(reinterpret_cast<char *>(rays.data()), n * sizeof(Ray));
    std::vector<Hit> h(n); m->batchIntersect(rays.data(), h.data(), n);
    std::vector<float> t(n); for (size_t i = 0; i < n; ++i) t[i] = h[i].hit ? h[i].t : -1.f;
    std::ofstream(argv[a + 1], std::ios::binary).write(reinterpret_cast<char *>(t.data()), n * sizeof(float));
  }
}
