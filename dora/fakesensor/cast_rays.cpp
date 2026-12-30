// cast_rays MESH.tri RAYS.bin OUT.bin [RAYS2.bin OUT2.bin ...]: closest-hit t per ray (float32, -1 = miss), Vulkan RT
// (the mesh PF's raycaster). Used by the map export (hound_mujoco unsplat_allen/eval/scene_to_pf.py).
//   MESH.tri: uint64 n_vertices, uint64 n_triangles, float32 xyz [n_vertices, 3], uint32 indices [n_triangles, 3]
//   RAYS.bin: composite_sensing::Ray [n] (float32 ox oy oz tmin dx dy dz tmax)
// No assimp: builds anywhere with Vulkan headers >= 1.2.162 and glslang with ray query (stark: ~/opt/vk1.3.275):
//   G=glslangValidator; I=<Vulkan-Headers>/include; S=shaders; B=<build dir>
//   $G -V $S/mesh_rayquery.comp --target-env vulkan1.2 --vn kMeshRayquerySpv -o $B/mesh_rayquery.spv.h
//   $G -V $S/mesh_pf_weights.comp --target-env vulkan1.2 --vn kMeshPfWeightsSpv -o $B/mesh_pf_weights.spv.h
//   g++ -O2 -std=c++17 -Iinclude -I$B -I$I dora/fakesensor/cast_rays.cpp src/vulkan_mesh_raycaster.cpp -lvulkan
//     -o $B/cast_rays
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "composite_sensing/vulkan_mesh_raycaster.hpp"
using namespace composite_sensing;

int main(int argc, char ** argv)
{
  if (argc < 4 || argc % 2) {
    std::fprintf(stderr, "usage: cast_rays MESH.tri RAYS.bin OUT.bin [RAYS2.bin OUT2.bin ...]\n");
    return 2;
  }
  std::ifstream mf(argv[1], std::ios::binary);
  uint64_t nv = 0, nt = 0;
  mf.read(reinterpret_cast<char *>(&nv), 8).read(reinterpret_cast<char *>(&nt), 8);
  TriangleMesh mesh;
  mesh.vertices.resize(3 * nv);
  mesh.indices.resize(3 * nt);
  mf.read(reinterpret_cast<char *>(mesh.vertices.data()), 12 * nv);
  mf.read(reinterpret_cast<char *>(mesh.indices.data()), 12 * nt);
  if (!mf || mf.peek() != EOF) {
    throw std::runtime_error(std::string("cast_rays: bad mesh file ") + argv[1]);
  }
  auto m = VulkanMeshRaycaster::create(mesh);
  for (int a = 2; a + 1 < argc; a += 2) {
    std::ifstream f(argv[a], std::ios::binary | std::ios::ate);
    const size_t bytes = f.tellg();
    if (!f || bytes % sizeof(Ray)) {
      throw std::runtime_error(std::string("cast_rays: bad ray file ") + argv[a]);
    }
    const size_t n = bytes / sizeof(Ray);
    f.seekg(0);
    std::vector<Ray> rays(n);
    f.read(reinterpret_cast<char *>(rays.data()), bytes);
    std::vector<Hit> h(n);
    m->batchIntersect(rays.data(), h.data(), n);
    std::vector<float> t(n);
    for (size_t i = 0; i < n; ++i) {
      t[i] = h[i].hit ? h[i].t : -1.f;
    }
    std::ofstream(argv[a + 1], std::ios::binary).write(reinterpret_cast<char *>(t.data()), n * sizeof(float));
  }
}
