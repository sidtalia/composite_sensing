#pragma once

#include <memory>
#include <string>
#include <vector>

#include "composite_sensing/assimp_mesh_load.hpp"
#include "composite_sensing/mesh_raycaster.hpp"

namespace composite_sensing
{

/** Headless Vulkan rayQuery closest-hit against a static triangle mesh. */
class VulkanMeshRaycaster
{
public:
  VulkanMeshRaycaster(const VulkanMeshRaycaster &) = delete;
  VulkanMeshRaycaster & operator=(const VulkanMeshRaycaster &) = delete;
  ~VulkanMeshRaycaster();

  /** Loads the mesh file and builds the acceleration structure. Throws without a ray-query GPU. */
  static std::unique_ptr<VulkanMeshRaycaster> create(const std::string & mesh_path);
  static std::unique_ptr<VulkanMeshRaycaster> create(const TriangleMesh & mesh);

  size_t triangle_count() const { return triangle_count_; }
  /** Closest hit. hits[i].hit == 0 on a miss (t undefined). */
  void batchIntersect(const Ray * rays, Hit * hits, size_t n);
  /** GPU closest hit; normal from the hit primitive's vertices on the host, flipped to face the ray. */
  void batchIntersectPlane(const Ray * rays, HitPlane * hits, size_t n);
  /** Fused PF sensor update, one dispatch: n_particles workgroups, threads over beams, shared-memory sum. */
  void particleLogWeights(const PfWeightJob & job, float * out);

private:
  VulkanMeshRaycaster() = default;
  void init(const TriangleMesh & mesh);

  size_t triangle_count_{0};
  std::vector<float> face_normals_;  // unit normal per triangle (0 if degenerate), 3 floats
  std::vector<Hit> plane_scratch_;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace composite_sensing
