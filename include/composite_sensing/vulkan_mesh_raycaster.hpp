#pragma once

#include <memory>
#include <vector>

#include "composite_sensing/assimp_mesh_load.hpp"
#include "composite_sensing/mesh_raycaster.hpp"

namespace composite_sensing
{

/** Headless Vulkan rayQuery closest-hit against a static triangle mesh. */
class VulkanMeshRaycaster : public MeshRaycaster
{
public:
  VulkanMeshRaycaster(const VulkanMeshRaycaster &) = delete;
  VulkanMeshRaycaster & operator=(const VulkanMeshRaycaster &) = delete;
  ~VulkanMeshRaycaster() override;

  static std::unique_ptr<VulkanMeshRaycaster> create(const TriangleMesh & mesh);

  const char * backend_name() const override { return "vulkan"; }
  size_t triangle_count() const override { return triangle_count_; }
  void batchIntersect(const Ray * rays, Hit * hits, size_t n) override;
  /** GPU closest hit; normal from the hit primitive's vertices on the host. */
  void batchIntersectPlane(const Ray * rays, HitPlane * hits, size_t n) override;
  bool hasParticleLogWeights() const override { return true; }
  /** One dispatch: n_particles workgroups, threads over beams, shared-memory sum per particle. */
  void particleLogWeights(const PfWeightJob & job, float * out) override;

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
