#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "composite_sensing/assimp_mesh_load.hpp"
#include "composite_sensing/vulkan_mesh_raycaster.hpp"

namespace composite_sensing
{

/** An up-facing surface with room for the robot above it, at one point of a grid seen from above. */
struct SurfaceCell
{
  size_t column;  // y index * nx + x index
  uint32_t prim;
  bool covered;   // there is another surface above
  bool lowest;    // and none more than 1 m below
  Eigen::Vector3d p;
  Eigen::Vector3d n;
};

inline size_t grid_nx(const std::array<double, 6> & box, double grid_m)
{
  return static_cast<size_t>((box[3] - box[0]) / grid_m) + 1;
}

/** Down-casts a grid over box [xmin,ymin,zmin,xmax,ymax,zmax] and keeps every surface down each column that
 *  is flatter than max_slope_deg with clearance_m of free space above it. Hit normals face the ray, so the
 *  underside of a slab looks up-facing too: the slab above it fails the clearance. */
std::vector<SurfaceCell> surface_cells(
  VulkanMeshRaycaster & map, const std::array<double, 6> & box, double grid_m, double max_slope_deg,
  double clearance_m);

struct TraversableParams
{
  double grid_m{0.25};
  double max_slope_deg{30.0};
  double clearance_m{0.5};     // robot height
  double max_step_m{0.2};      // between neighbouring grid points
  /// Points the robot can be at. Everything it can drive to from them counts. Empty: the ground, which is the
  /// connected surface with the most area under the open sky and nothing below it (size alone picks big roofs).
  /// An indoor map without any goes by the area with nothing below.
  std::vector<Eigen::Vector3d> seeds;
};

/** One byte per triangle: 1 = the robot can drive there. Roofs, insides of closed buildings, ledges and
 *  bushes have no drivable way in, so they get 0 without any names or labels in the mesh. */
std::vector<uint8_t> label_traversable(
  const TriangleMesh & mesh, VulkanMeshRaycaster & map, const TraversableParams & params);

/** <mesh path without extension>.traversable */
std::string traversable_path(const std::string & mesh_path);

/** Reads the labels of a mesh with n triangles. Throws, with what to do, when they are missing or not its own. */
std::vector<uint8_t> load_traversable(const std::string & mesh_path, size_t n);

}  // namespace composite_sensing
