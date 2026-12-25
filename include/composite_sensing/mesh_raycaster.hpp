#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace composite_sensing
{

/** Closest-hit ray. Direction should be unit length. Layout matches the compute shader. */
struct alignas(16) Ray
{
  float ox, oy, oz, tmin;
  float dx, dy, dz, tmax;
};

struct alignas(16) Hit
{
  float t;
  uint32_t hit;  // 1 = closest hit, 0 = miss
  uint32_t pad0{0};
  uint32_t pad1{0};
};

/** Closest-hit plus geometric normal (unit, facing the incoming ray). */
struct HitPlane
{
  float t{-1.f};
  uint32_t hit{0};
  float nx{0.f};
  float ny{0.f};
  float nz{1.f};
};

/** Particle pose for fused PF weighting: rows of [R | o], R = body rotation, o = lidar origin (map frame). */
struct alignas(16) PfPose
{
  float r[12];
};

/** Beam in the base frame plus its measured-range bin. */
struct alignas(16) PfBeam
{
  float dx, dy, dz;
  uint32_t r_bin;
};

/**
 * One fused PF sensor update: out[i] = sum_s table[beams[s].r_bin * bins + d(i, s)], where d is the hit range bin
 * (clamped to [0, max_px]) of ray (o_i, R_i * beam_s, [0, tmax]), or max_px on a miss.
 * Sizes are taken from the job at run time. table_id changes whenever the table contents change.
 */
struct PfWeightJob
{
  const PfPose * poses{nullptr};
  size_t n_particles{0};
  const PfBeam * beams{nullptr};
  size_t n_beams{0};
  const float * table{nullptr};
  uint32_t bins{0};
  uint64_t table_id{0};
  int32_t max_px{0};
  float inv_res{0.f};
  float tmax{0.f};
};

class MeshRaycaster
{
public:
  virtual ~MeshRaycaster() = default;

  /** True when particleLogWeights runs the whole sensor update in one GPU pass. */
  virtual bool hasParticleLogWeights() const { return false; }
  /** Fused ray cast + table lookup + per-particle sum. out has job.n_particles floats. */
  virtual void particleLogWeights(const PfWeightJob & /*job*/, float * /*out*/) {}

  virtual const char * backend_name() const = 0;
  virtual size_t triangle_count() const = 0;

  /** Closest-hit intersect. hits[i].hit == 0 on miss (t undefined). */
  virtual void batchIntersect(const Ray * rays, Hit * hits, size_t n) = 0;

  /** Closest-hit with face normal (for point-to-plane registration). */
  virtual void batchIntersectPlane(const Ray * rays, HitPlane * hits, size_t n) = 0;
};

/**
 * Create a raycaster for map_file.
 * backend: "auto" (Vulkan RT then Embree), "vulkan", or "embree".
 * used: optional, filled with the backend actually constructed.
 */
std::unique_ptr<MeshRaycaster> create_mesh_raycaster(
  const std::string & mesh_path,
  const std::string & backend,
  std::string * used = nullptr);

}  // namespace composite_sensing
