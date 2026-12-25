#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "composite_sensing/mesh_localizer_backend.hpp"

namespace composite_sensing
{

/** What the nodes need from a particle-filter backend (mesh PF or mushr PF general), besides localize(). */
class ParticleFilterBackend : public MeshLocalizerBackend
{
public:
  /** Last localize() wall times (ms). Raycast is the mesh matcher. */
  struct Timing
  {
    double fill_ms{0};
    double raycast_ms{0};
    double weight_ms{0};
    double localize_ms{0};
    double motion_ms{0};     // mushr: motion update (all odom steps since the last scan)
    double sensor_ms{0};     // mushr: beam selection + ray casting + weights
    double resample_ms{0};   // mushr: mean pose + resampling
    size_t n_rays{0};
    size_t n_beams{0};
    /** mushr: log(mean squashed weight) / (squash * beams), the kidnap confidence. NaN for the mesh PF. */
    double log_conf_per_beam{std::numeric_limits<double>::quiet_NaN()};
    bool relocalizing{false};
  };

  virtual const std::string & raycast_backend_used() const = 0;
  virtual size_t triangle_count() const = 0;
  virtual size_t particle_count() const = 0;
  virtual bool tracking() const = 0;
  virtual Timing last_timing() const = 0;
  /** Debug: up to n particles (evenly strided) as x, y, z, yaw (map frame), appended to out. Default: none. */
  virtual void snapshot(size_t /*n*/, std::vector<float> & /*out*/) const {}
  /** Short name for logs: "mesh" or "mushr". */
  virtual const char * model_name() const = 0;
};

}  // namespace composite_sensing
