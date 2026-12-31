#pragma once

#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "composite_sensing/mesh_localizer_backend.hpp"
#include "composite_sensing/vulkan_mesh_raycaster.hpp"

namespace composite_sensing
{

/**
 * mushr_pf's particle filter (prl-mushr/mushr_pf) generalised to 6-DoF against a triangle mesh (Vulkan RT).
 * Odom steps in, map<-base mean + 6x6 covariance out.
 *
 * The math in between is mushr_pf's:
 *  - motion: one step per odom message between the two scans (mushr runs its motion model on every VESC message).
 *    The car model is gone: each step's 6-DoF body twist (v = dp/dt, w = log(dq)/dt) gets white noise
 *    (twist_v_noise m/s, twist_w_noise rad/s per axis), then mushr's fixed x/y (map) and yaw (map z) noise;
 *    z and roll/pitch fixed noise are the 6-DoF extension. After every (re)initialisation the fixed noises decay
 *    from init_* to the tracking values (anneal_tau_s). The particles move in parallel, in fixed chunks with one
 *    RNG stream each (seeded from the filter's RNG), so results do not depend on the thread count.
 *  - beams: valid returns only (0.01 m < r < max range), evenly spaced in angle (azimuth x elevation cells).
 *  - per-ray model: the precomputed p(r | d) table (z_hit Gaussian, z_short, z_max, z_rand; columns normalised),
 *    in range bins of mushr_range_res_m. A miss is a max-range expected return (range_libc semantics).
 *  - combine: weight = prod_rays p(r|d) ^ squash_eff (in log space; one GPU pass over particles x beams).
 *    The sensor update overwrites the weights (range_libc eval_sensor_model), then low-variance resampling every scan.
 *  - init: mushr_init_samples Halton samples of x, y and heading on the drivable cells. The first scan weighs them
 *    all; mushr_init_particles drawn from them go on for mushr_init_particles_s. A cell is a down-cast
 *    hit on any level (every floor) that faces up, has clearance to the surface above, and lies on a traversable
 *    triangle (<map>.traversable, one byte per triangle, written by make_traversable; required).
 *    Optional kidnapped detection (moving mean of the mean weight) + regional global localization.
 */
class MushrPfGeneralBackend
{
public:
  /** Last localize() wall times (ms) and counters. */
  struct Timing
  {
    double fill_ms{0};       // beam selection + pose upload
    double raycast_ms{0};    // GPU pass
    double weight_ms{0};     // normalise
    double localize_ms{0};
    double motion_ms{0};     // motion update (all odom steps since the last scan)
    double sensor_ms{0};     // beam selection + ray casting + weights
    double resample_ms{0};   // mean pose + resampling
    size_t n_rays{0};
    size_t n_beams{0};
    /** log(mean squashed weight) / (squash_eff * beams), the kidnap confidence. */
    double log_conf_per_beam{std::numeric_limits<double>::quiet_NaN()};
    bool relocalizing{false};
    /** The pose can be used. Not at the start, once lost, or until a new seed or search fits. */
    bool found{false};
    /** Effective share of the particles, 1 / (N sum w^2), before resampling: 1 = all weights equal. */
    double n_eff{std::numeric_limits<double>::quiet_NaN()};
  };

  void configure(const MeshLocalizerConfig & config);
  /** Spread particles over the drivable cells in init_bb (kidnapped / cold start). */
  void global_init();
  /** Gaussian scatter around a map<-base pose (xyzw). */
  void seed_from_pose(
    const std::array<double, 3> & translation,
    const std::array<double, 4> & rotation_xyzw,
    double trans_std_m,
    double rot_std_rad);
  /** Stop filtering until the next seed / global_init (ArUco hunt wait). */
  void reset();
  /** One filter step: the odom steps since the last scan, then this scan (sensor frame). nullopt: not localized. */
  std::optional<PoseMap> localize(const LidarFrame & cloud, const std::vector<OdomStep> & odom);

  size_t triangle_count() const { return map_ ? map_->triangle_count() : 0; }
  size_t particle_count() const { return particles_.size(); }
  bool tracking() const { return tracking_; }
  Timing last_timing() const { return last_timing_; }
  /** Debug: up to n particles (evenly strided) as x, y, z, yaw (map frame), appended to out. */
  void snapshot(size_t n, std::vector<float> & out) const;

private:
  struct Particle
  {
    Eigen::Vector3d p{0, 0, 0};
    Eigen::Quaterniond q{1, 0, 0, 0};
    double weight{1.0};
    double logw{0.0};
  };
  struct Cell
  {
    Eigen::Vector3d p;
    Eigen::Quaterniond tilt;
  };

  void build_table();
  void compute_permissible();
  void place_on_cells(const std::vector<Cell> & cells, size_t n);
  struct FixNoise {double xy, theta, z, rp;};
  /** The fixed noises at anneal_t_s_ after the last (re)initialisation (annealed from init_* to the tracking values). */
  FixNoise fix_noise() const;
  void motion_update(double dt, const std::vector<OdomStep> & odom, const FixNoise & fn, std::vector<Particle> & ps);
  size_t select_beams(const LidarFrame & cloud, int beams);
  void sensor_update(const LidarFrame & cloud, int beams);
  void resample(size_t M);
  PoseMap mean_pose() const;
  void clear_confidence();
  void start_regional();
  void regional_step();

  MeshLocalizerConfig cfg_{};
  std::unique_ptr<VulkanMeshRaycaster> map_;
  std::vector<Particle> particles_;
  std::vector<Eigen::Vector3f> beam_dir_base_;
  std::vector<int> beam_r_bin_;
  std::vector<float> log_table_;  // [r_bin * bins_ + d_bin] = log p(r | d)
  uint64_t table_id_{0};  // bumped by build_table
  std::vector<PfPose> pf_poses_;
  std::vector<PfBeam> pf_beams_;
  std::vector<float> pf_out_;
  int bins_{0};
  int max_px_{0};
  std::vector<Cell> permissible_;
  std::vector<uint8_t> traversable_;  // per triangle
  mutable std::mutex mu_;

  bool initialized_{false};
  bool tracking_{false};
  bool score_samples_{false};  // particles_ are the samples of a global start, not weighed yet
  double anneal_t_s_{0.0};  // time since the last (re)initialisation, for the noise annealing
  int64_t last_stamp_ns_{0};
  size_t last_beams_{0};
  double squash_eff_{0.2};

  // Kidnapped detection + regional global localization (mushr_pf global_localization()).
  bool found_{false}, lost_{false};  // lost_ stays until a seed, global_init or search
  std::deque<double> conf_hist_;
  int region_{-1};
  int region_round_{0};
  std::vector<std::vector<Cell>> regions_;
  std::vector<Particle> candidates_;

  std::mt19937 rng_{std::random_device{}()};
  Timing last_timing_{};
};

}  // namespace composite_sensing
