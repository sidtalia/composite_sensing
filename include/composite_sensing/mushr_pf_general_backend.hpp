#pragma once

#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "composite_sensing/mesh_raycaster.hpp"
#include "composite_sensing/particle_filter_backend.hpp"

namespace composite_sensing
{

/**
 * mushr_pf's particle filter (prl-mushr/mushr_pf) generalised to 6-DoF against a triangle mesh (Vulkan RT / Embree).
 * Same inputs and outputs as ConstantTwistMeshPfBackend: odom delta in, map<-base mean + 6x6 covariance out.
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
 *  - combine: weight = prod_rays p(r|d) ^ squash (in log space; the product underflows at 3-D beam counts).
 *    The sensor update overwrites the weights (range_libc eval_sensor_model), then low-variance resampling every scan.
 *  - init: drivable cells (down-cast hits on up-facing faces) x mushr_init_headings, every k-th cell, as mushr's
 *    free-cell init. Optional kidnapped detection (moving mean of the mean weight) + regional global localization.
 */
class MushrPfGeneralBackend : public ParticleFilterBackend
{
public:
  MushrPfGeneralBackend();
  ~MushrPfGeneralBackend() override;

  void configure(const MeshLocalizerConfig & config) override;
  void global_init() override;
  void seed_from_pose(
    const std::array<double, 3> & translation,
    const std::array<double, 4> & rotation_xyzw,
    double trans_std_m,
    double rot_std_rad) override;
  void reset() override;
  std::optional<PoseMap> localize(const LidarFrame & cloud, const OdomDelta & odom) override;

  const std::string & raycast_backend_used() const override { return raycast_backend_used_; }
  size_t triangle_count() const override { return map_ ? map_->triangle_count() : 0; }
  size_t particle_count() const override { return particles_.size(); }
  bool tracking() const override { return tracking_; }
  Timing last_timing() const override { return last_timing_; }
  const char * model_name() const override { return "mushr"; }
  void snapshot(size_t n, std::vector<float> & out) const override;

  /** Last scan: log(mean squashed weight) / (squash * beams), beams used, regional search active. */
  double last_log_conf_per_beam() const { return last_log_conf_per_beam_; }
  size_t last_beams() const { return last_beams_; }
  bool relocalizing() const { return region_ >= 0; }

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
  void motion_update(double dt, const OdomDelta & odom, const FixNoise & fn, std::vector<Particle> & ps);
  size_t select_beams(const LidarFrame & cloud);
  void sensor_update(const LidarFrame & cloud);
  void resample();
  PoseMap mean_pose() const;
  void start_regional();
  void regional_step();

  MeshLocalizerConfig cfg_{};
  std::unique_ptr<MeshRaycaster> map_;
  std::string raycast_backend_used_{"embree"};
  std::vector<Particle> particles_;
  std::vector<Ray> rays_;
  std::vector<Hit> hits_;
  std::vector<Eigen::Vector3f> beam_dir_base_;
  std::vector<int> beam_r_bin_;
  std::vector<double> log_table_;  // [r_bin * bins_ + d_bin] = log p(r | d)
  std::vector<float> log_table_f_;  // same, for the GPU pass
  uint64_t table_id_{0};  // bumped by build_table
  std::vector<PfPose> pf_poses_;
  std::vector<PfBeam> pf_beams_;
  std::vector<float> pf_out_;
  int bins_{0};
  int max_px_{0};
  std::vector<Cell> permissible_;
  mutable std::mutex mu_;

  bool initialized_{false};
  bool tracking_{false};
  double anneal_t_s_{0.0};  // time since the last (re)initialisation, for the noise annealing
  int64_t last_stamp_ns_{0};
  double last_log_conf_{0.0};
  double last_log_conf_per_beam_{0.0};
  size_t last_beams_{0};
  double squash_eff_{0.2};

  // Kidnapped detection + regional global localization (mushr_pf global_localization()).
  bool conf_update_{false};
  std::deque<double> conf_hist_;
  int region_{-1};
  int region_round_{0};
  std::vector<std::vector<Cell>> regions_;
  std::vector<Particle> candidates_;

  std::mt19937 rng_{std::random_device{}()};
  Timing last_timing_{};
};

}  // namespace composite_sensing
