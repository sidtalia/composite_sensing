#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "composite_sensing/lidar_device.hpp"

namespace composite_sensing
{

/**
 * MushrPfGeneralBackend: mushr_pf's math, 6-DoF, odom-driven. Defaults = the mushr_pf constants. Node parameters are
 * the field names with a "mushr_" prefix.
 */
struct MushrPfParams
{
  /**
   * Motion: one step per odom message between two scans (mushr_pf: one per VESC message). Each step's 6-DoF body
   * twist gets white noise, then the fixed noises below are added. odom_hz only splits a delta that arrives without
   * its odom steps (no odom queue in the caller).
   */
  double odom_hz{200.0};
  double twist_v_noise{0.02};   // m/s, each body axis, per odom step
  double twist_w_noise{0.02};   // rad/s, each body axis, per odom step
  // Tracking fixed noises, per odom step (bag 0830 sweep, 2026-12-24; mushr KM_X/Y 0.03, KM_THETA 0.1).
  double xy_fix_noise{0.03};     // m, map frame (0.001 tested 2026-12-24: drifts, false kidnap alarms)
  double theta_fix_noise{0.003}; // rad about map z
  double z_fix_noise{0.0075};    // 6-DoF extension (mushr is 2-D): m
  double rp_fix_noise{0.0025};   // 6-DoF extension: roll/pitch rad
  /**
   * Annealing: after every (re)initialisation (seed, global init, regional search) the fixed noises start at the
   * init_* values and decay geometrically to the values above: sigma(t) = trk * (init / trk)^exp(-t / tau).
   * anneal_tau_s 0 = off (the values above from the start).
   */
  double anneal_tau_s{3.0};
  double init_xy_fix_noise{0.03};
  double init_theta_fix_noise{0.05};
  double init_z_fix_noise{0.03};
  double init_rp_fix_noise{0.01};
  double z_hit{0.80};
  double z_short{0.1};
  double z_max{0.05};
  double z_rand{0.05};
  double sigma_hit_px{8.0};     // SIGMA_HIT, in range bins
  double range_res_m{0.05};     // range bin (mushr: the occupancy map resolution)
  double squash{0.2};           // INV_SQUASH_FACTOR: weight = prod(p)^squash
  /** > 0: exponent = squash * squash_ref_beams / beams (mushr_pf: ~60 rays), so sharpness does not grow with beams. */
  double squash_ref_beams{60.0};  // default "ref60"; 0 = literal mushr (squash applied to the full beam product)
  /** Beam selection: "angular" (evenly spaced in azimuth x elevation; mushr: every k-th valid ray) or "random". */
  std::string beam_select{"angular"};
  /** Global init: drivable cells (down-cast hits on up-facing faces in init_bb) x headings, as mushr's free cells. */
  double init_grid_m{0.25};
  int init_headings{4};
  double base_height_m{0.0};    // base_link above the ground
  double init_max_slope_deg{30.0};
  /** Global init: keep every up-facing surface down each column (all floors of a building), not only the first.
   *  Off by default: hit normals are flipped to face the ray, so the ground inside a solid (closed) building block
   *  would count too. Turn on for maps with hollow, multi-floor buildings. */
  bool init_all_levels{false};
  /** A surface below another one counts only with this much free space up to the surface above it (robot height;
   *  also rejects slab undersides, whose only "space above" is the slab). */
  double init_clearance_m{0.5};
  /** Kidnapped detection + regional global localization (in mushr_pf it only runs after a global localization). */
  bool kidnap_detect{false};
  /** Threshold on the moving mean of log(mean squashed weight) / (squash * beams): mushr's 1e-20 at 60 rays, 0.2. */
  // Calibrated on bag 0830 with the defaults (2026-12-24): correct runs min -5.30, kidnapped seed median -5.38.
  // (literal mushr 1e-20: -3.8376)
  double kidnap_log_conf_per_beam{-5.35};
  int conf_history{10};
  int regions{25};
  int regional_rounds{5};
  /** Global init runs the regional search (mushr global_localization()) instead of one spread over init_bb. */
  bool global_regional{false};
  /** Sensor update as one GPU pass (ray cast + table + per-particle sum) when the raycaster supports it. */
  bool gpu_fused{true};
  /** Debug: also run the CPU path each scan and print the log-weight difference (slow). */
  bool gpu_fused_check{false};
};

/** Pose of base_link in map (FLU / ROS REP-103). rotation = xyzw. */
struct PoseMap
{
  std::array<double, 3> translation{0, 0, 0};
  std::array<double, 4> rotation{0, 0, 0, 1};  // xyzw
  /**
   * Row-major 6×6 pose covariance (x, y, z, rot_x, rot_y, rot_z).
   * Rotation block is the rotation-vector tangent at the mean (map frame).
   */
  std::array<double, 36> covariance{};
  /** sqrt(max(var_x, var_y)); floor applied. Legacy EKF scalar. */
  double position_stddev_m{0.5};
  bool valid{false};
};

/** Incremental odom: T_base(t−1)←base(t), motion in the previous body frame. */
struct OdomStep
{
  double dt{0.0};  // s
  std::array<double, 3> translation{0, 0, 0};       // in the body frame at the start of the step
  std::array<double, 4> rotation_xyzw{0, 0, 0, 1};
};

struct OdomDelta
{
  bool valid{false};
  std::array<double, 3> translation{0, 0, 0};
  std::array<double, 4> rotation_xyzw{0, 0, 0, 1};
  /** The odom messages between the two scans, in order; they compose to translation/rotation. May be empty. */
  std::vector<OdomStep> steps;
};

struct MeshLocalizerConfig
{
  std::string map_file;
  std::string map_frame{"map"};
  std::string base_frame{"base_link"};
  /** Extrinsic: lidar pose in base_link (xyz meters, xyzw). */
  std::array<double, 3> t_base_lidar{0, 0, 0};
  std::array<double, 4> q_base_lidar{0, 0, 0, 1};  // xyzw
  int num_particles{100000};
  /** Ensemble size after a pose/TF seed (RMCL pose-init analogue). 0 = same as num_particles. */
  int tracking_particles{10000};
  int beam_samples{64};
  double localize_hz{10.0};
  /** Uniform init bounding box [xmin,ymin,zmin,xmax,ymax,zmax] meters. */
  std::array<double, 6> init_bb{-10, -10, 0, 10, 10, 2};
  /** Uniform init attitude [min, max] rad (ZYX / tf2 RPY). ±45° roll/pitch. */
  std::array<double, 2> init_roll{-0.7853981633974483, 0.7853981633974483};
  std::array<double, 2> init_pitch{-0.7853981633974483, 0.7853981633974483};
  std::array<double, 2> init_yaw{-3.14159, 3.14159};
  double still_trans_noise_m{0.05};
  double still_rp_noise_rad{0.05};   // roll & pitch
  double still_yaw_noise_rad{0.05};
  double dist_noise_gain{0.1};   // σ_trans += gain * |Δp|
  double rot_rp_noise_gain{0.2};
  double rot_yaw_noise_gain{0.2};
  double tracking_still_trans_noise_m{0.01};
  double tracking_still_rp_noise_rad{0.008726646259971648};
  double tracking_still_yaw_noise_rad{0.008726646259971648};
  double tracking_dist_noise_gain{0.02};
  double tracking_rot_rp_noise_gain{0.05};
  double tracking_rot_yaw_noise_gain{0.05};
  /**
   * Tracking motion prior: "odom" (TF delta), "twist" (mean velocity),
   * "still" (Δ=0, sample around last pose + process noise).
   */
  std::string tracking_motion{"odom"};
  double twist_lpf_alpha{0.3};   // 0..1, higher = snappier
  double dist_sigma_m{0.25};     // sensor model
  double max_ray_range_m{50.0};
  bool global_init_on_start{true};
  /** "auto" (Vulkan RT then Embree), "vulkan", or "embree". */
  std::string raycast_backend{"auto"};
  /** Tracking after pose seed: "pf" (particles) or "micp" (MICP-L P2L). */
  std::string tracking_backend{"micp"};
  int micp_iterations{5};
  int micp_samples{1024};
  double micp_max_dist_m{0.5};
  double micp_adaptive_max_dist_min_m{0.05};
  /**
   * Which micp_samples points the GN uses: "random" (uniform from the cloud) or "stable" (geometrically stable
   * sampling, Gelfand et al. 3DIM 2003: ray-cast a pool of micp_pool points once at the predicted pose, then pick
   * greedily so every eigen-direction of the 6x6 point-to-plane covariance gets constrained: walls vs ground balanced).
   */
  std::string micp_sampling{"random"};
  int micp_pool{4096};
  /** Rotation scale (m) for stable sampling and the Hessian report; <= 0: mean lever arm of the pool / inliers. */
  double micp_stable_length_m{0.0};

  /** Particle filter math: "mesh" (ConstantTwistMeshPfBackend) or "mushr" (MushrPfGeneralBackend). */
  std::string pf_model{"mesh"};
  MushrPfParams mushr{};
};

/**
 * Map-relative localizer. Tracking motion is odom delta, constant-twist,
 * or still (Δ=0 around last pose), see MeshLocalizerConfig::tracking_motion.
 */
class MeshLocalizerBackend
{
public:
  virtual ~MeshLocalizerBackend() = default;

  virtual void configure(const MeshLocalizerConfig & config) = 0;

  /** Spread particles uniformly over init_bb (kidnapped / cold start). */
  virtual void global_init() = 0;

  /**
   * Gaussian scatter around a map←base pose (xyzw). Used to seed from an
   * existing TF (e.g. map←odom ∘ odom←base) without touching init_bb.
   */
  virtual void seed_from_pose(
    const std::array<double, 3> & translation,
    const std::array<double, 4> & rotation_xyzw,
    double trans_std_m,
    double rot_std_rad) = 0;

  /** Stop filtering until the next seed / global_init (ArUco hunt wait). */
  virtual void reset() = 0;

  /**
   * One filter step on a lidar cloud in the sensor frame.
   * Returns nullopt if not yet localized / map missing.
   */
  virtual std::optional<PoseMap> localize(
    const LidarFrame & cloud, const OdomDelta & odom = {}) = 0;
};


}  // namespace composite_sensing
