#pragma once

#include <array>
#include <string>
#include <vector>

#include "composite_sensing/lidar_device.hpp"

namespace composite_sensing
{

/**
 * MushrPfGeneralBackend: mushr_pf's math, 6-DoF, odom-driven. Defaults = the tested setup (bag 0830, def_pf).
 * Node parameters are the field names with a "mushr_" prefix.
 */
struct MushrPfParams
{
  /**
   * Motion: one step per odom message between two scans (mushr_pf: one per VESC message). Each step's 6-DoF body
   * twist gets white noise, then the fixed noises below are added. odom_hz only sets the number of zero-motion steps
   * when a scan has no odom steps (the first scan after a seed).
   */
  double odom_hz{200.0};
  double twist_v_noise{0.1};    // m/s, each body axis, per odom step
  double twist_w_noise{0.02};   // rad/s, each body axis, per odom step
  // Tracking fixed noises, per odom step (bag 0830 sweep, 2026-12-24; xy and twist_v 2026-12-29; mushr KM_X/Y 0.03, KM_THETA 0.1).
  double xy_fix_noise{0.01};     // m, map frame (0.001 tested 2026-12-24: drifts, false kidnap alarms)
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
  /** weight = prod(p)^(squash * squash_ref_beams / beams): mushr's prod(p)^0.2 over ~60 rays, at any beam count. */
  double squash{0.2};
  double squash_ref_beams{60.0};
  /** Global init: Halton samples of x, y and heading on the drivable cells (down-cast hits on up-facing faces in
   *  init_bb). The first scan weighs all of them, then init_particles go on for init_particles_s. */
  double init_grid_m{0.25};
  int init_samples{65536};
  int init_beams{256};         // for that first weighing
  int init_particles{4096};
  double init_particles_s{3.0};
  double base_height_m{0.42};   // base_link above the ground (Hound, dbxle_2_0.xml)
  double init_max_slope_deg{30.0};
  /** Global init looks at every surface down each column; one below another counts only with this much free space up
   *  to the surface above it (robot height; also rejects slab undersides, whose only "space above" is the slab). */
  double init_clearance_m{0.5};
  /** Kidnapped detection + regional global localization (in mushr_pf it only runs after a global localization). */
  bool kidnap_detect{true};  // false: once lost, stay lost until a new seed
  /** Mean fit of the last conf_history scans, log(mean squashed weight) / (squash * beams): lost below the first limit,
   *  found from the second on (a wrong pose often lies between them). */
  // Set on 18 runs: 3 drives of 2026-08-30, 2 meshes, right and wrong start poses (dora/README.md). Other maps may differ.
  double kidnap_log_conf_per_beam{-5.65};
  double found_log_conf_per_beam{-5.1};
  int conf_history{30};
  int regions{25};
  int regional_rounds{5};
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
  /** sqrt(max(var_x, var_y)); floor applied. */
  double position_stddev_m{0.5};
  bool valid{false};
};

/** One odom message: T_base(t−1)←base(t), motion in the previous body frame. */
struct OdomStep
{
  double dt{0.0};  // s
  std::array<double, 3> translation{0, 0, 0};       // in the body frame at the start of the step
  std::array<double, 4> rotation_xyzw{0, 0, 0, 1};
};

struct MeshLocalizerConfig
{
  std::string map_file;
  /** Extrinsic: lidar pose in base_link (xyz meters, xyzw). */
  std::array<double, 3> t_base_lidar{0, 0, 0};
  std::array<double, 4> q_base_lidar{0, 0, 0, 1};  // xyzw
  /** Particle count for global init, seeds and tracking. */
  int num_particles{1024};
  int beam_samples{1024};
  double localize_hz{10.0};
  /** Global init box [xmin,ymin,zmin,xmax,ymax,zmax] meters. */
  std::array<double, 6> init_bb{-20, -20, 0, 20, 20, 2};
  double max_ray_range_m{kLidarRangeMaxM};
  MushrPfParams mushr{};
};

}  // namespace composite_sensing
