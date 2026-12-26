#pragma once

#include <string>

#include "composite_sensing/mesh_localizer_backend.hpp"

namespace composite_sensing
{

/**
 * Read pf_model and the mushr_* parameters (defaults = the current values). Shared by the ROS and the dora node so
 * both declare the same set. d / i / s / b: (name, default) -> value for double / int / string / bool.
 */
template<class D, class I, class S, class B>
void read_mushr_pf_params(std::string & pf_model, MushrPfParams & m, D d, I i, S s, B b)
{
  pf_model = s("pf_model", pf_model);
  if (pf_model != "mesh" && pf_model != "mushr") {
    pf_model = "mesh";
  }
  m.odom_hz = d("mushr_odom_hz", m.odom_hz);
  m.twist_v_noise = d("mushr_twist_v_noise", m.twist_v_noise);
  m.twist_w_noise = d("mushr_twist_w_noise", m.twist_w_noise);
  m.xy_fix_noise = d("mushr_xy_fix_noise", m.xy_fix_noise);
  m.theta_fix_noise = d("mushr_theta_fix_noise", m.theta_fix_noise);
  m.z_fix_noise = d("mushr_z_fix_noise", m.z_fix_noise);
  m.rp_fix_noise = d("mushr_rp_fix_noise", m.rp_fix_noise);
  m.anneal_tau_s = d("mushr_anneal_tau_s", m.anneal_tau_s);
  m.init_xy_fix_noise = d("mushr_init_xy_fix_noise", m.init_xy_fix_noise);
  m.init_theta_fix_noise = d("mushr_init_theta_fix_noise", m.init_theta_fix_noise);
  m.init_z_fix_noise = d("mushr_init_z_fix_noise", m.init_z_fix_noise);
  m.init_rp_fix_noise = d("mushr_init_rp_fix_noise", m.init_rp_fix_noise);
  m.z_hit = d("mushr_z_hit", m.z_hit);
  m.z_short = d("mushr_z_short", m.z_short);
  m.z_max = d("mushr_z_max", m.z_max);
  m.z_rand = d("mushr_z_rand", m.z_rand);
  m.sigma_hit_px = d("mushr_sigma_hit_px", m.sigma_hit_px);
  m.range_res_m = d("mushr_range_res_m", m.range_res_m);
  m.squash = d("mushr_squash", m.squash);
  m.squash_ref_beams = d("mushr_squash_ref_beams", m.squash_ref_beams);
  m.beam_select = s("mushr_beam_select", m.beam_select);
  if (m.beam_select != "angular" && m.beam_select != "random") {
    m.beam_select = "angular";
  }
  m.init_grid_m = d("mushr_init_grid_m", m.init_grid_m);
  m.init_headings = i("mushr_init_headings", m.init_headings);
  m.base_height_m = d("mushr_base_height_m", m.base_height_m);
  m.init_max_slope_deg = d("mushr_init_max_slope_deg", m.init_max_slope_deg);
  m.init_all_levels = b("mushr_init_all_levels", m.init_all_levels);
  m.init_clearance_m = d("mushr_init_clearance_m", m.init_clearance_m);
  m.kidnap_detect = b("mushr_kidnap_detect", m.kidnap_detect);
  m.kidnap_log_conf_per_beam = d("mushr_kidnap_log_conf_per_beam", m.kidnap_log_conf_per_beam);
  m.conf_history = i("mushr_conf_history", m.conf_history);
  m.regions = i("mushr_regions", m.regions);
  m.regional_rounds = i("mushr_regional_rounds", m.regional_rounds);
  m.global_regional = b("mushr_global_regional", m.global_regional);
  m.gpu_fused = b("mushr_gpu_fused", m.gpu_fused);
  m.gpu_fused_check = b("mushr_gpu_fused_check", m.gpu_fused_check);
}

}  // namespace composite_sensing
