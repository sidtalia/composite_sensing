#include "composite_sensing/mushr_pf_general_backend.hpp"

#include <thread>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace composite_sensing
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kMinPosVar = 0.05 * 0.05;  // same output floors as ConstantTwistMeshPfBackend
constexpr double kMinRotVar = (1.0 * kPi / 180.0) * (1.0 * kPi / 180.0);

Eigen::Quaterniond q_xyzw(double qx, double qy, double qz, double qw)
{
  Eigen::Quaterniond q(qw, qx, qy, qz);
  if (q.norm() < 1e-12) {
    return Eigen::Quaterniond::Identity();
  }
  return q.normalized();
}

Eigen::Quaterniond rot_z(double a)
{
  return Eigen::Quaterniond(Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()));
}

Eigen::Quaterniond rotvec_to_quat(const Eigen::Vector3d & r)
{
  const double a = r.norm();
  if (a < 1e-12) {
    return Eigen::Quaterniond::Identity();
  }
  return Eigen::Quaterniond(Eigen::AngleAxisd(a, r / a));
}

Eigen::Vector3d quat_to_rotvec(Eigen::Quaterniond q)
{
  q.normalize();
  if (q.w() < 0.0) {
    q.coeffs() = -q.coeffs();
  }
  const Eigen::AngleAxisd aa(q);
  return aa.axis() * aa.angle();
}

double log_sum_exp(const std::vector<double> & v)
{
  double m = -std::numeric_limits<double>::infinity();
  for (double x : v) {
    m = std::max(m, x);
  }
  if (!std::isfinite(m)) {
    return m;
  }
  double s = 0.0;
  for (double x : v) {
    s += std::exp(x - m);
  }
  return m + std::log(s);
}

}  // namespace

MushrPfGeneralBackend::MushrPfGeneralBackend() = default;
MushrPfGeneralBackend::~MushrPfGeneralBackend() = default;

void MushrPfGeneralBackend::build_table()
{
  // mushr_pf SensorModel.precompute_sensor_model(): element (r, d) = p(observed r | expected d), in range bins.
  max_px_ = std::max(1, static_cast<int>(cfg_.max_ray_range_m / cfg_.mushr.range_res_m));
  bins_ = max_px_ + 1;
  const double var = cfg_.mushr.sigma_hit_px * cfg_.mushr.sigma_hit_px;
  const double p_rand = 1.0 / static_cast<double>(max_px_);
  log_table_.assign(static_cast<size_t>(bins_) * static_cast<size_t>(bins_), 0.0);
  std::vector<double> col(static_cast<size_t>(bins_));
  for (int d = 0; d < bins_; ++d) {
    double sum = 0.0;
    for (int r = 0; r < bins_; ++r) {
      const double z_obs = r;
      const double z = d;
      const double p_hit = std::exp(-((z_obs - z) * (z_obs - z)) / (2.0 * var)) / std::sqrt(2.0 * kPi * var);
      const double p_short = z_obs < z ? 2.0 * (z - z_obs) / (z + 1e-12) / (z + 1e-12) : 0.0;
      const double p_max = r == max_px_ ? 1.0 : 0.0;
      const double p = cfg_.mushr.z_hit * p_hit + cfg_.mushr.z_short * p_short + cfg_.mushr.z_max * p_max +
        cfg_.mushr.z_rand * p_rand;
      col[static_cast<size_t>(r)] = p;
      sum += p;
    }
    for (int r = 0; r < bins_; ++r) {  // table /= table.sum(axis=0)
      log_table_[static_cast<size_t>(r) * static_cast<size_t>(bins_) + static_cast<size_t>(d)] =
        std::log(std::max(col[static_cast<size_t>(r)] / sum, 1e-300));
    }
  }
  log_table_f_.assign(log_table_.begin(), log_table_.end());
  ++table_id_;
}

void MushrPfGeneralBackend::configure(const MeshLocalizerConfig & config)
{
  std::lock_guard<std::mutex> lock(mu_);
  cfg_ = config;
  if (cfg_.map_file.empty()) {
    throw std::runtime_error("MushrPfGeneralBackend: map_file required");
  }
  if (cfg_.mushr.range_res_m <= 0.0 || cfg_.max_ray_range_m <= 0.0) {
    throw std::runtime_error("MushrPfGeneralBackend: mushr_range_res_m and max_ray_range_m must be > 0");
  }
  map_ = create_mesh_raycaster(cfg_.map_file, cfg_.raycast_backend, &raycast_backend_used_);
  build_table();
  permissible_.clear();
  regions_.clear();
  initialized_ = false;
  tracking_ = false;
  region_ = -1;
  conf_update_ = false;
  conf_hist_.clear();
  last_stamp_ns_ = 0;
}

void MushrPfGeneralBackend::compute_permissible()
{
  // mushr: permissible = free cells of the occupancy map. Here: down-cast a grid over init_bb; a cell is drivable
  // where the first surface below init_bb's top faces up within mushr_init_max_slope_deg. Row-major (y outer, x inner)
  // like np.where on the map.
  permissible_.clear();
  const auto & bb = cfg_.init_bb;
  const double g = std::max(1e-3, cfg_.mushr.init_grid_m);
  const size_t nx = static_cast<size_t>(std::floor((bb[3] - bb[0]) / g)) + 1;
  const size_t ny = static_cast<size_t>(std::floor((bb[4] - bb[1]) / g)) + 1;
  const float ztop = static_cast<float>(bb[5]);
  const float depth = static_cast<float>(bb[5] - bb[2]);
  const double min_nz = std::cos(cfg_.mushr.init_max_slope_deg * kPi / 180.0);
  // init_all_levels: each column is cast again from just below its last hit (up to kMaxLevels surfaces), so every
  // floor of a building gets cells, not only the roof. The first surface keeps the old rule; a lower one also needs
  // init_clearance_m of free space up to the surface above it. Hit normals face the ray, so a slab underside also
  // looks up-facing: the clearance rejects it (the space above it is the slab).
  constexpr int kMaxLevels = 32;
  constexpr float kStep = 0.02f;
  const size_t chunk = 1u << 18;
  const size_t total = nx * ny;
  std::vector<Ray> rays;
  std::vector<HitPlane> hits;
  std::vector<float> z_above;  // z of the last surface hit in each active column
  size_t below = 0;
  rays.reserve(chunk);
  for (size_t done = 0; done < total; done += chunk) {
    const size_t n0 = std::min(chunk, total - done);
    rays.resize(n0);
    z_above.assign(n0, ztop);
    for (size_t k = 0; k < n0; ++k) {
      const size_t i = done + k;
      Ray & r = rays[k];
      r.ox = static_cast<float>(bb[0] + g * static_cast<double>(i % nx));
      r.oy = static_cast<float>(bb[1] + g * static_cast<double>(i / nx));
      r.oz = ztop;
      r.tmin = 0.0f;
      r.dx = 0.0f;
      r.dy = 0.0f;
      r.dz = -1.0f;
      r.tmax = depth;
    }
    for (int level = 0; level < kMaxLevels && !rays.empty(); ++level) {
      const size_t n = rays.size();
      hits.resize(n);
      map_->batchIntersectPlane(rays.data(), hits.data(), n);
      size_t m = 0;
      for (size_t k = 0; k < n; ++k) {
        const HitPlane & h = hits[k];
        if (!h.hit) {
          continue;
        }
        const float zh = rays[k].oz - h.t;
        const bool clear = level == 0 || (z_above[k] - zh) >= static_cast<float>(cfg_.mushr.init_clearance_m);
        if (h.nz >= min_nz && clear) {
          const Eigen::Vector3d nrm(h.nx, h.ny, h.nz);
          Cell c;
          c.p = Eigen::Vector3d(rays[k].ox, rays[k].oy, zh) + cfg_.mushr.base_height_m * nrm;
          c.tilt = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), nrm);
          permissible_.push_back(c);
          below += level > 0;
        }
        const float left = rays[k].tmax - h.t - kStep;
        if (!cfg_.mushr.init_all_levels || left <= 0.0f) {
          continue;
        }
        rays[m] = rays[k];
        rays[m].oz = zh - kStep;
        rays[m].tmax = left;
        z_above[m] = zh;
        ++m;
      }
      rays.resize(m);
      z_above.resize(m);
    }
  }
  if (below > 0) {
    std::fprintf(stderr, "[mesh_pf] mushr PF: %zu of the drivable cells lie below another surface\n", below);
  }
  std::fprintf(
    stderr, "[mesh_pf] mushr PF: %zu drivable cells of %zu (grid %.2f m, init_bb)\n",
    permissible_.size(), total, g);
}

void MushrPfGeneralBackend::place_on_cells(const std::vector<Cell> & cells, size_t n)
{
  // mushr initialize_global() / set_particles(): every k-th permissible cell, angle_step headings at i * 2pi / H.
  n = std::max<size_t>(1, n);
  particles_.assign(n, {});
  const double w = 1.0 / static_cast<double>(n);
  if (cells.empty()) {
    for (auto & p : particles_) {
      p.weight = w;
    }
    return;
  }
  const size_t H = static_cast<size_t>(std::max(1, cfg_.mushr.init_headings));
  const size_t m = (n + H - 1) / H;  // positions per heading
  const size_t len = cells.size();
  const size_t step = H * (len / n);  // permissible_step = angle_step * int(len / N)
  for (size_t i = 0; i < n; ++i) {
    const size_t h = i / m;
    const size_t j = i % m;
    const size_t idx = step > 0 ? std::min(len - 1, j * step) : (j * len / m) % len;
    const Cell & c = cells[idx];
    Particle & p = particles_[i];
    p.p = c.p;
    p.q = (c.tilt * rot_z(static_cast<double>(h % H) * 2.0 * kPi / static_cast<double>(H))).normalized();
    p.weight = w;
    p.logw = 0.0;
  }
}

void MushrPfGeneralBackend::global_init()
{
  std::lock_guard<std::mutex> lock(mu_);
  if (permissible_.empty()) {
    compute_permissible();
  }
  place_on_cells(permissible_, static_cast<size_t>(std::max(1, cfg_.num_particles)));
  initialized_ = true;
  anneal_t_s_ = 0.0;
  tracking_ = false;
  region_ = -1;
  conf_update_ = cfg_.mushr.kidnap_detect;
  conf_hist_.clear();
  last_stamp_ns_ = 0;
  if (cfg_.mushr.global_regional) {
    start_regional();  // mushr global_localization(): region by region, the best of each kept
  }
}

void MushrPfGeneralBackend::seed_from_pose(
  const std::array<double, 3> & translation,
  const std::array<double, 4> & rotation_xyzw,
  double trans_std_m,
  double rot_std_rad)
{
  std::lock_guard<std::mutex> lock(mu_);
  const int n = cfg_.tracking_particles > 0 ? cfg_.tracking_particles : std::max(1, cfg_.num_particles);
  particles_.assign(static_cast<size_t>(n), {});
  std::normal_distribution<double> nt(0.0, std::max(1e-6, trans_std_m));
  std::normal_distribution<double> nr(0.0, std::max(1e-6, rot_std_rad));
  const Eigen::Quaterniond q0 = q_xyzw(rotation_xyzw[0], rotation_xyzw[1], rotation_xyzw[2], rotation_xyzw[3]);
  const double w = 1.0 / static_cast<double>(n);
  for (auto & p : particles_) {
    p.p = Eigen::Vector3d(translation[0] + nt(rng_), translation[1] + nt(rng_), translation[2] + nt(rng_));
    p.q = (rotvec_to_quat(Eigen::Vector3d(nr(rng_), nr(rng_), nr(rng_))) * q0).normalized();
    p.weight = w;
    p.logw = 0.0;
  }
  initialized_ = true;
  anneal_t_s_ = 0.0;
  tracking_ = true;
  region_ = -1;
  conf_update_ = cfg_.mushr.kidnap_detect;
  conf_hist_.clear();
  last_stamp_ns_ = 0;
}

void MushrPfGeneralBackend::reset()
{
  std::lock_guard<std::mutex> lock(mu_);
  initialized_ = false;
  tracking_ = false;
  region_ = -1;
  conf_hist_.clear();
  last_stamp_ns_ = 0;
}

MushrPfGeneralBackend::FixNoise MushrPfGeneralBackend::fix_noise() const
{
  const auto & m = cfg_.mushr;
  if (m.anneal_tau_s <= 0.0) {
    return {m.xy_fix_noise, m.theta_fix_noise, m.z_fix_noise, m.rp_fix_noise};
  }
  const double a = std::exp(-anneal_t_s_ / m.anneal_tau_s);  // 1 at (re)init -> 0
  auto mix = [a](double init, double trk) {
      return (init > 0.0 && trk > 0.0) ? trk * std::pow(init / trk, a) : trk + (init - trk) * a;
    };
  return {mix(m.init_xy_fix_noise, m.xy_fix_noise), mix(m.init_theta_fix_noise, m.theta_fix_noise),
    mix(m.init_z_fix_noise, m.z_fix_noise), mix(m.init_rp_fix_noise, m.rp_fix_noise)};
}

void MushrPfGeneralBackend::motion_update(
  double dt, const OdomDelta & odom, const FixNoise & fn, std::vector<Particle> & ps)
{
  // mushr KinematicMotionModel.apply_motion_model() once per odom message, with the car model replaced by the odom
  // step: body twist + white noise (6-DoF), then fixed x/y/z (map frame), yaw about map z, roll/pitch (body).
  std::vector<OdomStep> steps;
  if (odom.valid && !odom.steps.empty()) {
    steps = odom.steps;
  } else {
    // No odom steps (no queue in the caller, or no odom): split the delta (or no motion) evenly at odom_hz.
    if (dt <= 0.0 || dt > 1.0) {
      dt = 1.0 / std::max(1.0, cfg_.localize_hz);
    }
    const int k = std::max(1, static_cast<int>(std::lround(dt * cfg_.mushr.odom_hz)));
    OdomStep s;
    s.dt = dt / static_cast<double>(k);
    if (odom.valid) {
      const Eigen::Quaterniond dq = q_xyzw(
        odom.rotation_xyzw[0], odom.rotation_xyzw[1], odom.rotation_xyzw[2], odom.rotation_xyzw[3]);
      const Eigen::Quaterniond dq_s = Eigen::Quaterniond::Identity().slerp(1.0 / static_cast<double>(k), dq).normalized();
      // k equal screw steps compose to the delta: t_s solves sum_j R_s^j t_s = t.
      Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
      Eigen::Matrix3d Rj = Eigen::Matrix3d::Identity();
      for (int j = 0; j < k; ++j) {
        sum += Rj;
        Rj = Rj * dq_s.toRotationMatrix();
      }
      const Eigen::Vector3d t_s =
        sum.colPivHouseholderQr().solve(Eigen::Vector3d(odom.translation[0], odom.translation[1], odom.translation[2]));
      s.translation = {t_s.x(), t_s.y(), t_s.z()};
      s.rotation_xyzw = {dq_s.x(), dq_s.y(), dq_s.z(), dq_s.w()};
    }
    steps.assign(static_cast<size_t>(k), s);
  }

  // Twist per step once, then the particles in kChunks fixed chunks, each with its own RNG stream.
  struct Tw {double h; Eigen::Vector3d v, w;};
  std::vector<Tw> tw;
  tw.reserve(steps.size());
  for (const auto & st : steps) {
    const double h = std::max(st.dt, 1e-6);
    const Eigen::Quaterniond dq = q_xyzw(st.rotation_xyzw[0], st.rotation_xyzw[1], st.rotation_xyzw[2], st.rotation_xyzw[3]);
    const Eigen::AngleAxisd aa(dq);
    tw.push_back({h, Eigen::Vector3d(st.translation[0], st.translation[1], st.translation[2]) / h,
        aa.axis() * aa.angle() / h});
  }
  constexpr size_t kChunks = 64;
  std::array<uint64_t, kChunks> seeds{};
  for (auto & sd : seeds) {
    sd = (static_cast<uint64_t>(rng_()) << 32) ^ static_cast<uint64_t>(rng_());
  }
  const double sv = cfg_.mushr.twist_v_noise;
  const double sw = cfg_.mushr.twist_w_noise;
  auto run_chunk = [&](size_t c) {
      std::mt19937_64 rng(seeds[c]);
      std::normal_distribution<double> n01(0.0, 1.0);
      const size_t a = ps.size() * c / kChunks, b = ps.size() * (c + 1) / kChunks;
      for (size_t i = a; i < b; ++i) {
        auto & p = ps[i];
        for (const auto & t : tw) {
          const Eigen::Vector3d vn = t.v + sv * Eigen::Vector3d(n01(rng), n01(rng), n01(rng));
          const Eigen::Vector3d wn = t.w + sw * Eigen::Vector3d(n01(rng), n01(rng), n01(rng));
          p.p += p.q * (vn * t.h);
          p.q = p.q * rotvec_to_quat(wn * t.h);
          p.p.x() += fn.xy * n01(rng);
          p.p.y() += fn.xy * n01(rng);
          p.p.z() += fn.z * n01(rng);
          const Eigen::Vector3d rp(fn.rp * n01(rng), fn.rp * n01(rng), 0.0);
          p.q = (rot_z(fn.theta * n01(rng)) * p.q * rotvec_to_quat(rp)).normalized();
        }
      }
    };
  const size_t nt = std::min<size_t>(kChunks, std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  th.reserve(nt);
  for (size_t t = 0; t < nt; ++t) {
    th.emplace_back([&, t] {
        for (size_t c = t; c < kChunks; c += nt) {
          run_chunk(c);
        }
      });
  }
  for (auto & x : th) {
    x.join();
  }
}

size_t MushrPfGeneralBackend::select_beams(const LidarFrame & cloud)
{
  // mushr lidar_cb with exclude_max_range_rays: keep 0.01 < r < max range, then ray_count evenly spaced rays.
  const size_t want = static_cast<size_t>(std::max(1, cfg_.beam_samples));
  const double rmax = cfg_.max_ray_range_m;
  std::vector<size_t> valid;
  valid.reserve(cloud.points.size());
  for (size_t i = 0; i < cloud.points.size(); ++i) {
    const auto & pt = cloud.points[i];
    const double r = std::sqrt(double(pt.x) * pt.x + double(pt.y) * pt.y + double(pt.z) * pt.z);
    if (std::isfinite(r) && r > 0.01 && r < rmax) {
      valid.push_back(i);
    }
  }
  std::vector<size_t> pick;
  if (valid.empty()) {
    beam_dir_base_.clear();
    beam_r_bin_.clear();
    return 0;
  }
  if (cfg_.mushr.beam_select == "random") {
    std::uniform_int_distribution<size_t> u(0, valid.size() - 1);
    for (size_t i = 0; i < want; ++i) {
      pick.push_back(valid[u(rng_)]);
    }
  } else {
    // 3-D "every k-th ray": azimuth x elevation cells sized for `want` cells over the cloud's elevation span; the
    // first return in each occupied cell, then evenly spaced cells if there are more than `want`.
    double el_lo = 1e9, el_hi = -1e9;
    std::vector<double> az(valid.size()), el(valid.size());
    for (size_t j = 0; j < valid.size(); ++j) {
      const auto & pt = cloud.points[valid[j]];
      az[j] = std::atan2(pt.y, pt.x);
      el[j] = std::atan2(pt.z, std::hypot(pt.x, pt.y));
      el_lo = std::min(el_lo, el[j]);
      el_hi = std::max(el_hi, el[j]);
    }
    const double el_span = std::max(1e-3, el_hi - el_lo);
    // The returns do not fill the az x el box evenly (sky, near-vertical gaps), so a grid of `want` cells leaves
    // cells empty. Refine (x1.5 cells per pass) until at least `want` cells are occupied, then pick evenly below.
    std::vector<size_t> occ;
    std::vector<long> first;
    for (double cells = static_cast<double>(want); ; cells *= 1.5) {
      const size_t n_el = std::max<size_t>(
        1, static_cast<size_t>(std::lround(std::sqrt(cells * el_span / (2.0 * kPi)))));
      const size_t n_az = std::max<size_t>(1, static_cast<size_t>(std::ceil(cells / static_cast<double>(n_el))));
      first.assign(n_el * n_az, -1);
      for (size_t j = 0; j < valid.size(); ++j) {
        size_t ie = static_cast<size_t>((el[j] - el_lo) / el_span * static_cast<double>(n_el));
        size_t ia = static_cast<size_t>((az[j] + kPi) / (2.0 * kPi) * static_cast<double>(n_az));
        ie = std::min(ie, n_el - 1);
        ia = std::min(ia, n_az - 1);
        long & f = first[ie * n_az + ia];
        if (f < 0) {
          f = static_cast<long>(valid[j]);
        }
      }
      occ.clear();
      for (long f : first) {
        if (f >= 0) {
          occ.push_back(static_cast<size_t>(f));
        }
      }
      if (occ.size() >= want || occ.size() >= valid.size() || cells > 64.0 * static_cast<double>(want)) {
        break;
      }
    }
    if (occ.size() > want) {
      const double step = static_cast<double>(occ.size()) / static_cast<double>(want);
      for (size_t i = 0; i < want; ++i) {
        pick.push_back(occ[static_cast<size_t>(static_cast<double>(i) * step)]);
      }
    } else {
      pick = occ;
    }
  }

  const Eigen::Quaternionf q_bl = q_xyzw(
    cfg_.q_base_lidar[0], cfg_.q_base_lidar[1], cfg_.q_base_lidar[2], cfg_.q_base_lidar[3]).cast<float>();
  beam_dir_base_.resize(pick.size());
  beam_r_bin_.resize(pick.size());
  for (size_t s = 0; s < pick.size(); ++s) {
    const auto & pt = cloud.points[pick[s]];
    const Eigen::Vector3f v(pt.x, pt.y, pt.z);
    const float r = v.norm();
    beam_dir_base_[s] = q_bl * (v / r);
    beam_r_bin_[s] = std::clamp(static_cast<int>(r / cfg_.mushr.range_res_m), 0, max_px_);
  }
  return pick.size();
}

void MushrPfGeneralBackend::sensor_update(const LidarFrame & cloud)
{
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  const auto t_fill0 = Clock::now();
  const size_t n_samp = select_beams(cloud);
  last_beams_ = n_samp;
  // mushr: prod(p)^0.2 over ~60 rays. squash_ref_beams > 0 keeps that total sharpness at any beam count.
  squash_eff_ = cfg_.mushr.squash_ref_beams > 0 && n_samp > 0
    ? cfg_.mushr.squash * cfg_.mushr.squash_ref_beams / static_cast<double>(n_samp)
    : cfg_.mushr.squash;
  if (n_samp == 0) {
    return;
  }
  const size_t n_part = particles_.size();
  const size_t n_rays = n_part * n_samp;
  const Eigen::Vector3d t_bl(cfg_.t_base_lidar[0], cfg_.t_base_lidar[1], cfg_.t_base_lidar[2]);
  const float tmax = static_cast<float>(cfg_.max_ray_range_m);
  const double inv_res = 1.0 / cfg_.mushr.range_res_m;
  std::vector<double> lw(n_part);

  // CPU reference: build all rays, cast, then sum table lookups per particle.
  const auto cpu_raw = [&](std::vector<double> & raw, Clock::time_point & t_cast0, Clock::time_point & t_cast1) {
    if (rays_.size() < n_rays) {
      rays_.resize(n_rays);
      hits_.resize(n_rays);
    }
    size_t k = 0;
    for (const auto & p : particles_) {
      const Eigen::Matrix3f R = p.q.toRotationMatrix().cast<float>();
      const Eigen::Vector3d o = p.q * t_bl + p.p;
      for (size_t s = 0; s < n_samp; ++s, ++k) {
        const Eigen::Vector3f d = R * beam_dir_base_[s];
        Ray & ray = rays_[k];
        ray.ox = static_cast<float>(o.x());
        ray.oy = static_cast<float>(o.y());
        ray.oz = static_cast<float>(o.z());
        ray.tmin = 0.0f;
        ray.dx = d.x();
        ray.dy = d.y();
        ray.dz = d.z();
        ray.tmax = tmax;
      }
    }
    t_cast0 = Clock::now();
    map_->batchIntersect(rays_.data(), hits_.data(), n_rays);
    t_cast1 = Clock::now();
    // range_libc eval_sensor_model: weight = prod table[r][d] (overwrites), then np.power(weights, INV_SQUASH_FACTOR).
    raw.assign(n_part, 0.0);
    k = 0;
    for (size_t i = 0; i < n_part; ++i) {
      double acc = 0.0;
      for (size_t s = 0; s < n_samp; ++s, ++k) {
        const int d = hits_[k].hit
          ? std::clamp(static_cast<int>(static_cast<double>(hits_[k].t) * inv_res), 0, max_px_)
          : max_px_;
        acc += log_table_[static_cast<size_t>(beam_r_bin_[s]) * static_cast<size_t>(bins_) + static_cast<size_t>(d)];
      }
      raw[i] = acc;
    }
  };

  Clock::time_point t_cast0, t_cast1;
  std::vector<double> raw;
  if (cfg_.mushr.gpu_fused && map_->hasParticleLogWeights()) {
    // One GPU pass: n_part workgroups x beams. Upload poses + beams, get n_part sums back.
    pf_poses_.resize(n_part);
    for (size_t i = 0; i < n_part; ++i) {
      const auto & p = particles_[i];
      const Eigen::Matrix3f R = p.q.toRotationMatrix().cast<float>();
      const Eigen::Vector3d o = p.q * t_bl + p.p;
      float * r = pf_poses_[i].r;
      for (int row = 0; row < 3; ++row) {
        r[4 * row + 0] = R(row, 0);
        r[4 * row + 1] = R(row, 1);
        r[4 * row + 2] = R(row, 2);
        r[4 * row + 3] = static_cast<float>(o[row]);
      }
    }
    pf_beams_.resize(n_samp);
    for (size_t s = 0; s < n_samp; ++s) {
      pf_beams_[s] = {beam_dir_base_[s].x(), beam_dir_base_[s].y(), beam_dir_base_[s].z(),
        static_cast<uint32_t>(beam_r_bin_[s])};
    }
    PfWeightJob job;
    job.poses = pf_poses_.data();
    job.n_particles = n_part;
    job.beams = pf_beams_.data();
    job.n_beams = n_samp;
    job.table = log_table_f_.data();
    job.bins = static_cast<uint32_t>(bins_);
    job.table_id = table_id_;
    job.max_px = max_px_;
    job.inv_res = static_cast<float>(inv_res);
    job.tmax = tmax;
    pf_out_.resize(n_part);
    t_cast0 = Clock::now();
    map_->particleLogWeights(job, pf_out_.data());
    t_cast1 = Clock::now();
    raw.assign(pf_out_.begin(), pf_out_.end());
    if (cfg_.mushr.gpu_fused_check) {
      std::vector<double> ref;
      Clock::time_point a, b;
      cpu_raw(ref, a, b);
      double max_d = 0.0, sum_d = 0.0;
      size_t n_big = 0;
      for (size_t i = 0; i < n_part; ++i) {
        const double e = std::abs(raw[i] - ref[i]);
        max_d = std::max(max_d, e);
        sum_d += e;
        n_big += e > 1e-2 ? 1 : 0;
      }
      std::fprintf(stderr, "[mushr] fused check: particles=%zu beams=%zu max|d|=%.4g mean|d|=%.4g n(>0.01)=%zu\n",
        n_part, n_samp, max_d, sum_d / static_cast<double>(n_part), n_big);
    }
  } else {
    cpu_raw(raw, t_cast0, t_cast1);
  }
  for (size_t i = 0; i < n_part; ++i) {
    lw[i] = squash_eff_ * raw[i];
    particles_[i].logw = lw[i];
  }
  const double lse = log_sum_exp(lw);
  last_log_conf_ = lse - std::log(static_cast<double>(n_part));  // log mean(weights) before normalising
  last_log_conf_per_beam_ = last_log_conf_ / (squash_eff_ * static_cast<double>(n_samp));
  for (size_t i = 0; i < n_part; ++i) {
    particles_[i].weight = std::exp(lw[i] - lse);
  }
  last_timing_.fill_ms = ms(t_fill0, t_cast0);
  last_timing_.raycast_ms = ms(t_cast0, t_cast1);
  last_timing_.weight_ms = ms(t_cast1, Clock::now());
  last_timing_.n_rays = n_rays;
  last_timing_.n_beams = n_samp;
  last_timing_.log_conf_per_beam = last_log_conf_per_beam_;
}

void MushrPfGeneralBackend::resample()
{
  // mushr ReSampler.resample_low_variance(), every scan.
  const size_t M = particles_.size();
  std::vector<double> cdf(M);
  double c = 0.0;
  for (size_t i = 0; i < M; ++i) {
    c += particles_[i].weight;
    cdf[i] = c;
  }
  if (std::abs(c - 1.0) > 1e-6) {  // mushr: "resolve issue of 0 weights": uniform, no resample
    for (auto & p : particles_) {
      p.weight = 1.0 / static_cast<double>(M);
    }
    return;
  }
  const double avg = 1.0 / static_cast<double>(M);
  std::uniform_real_distribution<double> ur(0.0, avg);
  const double r = ur(rng_);
  std::vector<Particle> next(M);
  size_t cnt = 0;
  for (size_t idx = 0; idx < M; ++idx) {
    const double bin = static_cast<double>(idx) * avg + r;
    while (cnt + 1 < M && bin >= cdf[cnt]) {
      ++cnt;
    }
    next[idx] = particles_[cnt];
    next[idx].weight = avg;
  }
  particles_.swap(next);
}

PoseMap MushrPfGeneralBackend::mean_pose() const
{
  // Output as ConstantTwistMeshPfBackend: weighted mean, quaternion eigen-average, 6x6 covariance with floors.
  PoseMap out;
  if (particles_.empty()) {
    return out;
  }
  Eigen::Vector3d m(0, 0, 0);
  Eigen::Matrix4d A = Eigen::Matrix4d::Zero();
  const Eigen::Quaterniond qref = particles_[0].q;
  for (const auto & p : particles_) {
    m += p.weight * p.p;
    Eigen::Vector4d q(p.q.w(), p.q.x(), p.q.y(), p.q.z());
    if (q.dot(Eigen::Vector4d(qref.w(), qref.x(), qref.y(), qref.z())) < 0.0) {
      q = -q;
    }
    A.noalias() += p.weight * (q * q.transpose());
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> es(A);
  Eigen::Vector4d qm = es.eigenvectors().col(3);
  if (qm(0) < 0.0) {
    qm = -qm;
  }
  qm.normalize();
  const Eigen::Quaterniond qmean(qm(0), qm(1), qm(2), qm(3));
  out.translation = {m.x(), m.y(), m.z()};
  out.rotation = {qm(1), qm(2), qm(3), qm(0)};
  Eigen::Matrix<double, 6, 6> S = Eigen::Matrix<double, 6, 6>::Zero();
  for (const auto & p : particles_) {
    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = p.p - m;
    Eigen::Quaterniond qi = p.q;
    if (qi.dot(qmean) < 0.0) {
      qi.coeffs() = -qi.coeffs();
    }
    xi.tail<3>() = quat_to_rotvec((qi * qmean.conjugate()).normalized());
    S.noalias() += p.weight * (xi * xi.transpose());
  }
  for (int i = 0; i < 3; ++i) {
    S(i, i) = std::max(S(i, i), kMinPosVar);
    S(i + 3, i + 3) = std::max(S(i + 3, i + 3), kMinRotVar);
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      out.covariance[static_cast<size_t>(i) * 6u + static_cast<size_t>(j)] = S(i, j);
    }
  }
  out.position_stddev_m = std::sqrt(std::max(S(0, 0), S(1, 1)));
  out.valid = true;
  return out;
}

void MushrPfGeneralBackend::start_regional()
{
  // mushr global_localization(): permissible cells split into regions by y; each region gets all particles for
  // mushr_regional_rounds scans, the best N / regions are kept, then the survivors are concatenated.
  if (permissible_.empty()) {
    compute_permissible();
  }
  std::vector<Cell> sorted = permissible_;
  std::stable_sort(sorted.begin(), sorted.end(), [](const Cell & a, const Cell & b) { return a.p.y() < b.p.y(); });
  const size_t R = static_cast<size_t>(std::max(1, cfg_.mushr.regions));
  const size_t sz = std::max<size_t>(1, sorted.size() / R);
  regions_.assign(R, {});
  for (size_t i = 0; i < R; ++i) {
    const size_t a = std::min(sorted.size(), i * sz);
    const size_t b = std::min(sorted.size(), (i + 1) * sz);
    regions_[i].assign(sorted.begin() + static_cast<long>(a), sorted.begin() + static_cast<long>(b));
  }
  candidates_.clear();
  region_ = 0;
  region_round_ = 0;
  conf_update_ = false;  // sensor_model.reset_confidence()
  conf_hist_.clear();
  anneal_t_s_ = 0.0;
  tracking_ = false;
  place_on_cells(regions_[0], static_cast<size_t>(std::max(1, cfg_.num_particles)));
  std::fprintf(stderr, "[mesh_pf] mushr PF: regional global localization start (%zu regions)\n", R);
}

void MushrPfGeneralBackend::regional_step()
{
  if (++region_round_ < cfg_.mushr.regional_rounds) {
    resample();
    return;
  }
  // Keep the best N / R by this scan's weights (mushr argsorts the weights after resampling, where they are all
  // equal; the pre-resample weights are what it means to rank).
  const size_t N = particles_.size();
  const size_t keep = std::max<size_t>(1, N / regions_.size());
  std::vector<size_t> idx(N);
  for (size_t i = 0; i < N; ++i) {
    idx[i] = i;
  }
  std::partial_sort(idx.begin(), idx.begin() + static_cast<long>(std::min(keep, N)), idx.end(),
    [this](size_t a, size_t b) { return particles_[a].weight > particles_[b].weight; });
  for (size_t i = 0; i < std::min(keep, N); ++i) {
    candidates_.push_back(particles_[idx[i]]);
  }
  ++region_;
  region_round_ = 0;
  if (region_ < static_cast<int>(regions_.size())) {
    place_on_cells(regions_[static_cast<size_t>(region_)], static_cast<size_t>(std::max(1, cfg_.num_particles)));
    return;
  }
  particles_ = candidates_;
  for (auto & p : particles_) {
    p.weight = 1.0 / static_cast<double>(particles_.size());
  }
  region_ = -1;
  anneal_t_s_ = 0.0;  // the survivors start a fresh acquisition
  conf_update_ = cfg_.mushr.kidnap_detect;
  conf_hist_.clear();
  std::fprintf(stderr, "[mesh_pf] mushr PF: regional global localization done (%zu particles)\n", particles_.size());
}

std::optional<PoseMap> MushrPfGeneralBackend::localize(const LidarFrame & cloud, const OdomDelta & odom)
{
  std::lock_guard<std::mutex> lock(mu_);
  if (!map_ || !initialized_ || particles_.empty() || cloud.points.empty()) {
    return std::nullopt;
  }
  const auto t0 = std::chrono::steady_clock::now();
  double dt = 1.0 / std::max(1.0, cfg_.localize_hz);
  if (last_stamp_ns_ > 0 && cloud.timestamp_ns > last_stamp_ns_) {
    dt = static_cast<double>(cloud.timestamp_ns - last_stamp_ns_) * 1e-9;
  }
  last_stamp_ns_ = cloud.timestamp_ns;

  const FixNoise fn = fix_noise();
  anneal_t_s_ += dt;
  motion_update(dt, odom, fn, particles_);
  if (region_ >= 0 && !candidates_.empty()) {
    // Survivors of earlier regions move with the robot while the search goes on (mushr keeps them frozen; fine for
    // a parked car, stale for a moving one).
    motion_update(dt, odom, fn, candidates_);
  }
  const auto t1 = std::chrono::steady_clock::now();
  last_timing_.motion_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  sensor_update(cloud);
  const auto t2 = std::chrono::steady_clock::now();
  last_timing_.sensor_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  last_timing_.resample_ms = 0.0;
  if (last_beams_ == 0) {
    return std::nullopt;
  }
  if (region_ >= 0) {
    regional_step();
    last_timing_.relocalizing = region_ >= 0;
    last_timing_.localize_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return std::nullopt;
  }
  const PoseMap mean = mean_pose();
  resample();
  last_timing_.resample_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();

  if (conf_update_) {  // mushr: moving average (CONF_HISTORY_SIZE) of the mean weight; < 1e-20 -> kidnapped
    conf_hist_.push_back(last_log_conf_);
    while (static_cast<int>(conf_hist_.size()) > std::max(1, cfg_.mushr.conf_history)) {
      conf_hist_.pop_front();
    }
    if (static_cast<int>(conf_hist_.size()) == std::max(1, cfg_.mushr.conf_history)) {
      const std::vector<double> h(conf_hist_.begin(), conf_hist_.end());
      const double avg = log_sum_exp(h) - std::log(static_cast<double>(h.size()));
      if (avg / (squash_eff_ * static_cast<double>(last_beams_)) < cfg_.mushr.kidnap_log_conf_per_beam) {
        start_regional();
      }
    }
  }
  last_timing_.relocalizing = region_ >= 0;
  last_timing_.localize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return mean;
}

void MushrPfGeneralBackend::snapshot(size_t n, std::vector<float> & out) const
{
  std::lock_guard<std::mutex> lock(mu_);
  const size_t N = particles_.size();
  n = std::min(n, N);
  for (size_t i = 0; i < n; ++i) {
    const Particle & p = particles_[i * N / n];
    const Eigen::Vector3d x = p.q * Eigen::Vector3d::UnitX();
    out.push_back(static_cast<float>(p.p.x()));
    out.push_back(static_cast<float>(p.p.y()));
    out.push_back(static_cast<float>(p.p.z()));
    out.push_back(static_cast<float>(std::atan2(x.y(), x.x())));
  }
}

}  // namespace composite_sensing
