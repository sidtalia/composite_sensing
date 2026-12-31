#include "composite_sensing/fast_lio_odometry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <random>
#include <thread>

#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <so3_math.h>
#include "use-ikfom.hpp"
#include <ikd_Tree.h>

#ifdef _OPENMP
#include <omp.h>
#include "composite_sensing/timings.hpp"
#endif

namespace composite_sensing
{
namespace
{

constexpr double kG = 9.81;
constexpr double kAccClip = 39.0;  // m/s^2, the Livox accelerometer stops at 4 g
constexpr double kInitTime = 0.1;
constexpr int kMaxIniCount = 10;
constexpr int kNumMatch = 5;
constexpr float kLaserCov = 0.001f;
constexpr float kMoveThreshold = 1.5f;
constexpr int kPoseDof = 23;
constexpr double kKeyframeGapM = 1.0;
// A correction that moves every keyframe less than this waits: it is under the map's point noise.
constexpr double kMinShiftM = 0.02;
constexpr double kMinShiftRad = 1e-3;

using PointType = pcl::PointXYZINormal;
using PointCloud = pcl::PointCloud<PointType>;
using PointVector = std::vector<PointType, Eigen::aligned_allocator<PointType>>;

struct ImuSample
{
  double t{0};
  Eigen::Vector3d gyr{Eigen::Vector3d::Zero()};
  Eigen::Vector3d acc{Eigen::Vector3d::Zero()};
};

struct ImuPose
{
  double offset_time{0};
  Eigen::Vector3d acc{Eigen::Vector3d::Zero()};
  Eigen::Vector3d gyr{Eigen::Vector3d::Zero()};
  Eigen::Vector3d vel{Eigen::Vector3d::Zero()};
  Eigen::Vector3d pos{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d rot{Eigen::Matrix3d::Identity()};
};

bool time_list(const PointType & a, const PointType & b)
{
  return a.curvature < b.curvature;
}

template<typename T>
Eigen::Vector3d v3(const T & v)
{
  return Eigen::Vector3d(v(0), v(1), v(2));
}

float calc_dist(const PointType & a, const PointType & b)
{
  const float dx = a.x - b.x;
  const float dy = a.y - b.y;
  const float dz = a.z - b.z;
  return dx * dx + dy * dy + dz * dz;
}

template<typename T>
bool esti_plane(Eigen::Matrix<T, 4, 1> & pca, const PointVector & point, T threshold)
{
  Eigen::Matrix<T, kNumMatch, 3> A;
  Eigen::Matrix<T, kNumMatch, 1> b;
  A.setZero();
  b.setOnes();
  b *= -1.0f;
  for (int j = 0; j < kNumMatch; ++j) {
    A(j, 0) = point[j].x;
    A(j, 1) = point[j].y;
    A(j, 2) = point[j].z;
  }
  Eigen::Matrix<T, 3, 1> n = A.colPivHouseholderQr().solve(b);
  const T nn = n.norm();
  pca(0) = n(0) / nn;
  pca(1) = n(1) / nn;
  pca(2) = n(2) / nn;
  pca(3) = 1.0 / nn;
  for (int j = 0; j < kNumMatch; ++j) {
    if (std::fabs(pca(0) * point[j].x + pca(1) * point[j].y + pca(2) * point[j].z + pca(3)) >
      threshold)
    {
      return false;
    }
  }
  return true;
}

constexpr size_t kMaxPending = 20;    // scans, 2 s
constexpr size_t kMaxImuBuf = 2000;   // samples, 10 s

struct PendingScan
{
  double beg{0};
  double end{0};
  LidarFrame meta;
  PointCloud::Ptr cloud;
};

class ImuProcess
{
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit ImuProcess(const FastLioConfig & cfg)
  : Lidar_T_wrt_IMU(cfg.lidar_T_wrt_imu),
    Lidar_R_wrt_IMU(cfg.lidar_R_wrt_imu),
    cov_acc_scale(cfg.acc_cov, cfg.acc_cov, cfg.acc_cov),
    cov_gyr_scale(cfg.gyr_cov, cfg.gyr_cov, cfg.gyr_cov),
    cov_bias_gyr(cfg.b_gyr_cov, cfg.b_gyr_cov, cfg.b_gyr_cov),
    cov_bias_acc(cfg.b_acc_cov, cfg.b_acc_cov, cfg.b_acc_cov)
  {
    Q = process_noise_cov();
    cov_acc = Eigen::Vector3d(0.1, 0.1, 0.1);
    cov_gyr = Eigen::Vector3d(0.1, 0.1, 0.1);
  }

  bool initializing() const { return imu_need_init_; }

  void rotate_world(const Eigen::Matrix3d & R) { acc_s_last = R * acc_s_last; }

  // Of the last scan, for lio_pos_sigma().
  double clip_share{0};
  double max_imu_gap{0};
  double max_scan_gap{0};

  // false → scan consumed by init, no undistorted cloud.
  bool process(
    const std::vector<ImuSample> & imu,
    const PointCloud::Ptr & raw,
    double beg, double end,
    esekfom::esekf<state_ikfom, 12, input_ikfom> & kf,
    PointCloud & undistort)
  {
    if (imu.empty() || !raw) {
      return false;
    }
    if (imu_need_init_) {
      imu_init(imu, beg, kf);
      last_imu_ = imu.back();
      if (init_iter_num > kMaxIniCount) {
        cov_acc *= std::pow(kG / mean_acc.norm(), 2);
        imu_need_init_ = false;
        cov_acc = cov_acc_scale;
        cov_gyr = cov_gyr_scale;
      }
      return false;
    }
    undistort_pcl(imu, raw, beg, end, kf, undistort);
    return true;
  }

private:
  void imu_init(
    const std::vector<ImuSample> & imu, double beg,
    esekfom::esekf<state_ikfom, 12, input_ikfom> & kf)
  {
    if (b_first_frame_) {
      init_iter_num = 1;
      b_first_frame_ = false;
      mean_acc = imu.front().acc;
      mean_gyr = imu.front().gyr;
      first_lidar_time = beg;
    }
    for (const auto & s : imu) {
      mean_acc += (s.acc - mean_acc) / init_iter_num;
      mean_gyr += (s.gyr - mean_gyr) / init_iter_num;
      cov_acc = cov_acc * (init_iter_num - 1.0) / init_iter_num +
        (s.acc - mean_acc).cwiseProduct(s.acc - mean_acc) *
        (init_iter_num - 1.0) / (init_iter_num * init_iter_num);
      cov_gyr = cov_gyr * (init_iter_num - 1.0) / init_iter_num +
        (s.gyr - mean_gyr).cwiseProduct(s.gyr - mean_gyr) *
        (init_iter_num - 1.0) / (init_iter_num * init_iter_num);
      ++init_iter_num;
    }
    state_ikfom init_state = kf.get_x();
    init_state.grav = S2(-mean_acc / mean_acc.norm() * kG);
    init_state.bg = mean_gyr;
    init_state.offset_T_L_I = Lidar_T_wrt_IMU;
    init_state.offset_R_L_I = Lidar_R_wrt_IMU;
    kf.change_x(init_state);

    auto init_P = kf.get_P();
    init_P.setIdentity();
    init_P(6, 6) = init_P(7, 7) = init_P(8, 8) = 0.00001;
    init_P(9, 9) = init_P(10, 10) = init_P(11, 11) = 0.00001;
    init_P(15, 15) = init_P(16, 16) = init_P(17, 17) = 0.0001;
    init_P(18, 18) = init_P(19, 19) = init_P(20, 20) = 0.001;
    init_P(21, 21) = init_P(22, 22) = 0.00001;
    kf.change_P(init_P);
  }

  void undistort_pcl(
    const std::vector<ImuSample> & imu_in,
    const PointCloud::Ptr & raw,
    double beg, double end,
    esekfom::esekf<state_ikfom, 12, input_ikfom> & kf,
    PointCloud & pcl_out)
  {
    std::vector<ImuSample> imu = imu_in;
    imu.insert(imu.begin(), last_imu_);
    pcl_out = *raw;
    std::sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);

    state_ikfom imu_state = kf.get_x();
    std::vector<ImuPose> poses;
    ImuPose pose0;
    pose0.offset_time = 0.0;
    pose0.acc = acc_s_last;
    pose0.gyr = angvel_last;
    pose0.vel = v3(imu_state.vel);
    pose0.pos = v3(imu_state.pos);
    pose0.rot = imu_state.rot.toRotationMatrix();
    poses.push_back(pose0);

    Eigen::Matrix<double, 12, 12> Qn = Q;
    Qn.block<3, 3>(0, 0).diagonal() = cov_gyr;
    Qn.block<3, 3>(3, 3).diagonal() = cov_acc;
    Qn.block<3, 3>(6, 6).diagonal() = cov_bias_gyr;
    Qn.block<3, 3>(9, 9).diagonal() = cov_bias_acc;

    input_ikfom in;
    int clipped = 0;
    int used = 0;
    for (size_t i = 0; i + 1 < imu.size(); ++i) {
      const ImuSample & head = imu[i];
      const ImuSample & tail = imu[i + 1];
      if (tail.t < last_lidar_end_time_) {
        continue;
      }
      Eigen::Vector3d angvel_avr = 0.5 * (head.gyr + tail.gyr);
      Eigen::Vector3d acc_avr = 0.5 * (head.acc + tail.acc);
      acc_avr *= kG / mean_acc.norm();
      double dt = (head.t < last_lidar_end_time_)
        ? (tail.t - last_lidar_end_time_)
        : (tail.t - head.t);
      if (last_lidar_end_time_ > 0) {
        max_imu_gap = std::max(max_imu_gap, tail.t - head.t);
      }
      in.acc = acc_avr;
      in.gyro = angvel_avr;
      kf.predict(dt, Qn, in);
      imu_state = kf.get_x();
      angvel_last = angvel_avr - v3(imu_state.bg);
      acc_s_last = imu_state.rot.toRotationMatrix() * (acc_avr - v3(imu_state.ba));
      for (int k = 0; k < 3; ++k) {
        acc_s_last[k] += imu_state.grav[k];
      }
      clipped += tail.acc.cwiseAbs().maxCoeff() > kAccClip;
      ++used;
      ImuPose pose;
      pose.offset_time = tail.t - beg;
      pose.acc = acc_s_last;
      pose.gyr = angvel_last;
      pose.vel = v3(imu_state.vel);
      pose.pos = v3(imu_state.pos);
      pose.rot = imu_state.rot.toRotationMatrix();
      poses.push_back(pose);
    }

    clip_share = used ? static_cast<double>(clipped) / used : 0.0;
    const double note = end > imu.back().t ? 1.0 : -1.0;
    double dt_end = note * (end - imu.back().t);
    kf.predict(dt_end, Qn, in);
    imu_state = kf.get_x();
    last_imu_ = imu_in.back();
    if (last_lidar_end_time_ > 0) {
      max_scan_gap = std::max(max_scan_gap, end - last_lidar_end_time_);
    }
    last_lidar_end_time_ = end;

    if (pcl_out.points.empty() || poses.size() < 2) {
      return;
    }
    auto it_pcl = pcl_out.points.end() - 1;
    for (auto it_kp = poses.end() - 1; it_kp != poses.begin(); --it_kp) {
      const ImuPose & head = *(it_kp - 1);
      const ImuPose & tail = *it_kp;
      const Eigen::Matrix3d & R_imu = head.rot;
      const Eigen::Vector3d & vel_imu = head.vel;
      const Eigen::Vector3d & pos_imu = head.pos;
      const Eigen::Vector3d & acc_imu = tail.acc;
      const Eigen::Vector3d & angvel_avr = tail.gyr;
      for (; it_pcl->curvature / 1000.0 > head.offset_time; --it_pcl) {
        const double dt = it_pcl->curvature / 1000.0 - head.offset_time;
        const Eigen::Matrix3d R_i = R_imu * Exp(angvel_avr, dt);
        const Eigen::Vector3d P_i(it_pcl->x, it_pcl->y, it_pcl->z);
        const Eigen::Vector3d T_ei(
          pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt - imu_state.pos);
        const Eigen::Vector3d P_compensate =
          imu_state.offset_R_L_I.conjugate() * (
            imu_state.rot.conjugate() * (
              R_i * (imu_state.offset_R_L_I * P_i + imu_state.offset_T_L_I) + T_ei) -
            imu_state.offset_T_L_I);
        it_pcl->x = static_cast<float>(P_compensate(0));
        it_pcl->y = static_cast<float>(P_compensate(1));
        it_pcl->z = static_cast<float>(P_compensate(2));
        if (it_pcl == pcl_out.points.begin()) {
          break;
        }
      }
    }
  }

  Eigen::Matrix<double, 12, 12> Q;
  Eigen::Vector3d Lidar_T_wrt_IMU;
  Eigen::Matrix3d Lidar_R_wrt_IMU;
  Eigen::Vector3d mean_acc{0, 0, -1.0};
  Eigen::Vector3d mean_gyr{Eigen::Vector3d::Zero()};
  Eigen::Vector3d cov_acc;
  Eigen::Vector3d cov_gyr;
  Eigen::Vector3d cov_acc_scale;
  Eigen::Vector3d cov_gyr_scale;
  Eigen::Vector3d cov_bias_gyr;
  Eigen::Vector3d cov_bias_acc;
  Eigen::Vector3d angvel_last{Eigen::Vector3d::Zero()};
  Eigen::Vector3d acc_s_last{Eigen::Vector3d::Zero()};
  ImuSample last_imu_{};
  double first_lidar_time{0};
  double last_lidar_end_time_{0};
  int init_iter_num{1};
  bool b_first_frame_{true};
  bool imu_need_init_{true};
};

struct LioCore;

LioCore * g_impl = nullptr;

struct LioCore
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit LioCore(const FastLioConfig & cfg)
  : cfg(cfg), imu(cfg), point_rng(cfg.point_noise_seed)
  {
    g_impl = this;
    down_surf.setLeafSize(cfg.filter_size_surf, cfg.filter_size_surf, cfg.filter_size_surf);
    feats_undistort.reset(new PointCloud());
    feats_down_body.reset(new PointCloud());
    feats_down_world.reset(new PointCloud());
    normvec.reset(new PointCloud(100000, 1));
    laser_cloud_ori.reset(new PointCloud(100000, 1));
    corr_norm.reset(new PointCloud(100000, 1));
    double epsi[kPoseDof];
    std::fill(epsi, epsi + kPoseDof, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, &LioCore::h_share, cfg.max_iterations, epsi);
  }

  ~LioCore()
  {
    if (g_impl == this) {
      g_impl = nullptr;
    }
  }

  static void h_share(state_ikfom & s, esekfom::dyn_share_datastruct<double> & ekfom_data)
  {
    if (g_impl) {
      g_impl->h_share_body(s, ekfom_data);
    }
  }

  void h_share_body(state_ikfom & s, esekfom::dyn_share_datastruct<double> & ekfom_data)
  {
    laser_cloud_ori->resize(static_cast<size_t>(feats_down_size));
    corr_norm->resize(static_cast<size_t>(feats_down_size));
    double total_residual = 0.0;

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < feats_down_size; ++i) {
      PointType & point_body = feats_down_body->points[i];
      PointType & point_world = feats_down_world->points[i];
      const Eigen::Vector3d p_body(point_body.x, point_body.y, point_body.z);
      const Eigen::Vector3d p_global(
        s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);
      point_world.x = static_cast<float>(p_global(0));
      point_world.y = static_cast<float>(p_global(1));
      point_world.z = static_cast<float>(p_global(2));
      point_world.intensity = point_body.intensity;

      auto & points_near = nearest[static_cast<size_t>(i)];
      if (ekfom_data.converge) {
        std::vector<float> sq_dis(kNumMatch);
        ikdtree->Nearest_Search(point_world, kNumMatch, points_near, sq_dis);
        point_selected[static_cast<size_t>(i)] = !(
          points_near.size() < kNumMatch || sq_dis[kNumMatch - 1] > 5);
      }
      if (!point_selected[static_cast<size_t>(i)]) {
        continue;
      }
      Eigen::Matrix<float, 4, 1> pabcd;
      point_selected[static_cast<size_t>(i)] = false;
      if (esti_plane(pabcd, points_near, 0.1f)) {
        const float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y +
          pabcd(2) * point_world.z + pabcd(3);
        const float sc = 1.f - 0.9f * std::fabs(pd2) / std::sqrt(p_body.norm());
        if (sc > 0.9f) {
          point_selected[static_cast<size_t>(i)] = true;
          normvec->points[i].x = pabcd(0);
          normvec->points[i].y = pabcd(1);
          normvec->points[i].z = pabcd(2);
          normvec->points[i].intensity = pd2;
          res_last[static_cast<size_t>(i)] = std::fabs(pd2);
        }
      }
    }

    effct_feat_num = 0;
    for (int i = 0; i < feats_down_size; ++i) {
      if (!point_selected[static_cast<size_t>(i)]) {
        continue;
      }
      laser_cloud_ori->points[effct_feat_num] = feats_down_body->points[i];
      corr_norm->points[effct_feat_num] = normvec->points[i];
      total_residual += res_last[static_cast<size_t>(i)];
      ++effct_feat_num;
    }
    if (effct_feat_num < 1) {
      ekfom_data.valid = false;
      return;
    }
    ekfom_data.h_x = Eigen::MatrixXd::Zero(effct_feat_num, 12);
    ekfom_data.h.resize(effct_feat_num);
    for (int i = 0; i < effct_feat_num; ++i) {
      const PointType & laser_p = laser_cloud_ori->points[i];
      const Eigen::Vector3d point_this_be(laser_p.x, laser_p.y, laser_p.z);
      Eigen::Matrix3d point_be_cross;
      point_be_cross << SKEW_SYM_MATRX(point_this_be);
      const Eigen::Vector3d point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
      Eigen::Matrix3d point_cross;
      point_cross << SKEW_SYM_MATRX(point_this);
      const PointType & norm_p = corr_norm->points[i];
      const Eigen::Vector3d norm_vec(norm_p.x, norm_p.y, norm_p.z);
      const Eigen::Vector3d C(s.rot.conjugate() * norm_vec);
      const Eigen::Vector3d A(point_cross * C);
      if (extrinsic_est) {
        const Eigen::Vector3d B(point_be_cross * s.offset_R_L_I.conjugate() * C);
        ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z,
          A(0), A(1), A(2), B(0), B(1), B(2), C(0), C(1), C(2);
      } else {
        ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z,
          A(0), A(1), A(2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
      }
      ekfom_data.h(i) = -norm_p.intensity;
    }
  }

  void point_body_to_world(const PointType & pi, PointType & po) const
  {
    const Eigen::Vector3d p_body(pi.x, pi.y, pi.z);
    const Eigen::Vector3d p_global(
      state.rot * (state.offset_R_L_I * p_body + state.offset_T_L_I) + state.pos);
    po.x = static_cast<float>(p_global(0));
    po.y = static_cast<float>(p_global(1));
    po.z = static_cast<float>(p_global(2));
    po.intensity = pi.intensity;
    po.curvature = static_cast<float>(map_kfs.size() - 1);  // map points: their keyframe
  }

  Eigen::Vector3d pos_lid() const
  {
    return Eigen::Vector3d(state.pos) + state.rot * Eigen::Vector3d(state.offset_T_L_I);
  }

  void fov_segment()
  {
    const Eigen::Vector3d pos = pos_lid();
    if (!localmap_inited) {
      for (int i = 0; i < 3; ++i) {
        local_map.vertex_min[i] = static_cast<float>(pos(i) - cfg.cube_len / 2.0);
        local_map.vertex_max[i] = static_cast<float>(pos(i) + cfg.cube_len / 2.0);
      }
      localmap_inited = true;
      return;
    }
    float dist_to_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; ++i) {
      dist_to_edge[i][0] = std::fabs(static_cast<float>(pos(i)) - local_map.vertex_min[i]);
      dist_to_edge[i][1] = std::fabs(static_cast<float>(pos(i)) - local_map.vertex_max[i]);
      if (dist_to_edge[i][0] <= kMoveThreshold * cfg.det_range ||
        dist_to_edge[i][1] <= kMoveThreshold * cfg.det_range)
      {
        need_move = true;
      }
    }
    if (!need_move) {
      return;
    }
    BoxPointType updated = local_map;
    std::vector<BoxPointType> need_rm;
    const float mov_dist = std::max(
      static_cast<float>((cfg.cube_len - 2.0 * kMoveThreshold * cfg.det_range) * 0.5 * 0.9),
      static_cast<float>(cfg.det_range * (kMoveThreshold - 1)));
    for (int i = 0; i < 3; ++i) {
      BoxPointType tmp = local_map;
      if (dist_to_edge[i][0] <= kMoveThreshold * cfg.det_range) {
        updated.vertex_max[i] -= mov_dist;
        updated.vertex_min[i] -= mov_dist;
        tmp.vertex_min[i] = local_map.vertex_max[i] - mov_dist;
        need_rm.push_back(tmp);
      } else if (dist_to_edge[i][1] <= kMoveThreshold * cfg.det_range) {
        updated.vertex_max[i] += mov_dist;
        updated.vertex_min[i] += mov_dist;
        tmp.vertex_max[i] = local_map.vertex_min[i] + mov_dist;
        need_rm.push_back(tmp);
      }
    }
    local_map = updated;
    if (!need_rm.empty()) {
      ikdtree->Delete_Point_Boxes(need_rm);
    }
  }

  void map_incremental()
  {
    const bool ekf_inited = (lidar_beg - first_lidar_time) >= kInitTime;
    PointVector to_add;
    PointVector no_down;
    to_add.reserve(static_cast<size_t>(feats_down_size));
    no_down.reserve(static_cast<size_t>(feats_down_size));
    for (int i = 0; i < feats_down_size; ++i) {
      point_body_to_world(feats_down_body->points[i], feats_down_world->points[i]);
      if (!nearest[static_cast<size_t>(i)].empty() && ekf_inited) {
        const PointVector & points_near = nearest[static_cast<size_t>(i)];
        bool need_add = true;
        PointType mid;
        mid.x = std::floor(feats_down_world->points[i].x / cfg.filter_size_map) *
          cfg.filter_size_map + 0.5 * cfg.filter_size_map;
        mid.y = std::floor(feats_down_world->points[i].y / cfg.filter_size_map) *
          cfg.filter_size_map + 0.5 * cfg.filter_size_map;
        mid.z = std::floor(feats_down_world->points[i].z / cfg.filter_size_map) *
          cfg.filter_size_map + 0.5 * cfg.filter_size_map;
        const float dist = calc_dist(feats_down_world->points[i], mid);
        if (std::fabs(points_near[0].x - mid.x) > 0.5 * cfg.filter_size_map &&
          std::fabs(points_near[0].y - mid.y) > 0.5 * cfg.filter_size_map &&
          std::fabs(points_near[0].z - mid.z) > 0.5 * cfg.filter_size_map)
        {
          no_down.push_back(feats_down_world->points[i]);
          continue;
        }
        for (int j = 0; j < kNumMatch; ++j) {
          if (static_cast<int>(points_near.size()) < kNumMatch) {
            break;
          }
          if (calc_dist(points_near[j], mid) < dist) {
            need_add = false;
            break;
          }
        }
        if (need_add) {
          to_add.push_back(feats_down_world->points[i]);
        }
      } else {
        to_add.push_back(feats_down_world->points[i]);
      }
    }
    ikdtree->Add_Points(to_add, true);
    ikdtree->Add_Points(no_down, false);
    if (correcting) {  // the tree being built does not have these yet
      late_down.insert(late_down.end(), to_add.begin(), to_add.end());
      late_raw.insert(late_raw.end(), no_down.begin(), no_down.end());
    }
  }

  Eigen::Isometry3d map_pose() const
  {
    return iso_pose(v3(state.pos), Eigen::Quaterniond(state.rot.toRotationMatrix()));
  }

  // Start a map keyframe at the current pose after kKeyframeGapM of travel.
  void maybe_keyframe(FastLioScan & out)
  {
    const Eigen::Isometry3d T = map_pose();
    if (!map_kfs.empty()) {
      const Eigen::Isometry3d d = map_kfs.back().inverse() * T;
      if (d.translation().norm() < kKeyframeGapM) {
        return;
      }
      out.T_prev_kf = d;
    }
    out.keyframe = static_cast<int>(map_kfs.size());
    out.down.reserve(feats_down_body->size());
    for (const auto & p : feats_down_body->points) {
      out.down.push_back({p.x, p.y, p.z});
    }
    map_kfs.push_back(T);
  }

  std::unique_ptr<KD_TREE<PointType>> make_tree() const
  {
    auto t = std::make_unique<KD_TREE<PointType>>();
    t->set_downsample_param(static_cast<float>(cfg.filter_size_map));
    return t;
  }

  // Rebuilds the tree from the points within map_radius of the robot, each moved with its keyframe.
  // Parked points are in their keyframe's own frame, so a loop only has to change its pose.
  void correct(const std::vector<Eigen::Isometry3d> & T_new)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = T_new.size();
    std::vector<Eigen::Isometry3d> old;
    PointVector pts;
    Eigen::Vector3d center;
    std::chrono::steady_clock::time_point ts;
    for (; ; std::this_thread::sleep_for(std::chrono::milliseconds(1))) {
      std::lock_guard<std::mutex> lk(mu);
      ts = std::chrono::steady_clock::now();
      if (n < 2 || map_kfs.size() < n) {
        return;
      }
      center = v3(state.pos);
      bool moved = (center - window_center).norm() > cfg.map_radius - cfg.det_range;
      for (size_t k = 0; k < n && !moved; ++k) {
        const Eigen::Isometry3d d = map_kfs[k].inverse() * T_new[k];
        moved = d.translation().norm() > kMinShiftM ||
          Eigen::AngleAxisd(d.linear()).angle() > kMinShiftRad;
      }
      if (!moved) {
        return;
      }
      if (ikdtree->Snapshot(pts)) {  // false while the tree rebalances itself: let scans go on, retry
        old = map_kfs;
        correcting = true;
        break;
      }
    }
    const hound_mapping::Timed timed("move the shared map");
    const double ms_snap = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - ts).count();
    const Eigen::Isometry3d C = T_new[n - 1] * old[n - 1].inverse();
    std::vector<Eigen::Isometry3d> move(n);
    for (size_t k = 0; k < n; ++k) {
      move[k] = T_new[k] * old[k].inverse();
    }
    const auto move_all = [&](PointVector & v) {
        for (auto & p : v) {
          const auto k = static_cast<size_t>(p.curvature);
          const Eigen::Vector3d q = (k < n ? move[k] : C) * Eigen::Vector3d(p.x, p.y, p.z);
          p.x = static_cast<float>(q.x());
          p.y = static_cast<float>(q.y());
          p.z = static_cast<float>(q.z());
        }
      };
    move_all(pts);
    window_center = C * center;
    move_window(pts, T_new, old, C);
    auto tree = make_tree();
    tree->Build(pts);
    const auto t1 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t2;
    size_t n_late = 0;
    {
      std::lock_guard<std::mutex> lk(mu);
      t2 = std::chrono::steady_clock::now();
      n_late = late_down.size() + late_raw.size();
      move_all(late_down);
      move_all(late_raw);
      tree->Add_Points(late_down, true);
      tree->Add_Points(late_raw, false);
      late_down.clear();
      late_raw.clear();
      correcting = false;
      ikdtree.swap(tree);
      for (size_t k = 0; k < map_kfs.size(); ++k) {
        map_kfs[k] = k < n ? T_new[k] : C * map_kfs[k];
      }
      move_state(C);
    }
    const auto t3 = std::chrono::steady_clock::now();
    tree.reset();  // the old tree, freed outside the lock
    // Debug: LIO_MAP_LOG=<csv> logs one row per correction.
    if (const char * path = std::getenv("LIO_MAP_LOG")) {
      if (std::FILE * f = std::fopen(path, "a")) {
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
          };
        size_t n_parked = 0;
        for (const auto & v : parked) {
          n_parked += v.size();
        }
        std::fprintf(
          f, "%zu,%zu,%zu,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%zu,%.2f,%.2f\n", n, pts.size(), n_late,
          (T_new[n - 1].translation() - old[n - 1].translation()).norm(),
          Eigen::AngleAxisd(C.linear()).angle(), ms(ts, t1), ms(t1, t2),
          ms(t2, t3), ms(t3, std::chrono::steady_clock::now()), n_parked, ms_snap, ms(t0, ts));
        std::fclose(f);
      }
    }
  }

  // Park the points of pts beyond map_radius of window_center, and add the parked ones within it.
  // pts is already at the keyframes' new poses.
  void move_window(
    PointVector & pts, const std::vector<Eigen::Isometry3d> & T_new,
    const std::vector<Eigen::Isometry3d> & old, const Eigen::Isometry3d & C)
  {
    const auto pose = [&](size_t k) {return k < T_new.size() ? T_new[k] : C * old[k];};
    const auto near = [&](const Eigen::Vector3d & p) {
        return (p - window_center).norm() <= cfg.map_radius;
      };
    parked.resize(old.size());
    std::vector<Eigen::Isometry3d> inv(old.size());
    for (size_t k = 0; k < old.size(); ++k) {
      inv[k] = pose(k).inverse();
    }
    // Take back first, so that a point parked below is not looked at again.
    PointVector back;
    for (size_t k = 0; k < parked.size(); ++k) {
      if (parked[k].empty() ||
        (inv[k].inverse().translation() - window_center).norm() > cfg.map_radius + cfg.det_range)
      {
        continue;
      }
      const Eigen::Isometry3d T = pose(k);
      auto keep = parked[k].begin();
      for (const auto & q : parked[k]) {
        const Eigen::Vector3d p = T * Eigen::Vector3d(q.x(), q.y(), q.z());
        if (!near(p)) {
          *keep++ = q;
          continue;
        }
        PointType w;
        w.x = static_cast<float>(p.x());
        w.y = static_cast<float>(p.y());
        w.z = static_cast<float>(p.z());
        w.intensity = q.w();
        w.curvature = static_cast<float>(k);
        back.push_back(w);
      }
      parked[k].erase(keep, parked[k].end());
    }
    auto keep = pts.begin();
    for (const auto & w : pts) {
      const Eigen::Vector3d p(w.x, w.y, w.z);
      if (near(p)) {
        *keep++ = w;
        continue;
      }
      const auto k = static_cast<size_t>(w.curvature);
      const Eigen::Vector3f q = (inv[k] * p).cast<float>();
      parked[k].emplace_back(q.x(), q.y(), q.z(), w.intensity);
    }
    pts.erase(keep, pts.end());
    pts.insert(pts.end(), back.begin(), back.end());
  }

  // Re-express the filter in the corrected world: a rigid change of frame, not a measurement.
  void move_state(const Eigen::Isometry3d & C)
  {
    const Eigen::Matrix3d R = C.linear();
    state_ikfom s = kf.get_x();
    s.pos = C * v3(s.pos);
    s.rot = MTK::SO3<double>(Eigen::Quaterniond(R * s.rot.toRotationMatrix()).normalized());
    s.vel = R * v3(s.vel);
    s.grav = S2(R * Eigen::Vector3d(s.grav[0], s.grav[1], s.grav[2]));
    kf.change_x(s);
    // shortcut: the 2-dof gravity block keeps its old tangent basis; fine for small rotations.
    Eigen::Matrix<double, kPoseDof, kPoseDof> A;
    A.setIdentity();
    A.block<3, 3>(0, 0) = R;
    A.block<3, 3>(12, 12) = R;
    auto P = kf.get_P();
    P = (A * P * A.transpose()).eval();
    kf.change_P(P);
    imu.rotate_world(R);
    state = kf.get_x();
    T_odom_map = T_odom_map * C.inverse();
  }

  FastLioOdom make_odom(double end) const
  {
    FastLioOdom odom;
    odom.stamp_ns = static_cast<int64_t>(std::llround(end * 1e9));
    odom.T_map_imu = map_pose();
    const Eigen::Isometry3d T = T_odom_map * odom.T_map_imu;
    const Eigen::Matrix3d R_map_imu = odom.T_map_imu.linear();
    odom.position = T.translation();
    odom.orientation = Eigen::Quaterniond(T.linear()).normalized();
    odom.vel_body = R_map_imu.transpose() * v3(state.vel);
    odom.gravity =
      T_odom_map.linear() * Eigen::Vector3d(state.grav[0], state.grav[1], state.grav[2]);
    lio_twist_cov(kf.get_P(), R_map_imu, odom.twist_cov);
    const double s = lio_pos_sigma(odom.vel_body.norm(), imu.clip_share);
    for (size_t i = 0; i < 6; ++i) {
      odom.pose_cov[i * 7] = i < 3 ? s * s : kLioRotSigma * kLioRotSigma;
    }
    // The scan matching cannot tell: tens of metres off, it still finds planes for 87 % of the points.
    odom.valid = imu.max_imu_gap <= FastLioOdometry::kMaxImuGapS &&
      imu.max_scan_gap <= FastLioOdometry::kMaxScanGapS;
    return odom;
  }

  LidarFrame make_cloud(const PendingScan & scan) const
  {
    LidarFrame out = scan.meta;
    out.points.clear();
    out.points.reserve(feats_undistort->size());
    const double span = scan.end - scan.beg;
    out.timestamp_ns = static_cast<int64_t>(std::llround(scan.end * 1e9));
    for (const auto & pt : feats_undistort->points) {
      LidarPoint p;
      p.x = pt.x;
      p.y = pt.y;
      p.z = pt.z;
      p.intensity = pt.intensity;
      p.time_offset_s = pt.curvature / 1000.f - static_cast<float>(span);
      out.points.push_back(p);
    }
    return out;
  }

  bool take_imu(double end, std::vector<ImuSample> & out)
  {
    if (imu_buf.empty() || imu_buf.back().t < end) {
      return false;
    }
    if (imu_buf.front().t > end) {
      return false;
    }
    double imu_time = imu_buf.front().t;
    out.clear();
    while (!imu_buf.empty() && imu_time < end) {
      imu_time = imu_buf.front().t;
      if (imu_time > end) {
        break;
      }
      out.push_back(imu_buf.front());
      imu_buf.pop_front();
    }
    return !out.empty();
  }

  // One finished scan, or nothing if the front scan is still waiting / initializing.
  bool process_front(FastLioScan & finished, bool & produced)
  {
    std::lock_guard<std::mutex> lk(mu);
    produced = false;
    if (pending.empty()) {
      return false;
    }
    std::vector<ImuSample> meas_imu;
    if (!take_imu(pending.front().end, meas_imu)) {
      if (!imu_buf.empty() && imu_buf.back().t >= pending.front().end &&
        imu_buf.front().t > pending.front().end)
      {
        pending.pop_front();
        return true;
      }
      return false;
    }
    const hound_mapping::Timed timed("FAST-LIO scan");
    PendingScan scan = std::move(pending.front());
    pending.pop_front();
    lidar_beg = scan.beg;

    if (first_scan) {
      first_scan = false;
      first_lidar_time = scan.beg;
      return true;
    }

    const bool have_cloud = imu.process(
      meas_imu, scan.cloud, scan.beg, scan.end, kf, *feats_undistort);
    state = kf.get_x();
    if (!have_cloud || feats_undistort->empty()) {
      return true;
    }

    fov_segment();
    down_surf.setInputCloud(feats_undistort);
    down_surf.filter(*feats_down_body);
    feats_down_size = static_cast<int>(feats_down_body->size());

    if (ikdtree->Root_Node == nullptr) {
      if (feats_down_size > 5) {
        maybe_keyframe(finished);
        feats_down_world->resize(feats_down_size);
        for (int i = 0; i < feats_down_size; ++i) {
          point_body_to_world(feats_down_body->points[i], feats_down_world->points[i]);
        }
        ikdtree->Build(feats_down_world->points);
      }
      finished.cloud = make_cloud(scan);
      finished.odom = make_odom(scan.end);
      produced = true;
      return true;
    }
    if (feats_down_size < 5) {
      finished.cloud = make_cloud(scan);
      finished.odom = make_odom(scan.end);
      produced = true;
      return true;
    }

    normvec->resize(feats_down_size);
    feats_down_world->resize(feats_down_size);
    nearest.resize(static_cast<size_t>(feats_down_size));
    double solve_H_time = 0;
    kf.update_iterated_dyn_share_modified(kLaserCov, solve_H_time);
    state = kf.get_x();
    maybe_keyframe(finished);
    map_incremental();

    finished.cloud = make_cloud(scan);
    finished.odom = make_odom(scan.end);
    produced = true;
    return true;
  }

  std::vector<FastLioScan> drain()
  {
    std::vector<FastLioScan> out;
    while (true) {
      FastLioScan scan;
      bool produced = false;
      if (!process_front(scan, produced)) {
        break;
      }
      if (produced) {
        out.push_back(std::move(scan));
      }
    }
    return out;
  }

  FastLioConfig cfg;
  ImuProcess imu;
  std::mt19937 point_rng;
  esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
  state_ikfom state;
  std::mutex mu;  // held for each scan; correct() swaps the map under it
  std::vector<Eigen::Isometry3d> map_kfs;  // T_map_imu
  std::unique_ptr<KD_TREE<PointType>> ikdtree{make_tree()};  // map near the robot; curvature = kf
  // Only correct() touches these two, so they need no lock.
  std::vector<std::vector<Eigen::Vector4f>> parked;  // far map per keyframe, its frame, + intensity
  Eigen::Vector3d window_center{Eigen::Vector3d::Zero()};
  bool correcting{false};
  PointVector late_down;  // points added while a corrected tree is being built
  PointVector late_raw;
  Eigen::Isometry3d T_odom_map{Eigen::Isometry3d::Identity()};  // undoes the corrections
  pcl::VoxelGrid<PointType> down_surf;
  PointCloud::Ptr feats_undistort;
  PointCloud::Ptr feats_down_body;
  PointCloud::Ptr feats_down_world;
  PointCloud::Ptr normvec;
  PointCloud::Ptr laser_cloud_ori;
  PointCloud::Ptr corr_norm;
  std::vector<PointVector> nearest;
  std::vector<char> point_selected = std::vector<char>(100000, 1);
  std::vector<float> res_last = std::vector<float>(100000, -1000.f);
  std::deque<ImuSample> imu_buf;
  std::deque<PendingScan> pending;
  BoxPointType local_map{};
  bool localmap_inited{false};
  bool first_scan{true};
  bool extrinsic_est{false};
  int feats_down_size{0};
  int effct_feat_num{0};
  double first_lidar_time{0};
  double lidar_beg{0};
};

}  // namespace

struct FastLioOdometry::Impl : LioCore
{
  using LioCore::LioCore;
};

FastLioOdometry::FastLioOdometry(const FastLioConfig & config)
: impl_(std::make_unique<Impl>(config))
{
}

FastLioOdometry::~FastLioOdometry() = default;

std::vector<FastLioScan> FastLioOdometry::push_imu(const std::vector<LidarImuSample> & samples)
{
  for (const auto & s : samples) {
    if (s.timestamp_ns <= 0) {
      continue;
    }
    ImuSample sample;
    sample.t = static_cast<double>(s.timestamp_ns) * 1e-9;
    sample.gyr = Eigen::Vector3d(s.gx, s.gy, s.gz);
    sample.acc = Eigen::Vector3d(s.ax, s.ay, s.az);
    if (!impl_->imu_buf.empty() && sample.t < impl_->imu_buf.back().t) {
      continue;
    }
    impl_->imu_buf.push_back(sample);
    if (impl_->imu_buf.size() > kMaxImuBuf) {
      impl_->imu_buf.pop_front();
    }
  }
  return impl_->drain();
}

std::vector<FastLioScan> FastLioOdometry::push_cloud(const LidarFrame & raw)
{
  if (raw.points.empty() || raw.timestamp_ns <= 0) {
    return {};
  }
  PendingScan scan;
  scan.beg = static_cast<double>(raw.timestamp_ns) * 1e-9;
  scan.meta = raw;
  scan.meta.points.clear();
  scan.cloud.reset(new PointCloud());
  scan.cloud->reserve(raw.points.size());
  double max_off = 0.0;
  for (const auto & p : raw.points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      continue;
    }
    const double off = std::isfinite(p.time_offset_s) ? p.time_offset_s : 0.0;
    max_off = std::max(max_off, off);
    PointType pt;
    pt.x = p.x;
    pt.y = p.y;
    pt.z = p.z;
    add_lidar_point_noise(
      pt.x, pt.y, pt.z, impl_->point_rng, impl_->cfg.point_noise_std_m);
    pt.intensity = p.intensity;
    pt.curvature = static_cast<float>(off * 1000.0);
    scan.cloud->push_back(pt);
  }
  if (scan.cloud->empty()) {
    return {};
  }
  scan.end = scan.beg + max_off;
  if (!impl_->cfg.deskew) {
    for (auto & p : scan.cloud->points) {
      p.curvature = static_cast<float>(max_off * 1000.0);  // every point measured at the scan end
    }
  }
  scan.meta.frame_id = raw.frame_id;
  impl_->pending.push_back(std::move(scan));
  if (impl_->pending.size() > kMaxPending) {
    impl_->pending.pop_front();
  }
  return impl_->drain();
}

bool FastLioOdometry::initialized() const
{
  return !impl_->imu.initializing();
}

size_t FastLioOdometry::pending_scans() const
{
  return impl_->pending.size();
}

double FastLioOdometry::imu_gap_s() const
{
  return impl_->imu.max_imu_gap;
}

double FastLioOdometry::scan_gap_s() const
{
  return impl_->imu.max_scan_gap;
}

bool FastLioOdometry::lost() const
{
  return imu_gap_s() > kMaxImuGapS || scan_gap_s() > kMaxScanGapS;
}

void FastLioOdometry::correct(const std::vector<Eigen::Isometry3d> & T_map_kf)
{
  impl_->correct(T_map_kf);
}

}  // namespace composite_sensing
