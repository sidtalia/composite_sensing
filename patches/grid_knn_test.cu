// Checks fast_gicp's grid_knn (added by fast_gicp_cuda13.patch) against brute force, and times both.
// Build and run on the Orin, from the patched fast_gicp checkout:
//   nvcc -O2 -std=c++17 -arch=sm_87 --expt-relaxed-constexpr --extended-lambda -I include \
//     -I /usr/include/eigen3 <this file> -o /tmp/grid_knn_test && /tmp/grid_knn_test
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <thrust/host_vector.h>
#include <fast_gicp/cuda/grid_knn.cuh>

using Points = thrust::device_vector<Eigen::Vector3f>;

// Ground plane plus walls, ~0.2 m spacing like a voxelised scan, plus sparse far returns.
std::vector<Eigen::Vector3f> scene(int n, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<Eigen::Vector3f> p;
  const float half = 0.1f * std::sqrt(static_cast<float>(n));
  for(int i = 0; i < n; i++) {
    const float a = half * u(rng), b = half * u(rng), r = u(rng);
    if(i % 50 == 0) {
      p.emplace_back(4 * a, 4 * b, 3 * r);  // sparse far points
    } else if(r < 0.f) {
      p.emplace_back(a, b, -0.5f + 0.02f * r);  // ground
    } else {
      p.emplace_back(a, std::round(b / 3.f) * 3.f, 2.f * r);  // walls every 3 m
    }
  }
  return p;
}

template <int K>
std::vector<float> brute(const std::vector<Eigen::Vector3f>& ref, const std::vector<Eigen::Vector3f>& q, float max_dist) {
  std::vector<float> out(q.size() * K, 3.402823e38f);
  for(size_t i = 0; i < q.size(); i++) {
    std::vector<float> d;
    for(const auto& r : ref) {
      d.push_back((r - q[i]).squaredNorm());
    }
    std::partial_sort(d.begin(), d.begin() + K, d.end());
    for(int k = 0; k < K; k++) {
      if(d[k] <= max_dist * max_dist) {
        out[i * K + k] = d[k];
      }
    }
  }
  return out;
}

template <int K>
int check(int n, float cell, float max_dist, std::mt19937& rng) {
  const auto ref = scene(n, rng), q = scene(n / 4, rng);
  Points dref(ref.begin(), ref.end()), dq(q.begin(), q.end());
  thrust::device_vector<int> idx;
  thrust::device_vector<float> d2;
  fast_gicp::cuda::grid_knn<K>(dref, dq, cell, max_dist, idx, &d2);  // warm-up
  const auto t0 = std::chrono::steady_clock::now();
  fast_gicp::cuda::grid_knn<K>(dref, dq, cell, max_dist, idx, &d2);
  cudaDeviceSynchronize();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const thrust::host_vector<float> got = d2;
  const thrust::host_vector<int> gi = idx;
  const auto want = brute<K>(ref, q, max_dist);
  int bad = 0;
  for(size_t i = 0; i < want.size(); i++) {
    const bool in = want[i] <= max_dist * max_dist;
    // Within max_dist the distances must match exactly; beyond it the grid may or may not report one.
    if(in && (std::abs(got[i] - want[i]) > 1e-6f || gi[i] < 0 || std::abs((ref[gi[i]] - q[i / K]).squaredNorm() - got[i]) > 1e-6f)) {
      bad++;
    }
  }
  std::printf("K=%d n_ref=%d n_query=%zu cell=%.2f max_dist=%.2f: %.2f ms, %d mismatches\n", K, n, q.size(), cell, max_dist, ms, bad);
  return bad;
}

int main() {
  std::mt19937 rng(7);
  int bad = 0;
  bad += check<20>(4500, 1.0f, 5.0f, rng);   // keyframe covariances
  bad += check<20>(60000, 1.0f, 5.0f, rng);  // self-check-sized keyframe
  bad += check<1>(50000, 0.5f, 0.5f, rng);   // inlier check against a submap
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad ? 1 : 0;
}
