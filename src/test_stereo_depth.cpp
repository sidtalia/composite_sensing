#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>

#include "composite_sensing/disparity_to_depth.hpp"
#include "composite_sensing/stereo_pair_shm.hpp"

namespace {

int fails = 0;

void expect(bool ok, const char * what)
{
  if (!ok) {
    std::cerr << "FAIL " << what << "\n";
    ++fails;
  }
}

void test_depth()
{
  using composite_sensing::disparity_to_depth_m;
  const float z = disparity_to_depth_m(10.f, 100.f, 0.05f, 10000.f);
  expect(std::fabs(z - 0.5f) < 1e-6f, "fx*baseline/disp");
  expect(std::isnan(disparity_to_depth_m(0.f, 100.f, 0.05f, 10000.f)), "zero");
  expect(std::isnan(disparity_to_depth_m(-2.f, 100.f, 0.05f, 10000.f)), "negative");
  expect(std::isnan(disparity_to_depth_m(
    std::numeric_limits<float>::quiet_NaN(), 100.f, 0.05f, 10000.f)), "nan");
  expect(std::isnan(disparity_to_depth_m(10001.f, 100.f, 0.05f, 10000.f)), "above max");
  expect(std::isnan(disparity_to_depth_m(10.f, 0.f, 0.05f, 10000.f)), "bad fx");
  expect(std::isnan(disparity_to_depth_m(10.f, 100.f, 0.f, 10000.f)), "bad baseline");
}

void test_shm_stamp_and_shutdown()
{
  const std::string name = "/hound_stereo_test_depth";
  shm_unlink(name.c_str());
  composite_sensing::StereoPairShm writer;
  composite_sensing::StereoPairShm reader;
  expect(writer.create(name), "create");
  expect(reader.open_existing(name), "open");

  std::vector<uint8_t> left(4, 1);
  std::vector<uint8_t> right(4, 2);
  expect(writer.write(
    left.data(), right.data(), 2, 2, 2,
    111, 222, 7, 100.f, 110.f, 1.f, 2.f, 0.05f, 30.f), "write");

  composite_sensing::StereoPairShm::Copy copy;
  expect(reader.read_latest(0, copy), "read");
  expect(copy.timestamp_ns == 111 && copy.ros_stamp_ns == 222 && copy.frame_id == 7, "stamp");
  expect(copy.left.size() == 4 && copy.left[0] == 1 && copy.right[0] == 2, "pixels");

  const auto kept = copy;
  left[0] = 9;
  expect(writer.write(
    left.data(), right.data(), 2, 2, 2,
    333, 444, 8, 100.f, 110.f, 1.f, 2.f, 0.05f, 30.f), "overwrite");
  expect(kept.timestamp_ns == 111 && kept.left[0] == 1, "copy owns old frame");

  std::atomic<bool> run{true};
  std::atomic<int> nread{0};
  std::atomic<int> bad{0};
  std::thread wt([&] {
    std::vector<uint8_t> a(4, 3);
    std::vector<uint8_t> b(4, 4);
    uint64_t id = 0;
    while (run.load()) {
      writer.write(a.data(), b.data(), 2, 2, 2, static_cast<int64_t>(id), id, id,
        1.f, 1.f, 0.f, 0.f, 0.05f, 30.f);
      ++id;
    }
  });
  std::thread rt([&] {
    uint64_t seq = 0;
    composite_sensing::StereoPairShm::Copy c;
    while (run.load()) {
      if (reader.read_latest(seq, c)) {
        seq = c.seq;
        nread.fetch_add(1);
        // seq 1 and 2 are the scripted writes above (timestamps are not frame ids).
        if (c.seq > 2 && c.timestamp_ns != static_cast<int64_t>(c.frame_id)) {
          bad.fetch_add(1);
        }
      }
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  run = false;
  wt.join();
  rt.join();
  expect(nread.load() > 0, "reader saw frames before join");
  expect(bad.load() == 0, "live stamp");
  shm_unlink(name.c_str());
}

}  // namespace

int main()
{
  test_depth();
  test_shm_stamp_and_shutdown();
  if (fails) {
    std::cerr << fails << " failed\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
