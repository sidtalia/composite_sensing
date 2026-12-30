#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "composite_sensing/disparity_to_depth.hpp"
#include "composite_sensing/stereo_depth_backend.hpp"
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

// The left columns see things the right camera cannot: a match beyond its first column is made up.
void test_left_edge()
{
  const std::vector<float> disp(20, 10.f);
  std::vector<float> z(20);
  composite_sensing::row_to_depth(disp.data(), 20, 100.f, 0.05f, 192.f, z.data());
  expect(std::isnan(z[0]) && std::isnan(z[9]), "no depth left of the disparity");
  expect(std::fabs(z[10] - 0.5f) < 1e-6f && std::fabs(z[19] - 0.5f) < 1e-6f, "depth from there on");
}

void test_rate()
{
  // 30 Hz frames, 4 ms of jitter either way.
  const auto taken = [](double out_hz) {
      composite_sensing::RateGate gate;
      int n = 0;
      for (int i = 0; i < 300; ++i) {
        const int64_t stamp = 1000000000LL + i * 33333333LL + (i % 2 ? 4000000 : -4000000);
        n += gate.due(stamp, static_cast<int64_t>(1e9 / out_hz));
      }
      return n;
    };
  expect(taken(30.0) == 300, "30 Hz takes every frame");
  expect(std::abs(taken(15.0) - 150) <= 1, "15 Hz takes half");
  expect(std::abs(taken(10.0) - 100) <= 1, "10 Hz takes a third");
  composite_sensing::RateGate gate;
  gate.due(5000000000000LL, 100000000);
  expect(gate.due(1000000000LL, 100000000), "the clock was set back");
}

// The lock must survive a process that dies holding it, and not wait for one that is stopped.
void test_shm_dead_and_stopped()
{
  const std::string name = "/hound_stereo_test_dead";
  shm_unlink(name.c_str());
  composite_sensing::StereoPairShm writer;
  expect(writer.create(name), "create");
  std::vector<uint8_t> px(4, 1);
  const auto write = [&](composite_sensing::StereoPairShm & w) {
      return w.write(px.data(), px.data(), 2, 2, 2, 1, 1, 1, 1.f, 1.f, 0.f, 0.f, 0.05f, 30.f);
    };
  expect(write(writer), "write");
  // A second view of the segment, to take the lock by hand.
  const int fd = ::shm_open(name.c_str(), O_RDWR, 0);
  auto * raw = static_cast<composite_sensing::StereoPairShm::Layout *>(::mmap(
    nullptr, sizeof(composite_sensing::StereoPairShm::Layout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  composite_sensing::StereoPairShm reader;
  composite_sensing::StereoPairShm::Copy copy;
  expect(reader.open_existing(name), "open");

  pid_t pid = ::fork();
  if (pid == 0) {
    pthread_mutex_lock(&raw->mu);
    ::_exit(0);
  }
  ::waitpid(pid, nullptr, 0);
  expect(!reader.read_latest(0, copy), "a frame left by a dead writer is dropped");
  expect(write(writer) && reader.read_latest(0, copy), "and the next one passes");

  int ready[2];
  expect(::pipe(ready) == 0, "pipe");
  pid = ::fork();
  if (pid == 0) {
    pthread_mutex_lock(&raw->mu);
    (void)!::write(ready[1], "x", 1);
    ::pause();
    ::_exit(0);
  }
  char c;
  expect(::read(ready[0], &c, 1) == 1, "child has the lock");
  const auto t0 = std::chrono::steady_clock::now();
  expect(!write(writer), "write gives up");
  composite_sensing::StereoPairShm again;
  expect(again.create(name) && !write(again), "a restarted camera node leaves the lock alone");
  expect(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200), "in time");
  ::kill(pid, SIGKILL);
  ::waitpid(pid, nullptr, 0);
  expect(write(again) && reader.read_latest(0, copy), "and goes on after it");
  shm_unlink(name.c_str());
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
  test_left_edge();
  test_rate();
  test_shm_dead_and_stopped();
  test_shm_stamp_and_shutdown();
  if (fails) {
    std::cerr << fails << " failed\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
