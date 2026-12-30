#pragma once

#include <cctype>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace composite_sensing {

inline std::string stereo_shm_name(const std::string & camera)
{
  std::string name = "/hound_stereo_";
  for (unsigned char c : camera) {
    name.push_back((std::isalnum(c) || c == '_') ? static_cast<char>(c) : '_');
  }
  return name;
}

/**
 * Latest rectified mono8 stereo pair, one slot, cross-process.
 * Lock is held only for the copy. Inference keeps the Copy, not the lock.
 * ponytail: one slot. A short queue only if the stale-frame counter says so.
 */
class StereoPairShm
{
public:
  static constexpr int kMaxW = 1280;
  static constexpr int kMaxH = 800;

  struct Layout {
    uint64_t magic;  // set last by the first create()
    pthread_mutex_t mu;
    uint64_t seq{0};
    int64_t timestamp_ns{0};
    int64_t ros_stamp_ns{0};
    uint64_t frame_id{0};
    int32_t width{0};
    int32_t height{0};
    int32_t stride{0};
    float fx{0.f};
    float fy{0.f};
    float cx{0.f};
    float cy{0.f};
    float baseline_m{0.f};
    float nn_depth_hz{0.f};
    uint8_t left[kMaxW * kMaxH]{};
    uint8_t right[kMaxW * kMaxH]{};
  };

  struct Copy {
    int64_t timestamp_ns{0};
    int64_t ros_stamp_ns{0};
    uint64_t frame_id{0};
    uint64_t seq{0};
    int width{0};
    int height{0};
    float fx{0.f};
    float fy{0.f};
    float cx{0.f};
    float cy{0.f};
    float baseline_m{0.f};
    float nn_depth_hz{0.f};
    std::vector<uint8_t> left;
    std::vector<uint8_t> right;
  };

  StereoPairShm() = default;
  ~StereoPairShm() { close(); }

  StereoPairShm(const StereoPairShm &) = delete;
  StereoPairShm & operator=(const StereoPairShm &) = delete;

  StereoPairShm(StereoPairShm && other) noexcept
  : fd_(other.fd_), layout_(other.layout_)
  {
    other.fd_ = -1;
    other.layout_ = nullptr;
  }

  StereoPairShm & operator=(StereoPairShm && other) noexcept
  {
    if (this != &other) {
      close();
      fd_ = other.fd_;
      layout_ = other.layout_;
      other.fd_ = -1;
      other.layout_ = nullptr;
    }
    return *this;
  }

  bool create(const std::string & name) { return open_at(name, true); }
  bool open_existing(const std::string & name) { return open_at(name, false); }
  bool ok() const { return layout_ != nullptr; }

  bool write(
    const uint8_t * left, const uint8_t * right,
    int width, int height, int stride,
    int64_t timestamp_ns, int64_t ros_stamp_ns, uint64_t frame_id,
    float fx, float fy, float cx, float cy, float baseline_m, float nn_depth_hz)
  {
    if (!layout_ || !left || !right || width < 1 || height < 1 ||
      width > kMaxW || height > kMaxH)
    {
      return false;
    }
    if (stride < width) {
      stride = width;
    }
    if (!lock()) {
      return false;  // the reader is stopped: lose this frame, not the camera thread
    }
    layout_->timestamp_ns = timestamp_ns;
    layout_->ros_stamp_ns = ros_stamp_ns;
    layout_->frame_id = frame_id;
    layout_->width = width;
    layout_->height = height;
    layout_->stride = width;
    layout_->fx = fx;
    layout_->fy = fy;
    layout_->cx = cx;
    layout_->cy = cy;
    layout_->baseline_m = baseline_m;
    layout_->nn_depth_hz = nn_depth_hz;
    copy_plane(layout_->left, left, width, height, stride);
    copy_plane(layout_->right, right, width, height, stride);
    layout_->seq += 1;
    pthread_mutex_unlock(&layout_->mu);
    return true;
  }

  /** Copy the latest frame if seq changed. False if unchanged, empty or locked for 5 ms. */
  bool read_latest(uint64_t last_seq, Copy & out) const
  {
    if (!layout_) {
      return false;
    }
    if (!lock()) {
      return false;
    }
    if (layout_->seq == 0 || layout_->seq == last_seq ||
      layout_->width < 1 || layout_->height < 1)
    {
      pthread_mutex_unlock(&layout_->mu);
      return false;
    }
    Copy tmp;
    tmp.seq = layout_->seq;
    tmp.timestamp_ns = layout_->timestamp_ns;
    tmp.ros_stamp_ns = layout_->ros_stamp_ns;
    tmp.frame_id = layout_->frame_id;
    tmp.width = layout_->width;
    tmp.height = layout_->height;
    tmp.fx = layout_->fx;
    tmp.fy = layout_->fy;
    tmp.cx = layout_->cx;
    tmp.cy = layout_->cy;
    tmp.baseline_m = layout_->baseline_m;
    tmp.nn_depth_hz = layout_->nn_depth_hz;
    const size_t n = static_cast<size_t>(tmp.width) * static_cast<size_t>(tmp.height);
    tmp.left.resize(n);
    tmp.right.resize(n);
    std::memcpy(tmp.left.data(), layout_->left, n);
    std::memcpy(tmp.right.data(), layout_->right, n);
    pthread_mutex_unlock(&layout_->mu);
    out = std::move(tmp);
    return true;
  }

  void close()
  {
    if (layout_) {
      munmap(layout_, sizeof(Layout));
      layout_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

private:
  static constexpr uint64_t kMagic = 0x3253544552454F50ULL;  // change with Layout

  /** False after 5 ms. When the other process died inside, its half-written frame is dropped. */
  bool lock() const
  {
    timespec t{};
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_nsec += 5000000;
    if (t.tv_nsec >= 1000000000) {
      t.tv_nsec -= 1000000000;
      ++t.tv_sec;
    }
    const int rc = pthread_mutex_timedlock(&layout_->mu, &t);
    if (rc == EOWNERDEAD) {
      pthread_mutex_consistent(&layout_->mu);
      layout_->width = 0;
      return true;
    }
    return rc == 0;
  }

  static void copy_plane(
    uint8_t * dst, const uint8_t * src, int width, int height, int stride)
  {
    if (stride == width) {
      std::memcpy(dst, src, static_cast<size_t>(width) * static_cast<size_t>(height));
      return;
    }
    for (int y = 0; y < height; ++y) {
      std::memcpy(
        dst + static_cast<size_t>(y) * width,
        src + static_cast<size_t>(y) * stride, width);
    }
  }

  bool open_at(const std::string & name, bool create)
  {
    close();
    const int flags = create ? (O_RDWR | O_CREAT) : O_RDWR;
    fd_ = ::shm_open(name.c_str(), flags, 0666);
    if (fd_ < 0) {
      return false;
    }
    if (create) {
      if (::ftruncate(fd_, static_cast<off_t>(sizeof(Layout))) != 0) {
        close();
        return false;
      }
    } else {
      struct stat st {};
      if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Layout))) {
        close();
        return false;
      }
    }
    void * p = ::mmap(nullptr, sizeof(Layout), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
      close();
      return false;
    }
    layout_ = static_cast<Layout *>(p);
    // A camera node that restarts takes the segment as it is: the depth node may hold the lock right now.
    const bool made = __atomic_load_n(&layout_->magic, __ATOMIC_ACQUIRE) == kMagic;
    if (!create && !made) {
      close();
      return false;
    }
    if (create && !made) {
      pthread_mutexattr_t attr;
      pthread_mutexattr_init(&attr);
      pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
      pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
      pthread_mutex_init(&layout_->mu, &attr);
      pthread_mutexattr_destroy(&attr);
      layout_->seq = 0;
      __atomic_store_n(&layout_->magic, kMagic, __ATOMIC_RELEASE);
    }
    return true;
  }

  int fd_{-1};
  Layout * layout_{nullptr};
};

}  // namespace composite_sensing
