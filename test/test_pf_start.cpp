// A global start must cover every floor evenly, with all headings everywhere, and only on drivable ground.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "composite_sensing/mushr_pf_general_backend.hpp"

int main()
{
  // Ground 20 x 20 m, a second floor 3 m above its x < 10 half, and a 5 x 20 m strip that is not drivable.
  const auto dir = std::filesystem::temp_directory_path() / "test_pf_start";
  std::filesystem::create_directories(dir);
  std::ofstream obj(dir / "map.obj");
  int n = 0;
  const auto quad = [&](double x0, double x1, double z) {
      obj << "v " << x0 << " 0 " << z << "\nv " << x1 << " 0 " << z << "\nv " << x1 << " 20 " << z << "\nv " << x0 <<
        " 20 " << z << "\nf " << n + 1 << " " << n + 2 << " " << n + 3 << "\nf " << n + 1 << " " << n + 3 << " " <<
        n + 4 << "\n";
      n += 4;
    };
  quad(0, 20, 0);
  quad(0, 10, 3);
  quad(20, 25, 0);
  obj.close();
  std::ofstream(dir / "map.traversable", std::ios::binary) << std::string("\1\1\1\1\0\0", 6);

  composite_sensing::MeshLocalizerConfig cfg;
  cfg.map_file = (dir / "map.obj").string();
  cfg.max_ray_range_m = 70.0;
  cfg.init_bb = {-5, -5, -1, 30, 25, 6};
  composite_sensing::MushrPfGeneralBackend pf;
  pf.configure(cfg);
  pf.global_init();
  const size_t count = pf.particle_count();
  std::vector<float> p;
  pf.snapshot(count, p);

  // 8 squares per floor area (5 x 10 m; ground 8, upper floor 4) x 8 headings.
  double bin[12][8] = {};
  bool on_ground = true;
  for (size_t i = 0; i < count; ++i) {
    const float x = p[4 * i], y = p[4 * i + 1], z = p[4 * i + 2], yaw = p[4 * i + 3];
    on_ground &= x > -0.2f && x < 20.2f && y > -0.2f && y < 20.2f;
    const int c = std::min(3, std::max(0, static_cast<int>(x / 5))) + (y > 10 ? 4 : 0);
    const int cell = z > 2 ? 8 + c % 4 % 2 + (y > 10 ? 2 : 0) : c;
    ++bin[cell][std::min(7, static_cast<int>((yaw + M_PI) / (M_PI / 4)))];
  }
  const double want = static_cast<double>(count) / (12 * 8);
  double worst = 0;
  for (const auto & row : bin) {
    for (const double b : row) {
      worst = std::max(worst, std::abs(b / want - 1.0));
    }
  }
  const bool ok = count == static_cast<size_t>(cfg.mushr.init_samples) && on_ground && worst < 0.1;
  std::printf("pf start: %zu samples, on drivable ground %d, worst bin %.1f%% off -> %s\n", count, on_ground,
    100 * worst, ok ? "ok" : "FAILED");
  std::filesystem::remove_all(dir);
  return ok ? 0 : 1;
}
