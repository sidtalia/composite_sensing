#include "composite_sensing/traversable.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace composite_sensing
{

std::vector<SurfaceCell> surface_cells(
  VulkanMeshRaycaster & map, const std::array<double, 6> & bb, double g, double max_slope_deg,
  double clearance_m)
{
  const size_t nx = grid_nx(bb, g);
  const size_t total = nx * (static_cast<size_t>((bb[4] - bb[1]) / g) + 1);
  const auto ztop = static_cast<float>(bb[5]);
  const double min_nz = std::cos(max_slope_deg * M_PI / 180.0);
  constexpr int kMaxLevels = 32;
  constexpr float kStep = 0.02f;
  constexpr size_t kChunk = 1u << 18;
  std::vector<SurfaceCell> cells;
  std::vector<Ray> rays;
  std::vector<size_t> column;
  std::vector<HitPlane> hits;
  std::vector<float> z_above;  // z of the last surface hit in each active column
  std::vector<float> z_low(total, ztop);
  for (size_t done = 0; done < total; done += kChunk) {
    size_t n = std::min(kChunk, total - done);
    rays.resize(n);
    column.resize(n);
    z_above.assign(n, ztop);
    for (size_t k = 0; k < n; ++k) {
      const size_t i = done + k;
      column[k] = i;
      rays[k] = {
        static_cast<float>(bb[0] + g * static_cast<double>(i % nx)),
        static_cast<float>(bb[1] + g * static_cast<double>(i / nx)), ztop, 0.f,
        0.f, 0.f, -1.f, static_cast<float>(bb[5] - bb[2])};
    }
    for (int level = 0; level < kMaxLevels && n > 0; ++level) {
      hits.resize(n);
      map.batchIntersectPlane(rays.data(), hits.data(), n);
      size_t m = 0;
      for (size_t k = 0; k < n; ++k) {
        const HitPlane & h = hits[k];
        if (!h.hit) {
          continue;
        }
        const float zh = rays[k].oz - h.t;
        z_low[column[k]] = zh;
        if (h.nz >= min_nz && (level == 0 || z_above[k] - zh >= static_cast<float>(clearance_m))) {
          cells.push_back(
            {column[k], h.prim, level > 0, false, Eigen::Vector3d(rays[k].ox, rays[k].oy, zh),
              Eigen::Vector3d(h.nx, h.ny, h.nz)});
        }
        const float left = rays[k].tmax - h.t - kStep;
        if (left <= 0.f) {
          continue;
        }
        rays[m] = rays[k];
        rays[m].oz = zh - kStep;
        rays[m].tmax = left;
        column[m] = column[k];
        z_above[m] = zh;
        ++m;
      }
      n = m;
    }
  }
  for (auto & c : cells) {
    c.lowest = c.p.z() - z_low[c.column] < 1.0;
  }
  return cells;
}

std::vector<uint8_t> label_traversable(
  const TriangleMesh & mesh, VulkanMeshRaycaster & map, const TraversableParams & prm)
{
  std::array<double, 6> bb;
  for (size_t a = 0; a < 3; ++a) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (size_t i = a; i < mesh.vertices.size(); i += 3) {
      lo = std::min(lo, static_cast<double>(mesh.vertices[i]));
      hi = std::max(hi, static_cast<double>(mesh.vertices[i]));
    }
    bb[a] = lo - (a == 2 ? 1.0 : 0.0);
    bb[a + 3] = hi + (a == 2 ? 1.0 : 0.0);
  }
  std::vector<SurfaceCell> cells =
    surface_cells(map, bb, prm.grid_m, prm.max_slope_deg, prm.clearance_m);
  std::sort(
    cells.begin(), cells.end(), [](const SurfaceCell & a, const SurfaceCell & b) {
      return a.column < b.column;
    });
  const size_t nx = grid_nx(bb, prm.grid_m);
  const size_t ny = static_cast<size_t>((bb[4] - bb[1]) / prm.grid_m) + 1;
  std::vector<size_t> first(nx * ny + 1, 0);  // cells of column c: first[c] .. first[c + 1]
  for (const auto & c : cells) {
    ++first[c.column + 1];
  }
  std::partial_sum(first.begin(), first.end(), first.begin());

  // Neighbours at nearly the same height, with no wall between them at body height.
  std::vector<std::pair<uint32_t, uint32_t>> edges;
  std::vector<Ray> rays;
  constexpr double kBodyM = 0.3;
  constexpr double kOver = 0.02;  // rays overlap, or a wall exactly on a grid line is missed by both
  for (size_t i = 0; i < cells.size(); ++i) {
    const size_t c = cells[i].column;
    for (const size_t next : {c + 1, c + nx}) {
      if (next >= nx * ny || (next == c + 1 && next % nx == 0)) {
        continue;
      }
      for (size_t j = first[next]; j < first[next + 1]; ++j) {
        Eigen::Vector3d d = cells[j].p - cells[i].p;
        if (std::abs(d.z()) > prm.max_step_m) {
          continue;
        }
        const double len = d.norm();
        d /= len;
        edges.emplace_back(static_cast<uint32_t>(i), static_cast<uint32_t>(j));
        const Eigen::Vector3f o =
          (cells[i].p - kOver * d + Eigen::Vector3d(0.0, 0.0, kBodyM)).cast<float>();
        rays.push_back(
          {o.x(), o.y(), o.z(), 0.f, static_cast<float>(d.x()), static_cast<float>(d.y()),
            static_cast<float>(d.z()), static_cast<float>(len + 2.0 * kOver)});
      }
    }
  }
  std::vector<Hit> hits(rays.size());
  constexpr size_t kChunk = 1u << 18;
  for (size_t k = 0; k < rays.size(); k += kChunk) {
    map.batchIntersect(rays.data() + k, hits.data() + k, std::min(kChunk, rays.size() - k));
  }

  std::vector<uint32_t> parent(cells.size());
  std::iota(parent.begin(), parent.end(), 0u);
  const auto root = [&parent](uint32_t i) {
      while (parent[i] != i) {
        i = parent[i] = parent[parent[i]];
      }
      return i;
    };
  for (size_t k = 0; k < edges.size(); ++k) {
    if (!hits[k].hit) {
      parent[root(edges[k].first)] = root(edges[k].second);
    }
  }
  std::vector<char> keep(cells.size(), 0);
  if (prm.seeds.empty()) {
    for (const bool sky : {true, false}) {
      std::vector<size_t> area(cells.size(), 0);
      for (uint32_t i = 0; i < cells.size(); ++i) {
        area[root(i)] += cells[i].lowest && !(sky && cells[i].covered);
      }
      const auto best = std::max_element(area.begin(), area.end());
      if (best != area.end() && *best > 0) {
        keep[static_cast<size_t>(best - area.begin())] = 1;
        break;
      }
    }
  }
  for (const auto & s : prm.seeds) {
    size_t best = cells.size();
    double best_d = 1.0;
    for (size_t i = 0; i < cells.size(); ++i) {
      const double d = (cells[i].p - s).norm();
      if (d < best_d) {
        best = i;
        best_d = d;
      }
    }
    if (best == cells.size()) {
      throw std::runtime_error("no drivable surface within 1 m of a seed point");
    }
    keep[root(static_cast<uint32_t>(best))] = 1;
  }

  // Say what was taken: the one thing to check by eye.
  for (uint32_t r = 0; r < cells.size(); ++r) {
    if (!keep[r]) {
      continue;
    }
    Eigen::Vector3d lo = cells[r].p;
    Eigen::Vector3d hi = lo;
    size_t n = 0;
    for (uint32_t i = 0; i < cells.size(); ++i) {
      if (root(i) == r) {
        lo = lo.cwiseMin(cells[i].p);
        hi = hi.cwiseMax(cells[i].p);
        ++n;
      }
    }
    std::fprintf(
      stderr, "drivable surface: %.0f m2, x %.1f..%.1f y %.1f..%.1f z %.1f..%.1f (mesh z %.1f..%.1f)\n",
      static_cast<double>(n) * prm.grid_m * prm.grid_m, lo.x(), hi.x(), lo.y(), hi.y(), lo.z(), hi.z(),
      bb[2] + 1.0, bb[5] - 1.0);
  }

  // A triangle goes by the grid points on it; one that no grid point hit goes by the nearest column.
  const size_t n_tri = mesh.triangle_count();
  std::vector<uint32_t> good(n_tri, 0);
  std::vector<uint32_t> all(n_tri, 0);
  for (uint32_t i = 0; i < cells.size(); ++i) {
    ++all[cells[i].prim];
    good[cells[i].prim] += keep[root(i)];
  }
  std::vector<uint8_t> out(n_tri, 0);
  const double min_nz = std::cos(prm.max_slope_deg * M_PI / 180.0);
  for (size_t t = 0; t < n_tri; ++t) {
    if (all[t] > 0) {
      out[t] = 2 * good[t] >= all[t];
      continue;
    }
    Eigen::Vector3d v[3];
    for (size_t a = 0; a < 3; ++a) {
      const float * p = &mesh.vertices[3 * static_cast<size_t>(mesh.indices[3 * t + a])];
      v[a] = Eigen::Vector3d(p[0], p[1], p[2]);
    }
    const Eigen::Vector3d n = (v[1] - v[0]).cross(v[2] - v[0]);
    if (std::abs(n.z()) < min_nz * n.norm()) {
      continue;
    }
    const Eigen::Vector3d c = (v[0] + v[1] + v[2]) / 3.0;
    const size_t col =
      std::min(ny - 1, static_cast<size_t>(std::lround((c.y() - bb[1]) / prm.grid_m))) * nx +
      std::min(nx - 1, static_cast<size_t>(std::lround((c.x() - bb[0]) / prm.grid_m)));
    for (size_t j = first[col]; j < first[col + 1]; ++j) {
      if (std::abs(cells[j].p.z() - c.z()) <= prm.max_step_m && keep[root(static_cast<uint32_t>(j))]) {
        out[t] = 1;
      }
    }
  }
  return out;
}

std::string traversable_path(const std::string & mesh_path)
{
  return mesh_path.substr(0, mesh_path.find_last_of('.')) + ".traversable";
}

std::vector<uint8_t> load_traversable(const std::string & mesh_path, size_t n)
{
  const std::string path = traversable_path(mesh_path);
  const std::string how = "; make it with: ros2 run composite_sensing make_traversable " + mesh_path;
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("no " + path + how);
  }
  const std::vector<uint8_t> out((std::istreambuf_iterator<char>(f)), {});
  if (out.size() != n) {
    throw std::runtime_error(
      path + " is for another mesh (" + std::to_string(out.size()) + " triangles, the mesh has " +
      std::to_string(n) + ")" + how);
  }
  return out;
}

}  // namespace composite_sensing
