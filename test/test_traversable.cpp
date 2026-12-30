// The ground around a building must be found without names in the mesh: not its roof, though that is bigger,
// not its closed inside, not a ledge above the step height. A seed inside the building selects that floor.
#include <cstdio>

#include "composite_sensing/traversable.hpp"

using composite_sensing::TriangleMesh;

namespace
{

// Rectangle a, a+u, a+u+v, a+v as two triangles. Returns the index of the first.
size_t quad(TriangleMesh & m, Eigen::Vector3f a, Eigen::Vector3f u, Eigen::Vector3f v)
{
  const auto n = static_cast<uint32_t>(m.vertices.size() / 3);
  for (const Eigen::Vector3f & p : {a, Eigen::Vector3f(a + u), Eigen::Vector3f(a + u + v), Eigen::Vector3f(a + v)}) {
    m.vertices.insert(m.vertices.end(), {p.x(), p.y(), p.z()});
  }
  m.indices.insert(m.indices.end(), {n, n + 1, n + 2, n, n + 2, n + 3});
  return m.triangle_count() - 2;
}

}  // namespace

int main()
{
  using V = Eigen::Vector3f;
  TriangleMesh m;
  // Ground strips around a 20 x 20 m building, 3 m wide: 276 m2 against 400 m2 of roof.
  const size_t ground = quad(m, V(-3, -3, 0), V(26, 0, 0), V(0, 3, 0));
  quad(m, V(-3, 20, 0), V(26, 0, 0), V(0, 3, 0));
  quad(m, V(-3, 0, 0), V(3, 0, 0), V(0, 20, 0));
  const size_t ground_far = quad(m, V(20, 0, 0), V(3, 0, 0), V(0, 20, 0));
  const size_t inside = quad(m, V(0, 0, 0), V(20, 0, 0), V(0, 20, 0));
  const size_t roof = quad(m, V(0, 0, 5), V(20, 0, 0), V(0, 20, 0));
  const size_t wall = quad(m, V(0, 0, 0), V(20, 0, 0), V(0, 0, 5));
  quad(m, V(0, 20, 0), V(20, 0, 0), V(0, 0, 5));
  quad(m, V(0, 0, 0), V(0, 20, 0), V(0, 0, 5));
  quad(m, V(20, 0, 0), V(0, 20, 0), V(0, 0, 5));
  const size_t ledge = quad(m, V(23, -3, 0.5), V(4, 0, 0), V(0, 26, 0));
  const size_t curb = quad(m, V(-6, -3, 0.1), V(3, 0, 0), V(0, 26, 0));

  const auto map = composite_sensing::VulkanMeshRaycaster::create(m);
  composite_sensing::TraversableParams prm;
  const auto t = composite_sensing::label_traversable(m, *map, prm);
  prm.seeds = {{10.0, 10.0, 0.0}};
  const auto s = composite_sensing::label_traversable(m, *map, prm);
  const auto both = [](const std::vector<uint8_t> & v, size_t i) {return v[i] + v[i + 1];};
  const bool ok = both(t, ground) == 2 && both(t, ground_far) == 2 && both(t, curb) == 2 &&
    both(t, inside) == 0 && both(t, roof) == 0 && both(t, wall) == 0 && both(t, ledge) == 0 &&
    both(s, inside) == 2 && both(s, ground) == 0 && both(s, roof) == 0;
  std::printf(
    "traversable: ground %d %d curb %d inside %d roof %d wall %d ledge %d; seeded: inside %d ground %d -> %s\n",
    both(t, ground), both(t, ground_far), both(t, curb), both(t, inside), both(t, roof), both(t, wall),
    both(t, ledge), both(s, inside), both(s, ground), ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
