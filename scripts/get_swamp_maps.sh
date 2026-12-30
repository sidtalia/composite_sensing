#!/bin/bash
# get_swamp_maps.sh DEST [nw|ne|trailm|trails ...]: example maps for mesh_pf_node, from the GitHub release.
set -euo pipefail
dest=${1:?usage: get_swamp_maps.sh DEST [nw|ne|trailm|trails ...]}; shift
[ $# -gt 0 ] || set -- nw ne trailm trails
url=${SWAMP_MAPS_URL:-https://github.com/sidtalia/composite_sensing/releases/download/swamp-maps-v1}
sums="fc6fbdaec4404cc6894cbebb6713dc7bb27e4493acf6746c0d26f4c4141d5890  pf_swamp_nw.ply
246a26695ccd4866df0d19271091c58ca5ef98e304bbbf22093608b2c24dc2a9  pf_swamp_nw.traversable
69eb72b2991b3284641fef1fc81ebe06cb01375ea16ac112031d2eef56d7a97b  pf_swamp_ne.ply
a93cfb67ee6c8c9b3168399f9548f1a371a8b87d347b7e34721e755a654dd3b6  pf_swamp_ne.traversable
e1e68a983892cc1f9e3938735ec09fb01006779ec43134fc852eb9953c3f2a83  pf_swamp_trailm.ply
f2e7001b76fb264b86dc48835dee33c97549be6e0122d0bbd4bed6dd7a5d1960  pf_swamp_trailm.traversable
da0bfcf22c078ddfcd47f44938a5d3932e26350d1b20a8998d9ce8cefb3e68bf  pf_swamp_trails.ply
efaa222742954a86fc41ea00a205055aac8001dbccbfcfe2e9d26e281eef0b7a  pf_swamp_trails.traversable"
mkdir -p "$dest"; cd "$dest"
for m in "$@"; do
  for f in "pf_swamp_$m.ply" "pf_swamp_$m.traversable"; do
    [ -e "$f" ] || { curl -fL "$url/$f.zst" | zstd -dqf -o "$f.part" && mv "$f.part" "$f"; }
    grep "  $f\$" <<< "$sums" | sha256sum -c -
  done
done
