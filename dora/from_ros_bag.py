#!/usr/bin/env python3
"""Turn the sensor topics of a ROS bag into a recording for play.py.

  from_ros_bag.py BAG OUT_DIR [--lidar ID] [--cameras NAME[=ID] ...] [--fcu ID]

ID is the node's id in the dataflow (default: lidar, and the camera's own name). Lidar: /livox/cloud_raw, or /livox/cloud when
the bag has only that: it is already deskewed, so give the lidar node deskew.enable false. IMU: /livox/imu. A camera:
/NAME/{color,depth}/{image_raw,image_rect_raw,camera_info}, and /NAME/{infra1,infra2} as the IR pair when the bag has them.
The flight controller: /mavlink/from (mavros_msgs/Mavlink), which only bags from mavros have."""
import argparse
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from perception_models.dora_io import encode
from recording import Writer


def ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def head(m, topic):
    return {"stamp": ns(m.header) * 1e-9, "stamp_ns": ns(m.header), "frame_id": m.header.frame_id, "topic": topic}


def image(m, dtype, channels=1):
    px = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * channels * np.dtype(dtype).itemsize]
    px = np.ascontiguousarray(px).view(dtype)
    return px.reshape(m.height, m.width, channels) if channels > 1 else px


def cloud(m, deskewed):
    at = {f.name: f.offset for f in m.fields}
    raw = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step)
    col = lambda k: np.ascontiguousarray(raw[:, at[k]:at[k] + 4]).view("<f4")[:, 0]  # noqa: E731
    t = col("time")
    body = head(m, "/livox/cloud_raw")
    if deskewed:  # stamped at the scan end, a raw cloud at its start
        body["stamp_ns"] -= round(float(np.nanmax(t)) * 1e9)
        body["stamp"] = body["stamp_ns"] * 1e-9
    return body | {"points": np.stack([col("x"), col("y"), col("z")], 1), "intensity": col("intensity"), "time": t}


def packet(m):
    """The bytes on the wire of a mavros_msgs/Mavlink."""
    payload = np.asarray(m.payload64, "<u8").tobytes()[: m.len]
    msgid = int(m.msgid).to_bytes(3, "little")
    head = bytes([m.magic, m.len, m.incompat_flags, m.compat_flags, m.seq, m.sysid, m.compid]) + msgid \
        if m.magic == 0xFD else bytes([m.magic, m.len, m.seq, m.sysid, m.compid]) + msgid[:1]
    return head + payload + int(m.checksum).to_bytes(2, "little") + bytes(m.signature if m.incompat_flags & 1 else [])


def lens(info):
    d = list(info.d)[:5] + [0.0] * (5 - len(info.d))
    return np.array([info.k[0], info.k[4], info.k[2], info.k[5], *d], np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("out")
    ap.add_argument("--lidar", default="lidar")
    ap.add_argument("--cameras", nargs="*", default=[])
    ap.add_argument("--fcu", default="fcu")
    a = ap.parse_args()
    cams = dict((c.split("=") + [c])[:2] for c in a.cameras)
    out = Writer(a.out)
    info, last, tfs, counts = {}, {}, {}, {}
    with AnyReader([Path(a.bag)]) as bag:
        have = {c.topic for c in bag.connections}
        raw = "/livox/cloud_raw" in have
        want = {"/livox/cloud_raw" if raw else "/livox/cloud": ("cloud", None), "/livox/imu": ("imu", None),
                "/tf_static": ("tf", None), "/mavlink/from": ("mavlink", None)}
        for c in cams:
            for s, im in (("color", "image_raw"), ("depth", "image_rect_raw"), ("infra1", "image_rect_raw"),
                          ("infra2", "image_rect_raw")):
                want |= {f"/{c}/{s}/{im}": (s, c), f"/{c}/{s}/camera_info": (s + "_info", c)}

        def write(name, t, typ, body):
            out.add(name, t, encode(typ, body))
            counts[name] = counts.get(name, 0) + 1
            while out.write_next(0 if len(out.todo) < 200 else 5):
                pass

        for conn, t, data in bag.messages([c for c in bag.connections if c.topic in want]):
            (kind, cam), m = want[conn.topic], bag.deserialize(data, conn.msgtype)
            if kind == "cloud":
                write(f"{a.lidar}_lidar_raw", t, "lidar_scan", cloud(m, not raw))
            elif kind == "imu":
                v, w = m.linear_acceleration, m.angular_velocity
                write(f"{a.lidar}_imu", t, "imu", head(m, conn.topic) | {
                    "accel": np.array([v.x, v.y, v.z], np.float64), "gyro": np.array([w.x, w.y, w.z], np.float64)})
            elif kind == "mavlink":
                write(f"{a.fcu}_mavlink", t, "mavlink", {
                    "stamp_ns": ns(m.header), "msgid": int(m.msgid), "data": np.frombuffer(packet(m), np.uint8)})
            elif kind == "tf":
                new = {}
                for x in m.transforms:
                    p, q = x.transform.translation, x.transform.rotation
                    new[x.child_frame_id] = {"parent": x.header.frame_id, "child": x.child_frame_id, "stamp_ns": 0,
                                             "pose": np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z], np.float64)}
                if set(new) - set(tfs):  # sent again and again by some bags
                    tfs |= new
                    for c, i in cams.items():
                        own = [x for k, x in tfs.items() if k.startswith(c)]
                        if own:
                            write(f"{i}_static_tf", t, "static_tf", {"transforms": own})
            elif kind.endswith("_info"):
                info[cam, kind[:-5]] = m
            elif (cam, kind) not in info:
                continue  # an image before its first camera_info
            elif kind in ("infra1", "infra2"):
                last[cam, kind] = m
                l, r = last.get((cam, "infra1")), last.get((cam, "infra2"))
                if l is None or r is None or ns(l.header) != ns(r.header):
                    continue  # the other one comes later
                li, ri = info[cam, "infra1"], info[cam, "infra2"]
                write(f"{cams[cam]}_ir", t, "stereo_frame", {
                    "stamp_ns": ns(m.header), "left": image(l, "u1"), "right": image(r, "u1"), "left_lens": lens(li),
                    "right_lens": lens(ri),  # rectified pair: the right camera is only shifted, by -P[3] / fx
                    "left_to_right": np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, -ri.p[3] / ri.p[0], 0, 0], np.float64)})
            else:
                i = info[cam, kind]
                px = {"rgb": image(m, "u1", 3)} if kind == "color" else \
                    {"depth": image(m, "<u2").astype("<f4") * np.float32(0.001)}
                write(f"{cams[cam]}_{kind}_raw", t, "camera_frame", head(m, conn.topic) | {
                    "info_topic": f"/{cam}/{kind}/camera_info", "name": cam, "encoding": m.encoding,
                    "intrinsics": np.array(i.k, np.float64).reshape(3, 3), "distortion_model": i.distortion_model,
                    "distortion": np.array(i.d, np.float64)} | px)
    out.close()
    print(counts)
    if "/livox/cloud" in have and not raw:
        print("the clouds are already deskewed: give the lidar node deskew.enable false", file=sys.stderr)


if __name__ == "__main__":
    main()
