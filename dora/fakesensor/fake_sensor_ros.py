#!/usr/bin/env python3
"""Fake sensor for the ROS mesh_pf_node: plays a timeline.py scenario on ROS topics, lockstep, and records the answers.

usage (sourced ROS env, mesh_pf_node running with use_sim_time and the params from timeline.params):
  fake_sensor_ros.py INPUTS.npz SCENARIO OUT.npz [--pose-timeout-s 0.4]
Per cloud: /tf samples first (then a short settle), the cloud, then wait for /localization/mesh_pose with that stamp
(or the timeout: the node dropped the cloud), then for the node's map<-odom on /tf_static."""
import argparse
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, Empty
from tf2_msgs.msg import TFMessage

import timeline as tl

ap = argparse.ArgumentParser()
ap.add_argument("inputs"), ap.add_argument("scenario"), ap.add_argument("out")
ap.add_argument("--pose-timeout-s", type=float, default=0.4)
ap.add_argument("--map-odom-timeout-s", type=float, default=0.2)
ap.add_argument("--settle-s", type=float, default=0.03)
a = ap.parse_args()
inp = dict(np.load(a.inputs))


def t_msg(ns):
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def ts(parent, child, ns, p7):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = t_msg(ns), parent, child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (float(v) for v in p7[:3])
    m.transform.rotation.w, m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z = (float(v) for v in p7[3:])
    return m


def cloud_msg(ns, pts, frame):
    m = PointCloud2()
    m.header.stamp, m.header.frame_id = t_msg(ns), frame
    m.height, m.width = 1, len(pts)
    m.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1) for k, n in enumerate("xyz")]
    m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 12, 12 * len(pts), True
    m.data = np.ascontiguousarray(pts, np.float32).tobytes()
    return m


rclpy.init()
node = rclpy.create_node("mesh_pf_fake_sensor")
latch = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
latch1 = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
pub_clock = node.create_publisher(Clock, "/clock", 10)
pub_tf = node.create_publisher(TFMessage, "/tf", 100)
pub_tfs = node.create_publisher(TFMessage, "/tf_static", latch)
pub_cloud = node.create_publisher(PointCloud2, "/livox/cloud", 10)
pub_trig = node.create_publisher(Empty, "/aruco_registration/trigger", 10)
pub_hunt = node.create_publisher(Bool, "/aruco_registration/hunting", latch1)
pub_mo = node.create_publisher(PoseStamped, "/aruco_registration/map_odom", latch1)

lock = threading.Lock()
poses, map_odoms = {}, []          # stamp -> (pose, cov); list of map<-odom (arrival order)


def on_pose(m):
    s = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
    p, o = m.pose.pose.position, m.pose.pose.orientation
    with lock:
        poses[s] = (np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w]), np.array(m.pose.covariance, np.float64))


def on_tf_static(m):
    for t in m.transforms:
        if t.header.frame_id == "map" and t.child_frame_id == "odom":
            T, R = t.transform.translation, t.transform.rotation
            with lock:
                map_odoms.append(np.array([T.x, T.y, T.z, R.x, R.y, R.z, R.w]))


node.create_subscription(PoseWithCovarianceStamped, "/localization/mesh_pose", on_pose, 10)
node.create_subscription(TFMessage, "/tf_static", on_tf_static, latch)
ex = MultiThreadedExecutor()
ex.add_node(node)
threading.Thread(target=ex.spin, daemon=True).start()

t_wait = time.time()
while pub_cloud.get_subscription_count() == 0:
    if time.time() - t_wait > 120:
        raise SystemExit("mesh_pf_node never subscribed to /livox/cloud")
    time.sleep(0.1)
time.sleep(1.0)                                    # tf listener / aruco subscriptions up as well

now = 0
results = {}
n_static = 0                                        # our own /tf_static messages, to tell them from the node's
for k, step in enumerate(tl.steps(inp, a.scenario)):
    kind, arg = step
    s = tl.stamp_of(inp, step)
    if s is not None:
        now = max(now, s)
        pub_clock.publish(Clock(clock=t_msg(now)))
    if kind == "odom":
        pub_tf.publish(TFMessage(transforms=[ts("odom", "base_link", s, inp["odom_pose"][arg])]))
        time.sleep(0.002)
    elif kind == "seed_tf":
        pub_tfs.publish(TFMessage(transforms=[ts(tl.SCENARIOS[a.scenario]["params"]["init_tf_parent"], "odom", 0, arg)]))
        time.sleep(0.2)
    elif kind == "hunting":
        pub_clock.publish(Clock(clock=t_msg(now)))
        time.sleep(0.02)
        pub_hunt.publish(Bool(data=bool(arg)))
        if not arg:
            # Hunt done -> try_seed(now()) -> lookupTransform(seed TF, timeout 0.05 s). With use_sim_time a frozen
            # /clock never lets that timeout expire, so the callback would block the executor until a later step moves
            # the clock (live: 50 ms of wall time). Move sim time by 60 ms so it expires as it would live; the seed
            # still uses the now() taken at callback entry.
            time.sleep(0.05)
            now += 60_000_000
            pub_clock.publish(Clock(clock=t_msg(now)))
        time.sleep(0.2)
    elif kind == "map_odom":
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = t_msg(now), "map"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in arg[:3])
        m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = (float(v) for v in arg[3:])
        pub_mo.publish(m)
        time.sleep(0.2)
    elif kind == "trigger":
        pub_trig.publish(Empty())
        time.sleep(0.2)
    elif kind == "cloud":
        time.sleep(a.settle_s)
        with lock:
            n_mo = len(map_odoms)
        pub_cloud.publish(cloud_msg(s, inp["cloud_pts"][arg], str(inp["lidar_frame"])))
        t0 = time.time()
        got = None
        while time.time() - t0 < a.pose_timeout_s:
            with lock:
                got = poses.get(s)
            if got is not None:
                break
            time.sleep(0.002)
        r = {}
        if got is not None:
            r["pose"], r["cov"] = got
            t1 = time.time()
            while time.time() - t1 < a.map_odom_timeout_s:
                with lock:
                    if len(map_odoms) > n_mo:
                        r["map_odom"] = map_odoms[-1]
                        break
                time.sleep(0.002)
        results[s] = r
        if arg % 25 == 0:
            print(f"[fake_ros] scan {arg}: pose {'yes' if got is not None else 'no'}", flush=True)

tl.record(a.out, inp["cloud_stamp_ns"], results)
print(f"[fake_ros] {a.out}: poses {sum(1 for r in results.values() if 'pose' in r)} / {len(results)}", flush=True)
ex.shutdown()
rclpy.shutdown()
