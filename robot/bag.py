"""Write a ROS 2 recording and verify each timestamp, joint angle and accepted point."""

import json
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

base = Path("results/bench_ros2")
store = get_typestore(Stores.ROS2_HUMBLE)
types = store.types
joint = "sensor_msgs/msg/JointState"
point = "geometry_msgs/msg/PointStamped"
status = "std_msgs/msg/String"
start = 1_700_000_000_000_000_000


def messages(frames):
    for f in frames:
        stamp = start + f["ms"] * 1000000
        header = types["std_msgs/msg/Header"](
            types["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9)), "virtual_bench"
        )
        yield (
            stamp,
            "joints",
            types[joint](
                header,
                ["yaw", "shoulder", "elbow"],
                np.array(f["joints"]),
                np.array([], float),
                np.array([], float),
            ),
        )
        yield stamp, "status", types[status](f["gate"])
        if f["gate"] == "Accepted":
            p = types["geometry_msgs/msg/Point"](*(np.array(f["estimated"]) / 1000))
            yield stamp, "estimate", types[point](header, p)


def write(frames, path):
    with Writer(path, version=8) as w:
        topics = {
            name: w.add_connection("/cortexframe_sim/" + name, msg, typestore=store)
            for name, msg in [
                ("joints", joint),
                ("estimate", point),
                ("status", status),
            ]
        }
        for ts, name, obj in messages(frames):
            w.write(topics[name], ts, store.serialize_cdr(obj, obj.__msgtype__))


def verify(frames, path):
    expected = {
        (ts, "/cortexframe_sim/" + name): msg for ts, name, msg in messages(frames)
    }
    count = 0
    with Reader(path) as r:
        for conn, ts, raw in r.messages():
            msg = store.deserialize_cdr(raw, conn.msgtype)
            ref = expected.pop((ts, conn.topic))
            if conn.msgtype == joint:
                np.testing.assert_array_equal(ref.position, msg.position)
                assert ref.name == msg.name and ref.header == msg.header
            else:
                assert ref == msg
            count += 1
    assert not expected
    return count


if __name__ == "__main__":
    frames = json.loads(Path("results/trace.json").read_text())["frames"]
    if not base.exists():
        write(frames, base)
    print(verify(frames, base), "messages verified")
