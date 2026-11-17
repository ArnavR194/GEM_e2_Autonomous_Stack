"""
Open-loop replay: what would lane pure pursuit have commanded on a recorded bag? No ROS needed.

    python3 scripts/replay_on_bag.py ../../ros_bags/track_run_1 --out /tmp/replay.csv \
        --detector enet --model ../gem_lane_detection/models/simple_enet_gray_track.pth
    python3 scripts/replay_on_bag.py ../../ros_bags/e4_run_1 --vehicle e4 --detector classical \
        --out /tmp/replay_e4.csv

Runs gem_lane_detection on every camera frame, applies the same watchdog / pure pursuit / speed
limit logic as the node, using the recorded vehicle speed, and writes one CSV row per frame:
t, lane mode, controller state, steering wheel deg, target speed, recorded speed.

Open loop: the car in the bag was driven by a person, so the commands never act on it. Use this
to check signs, jitter and lane-loss handling, not tracking performance.
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gem_lane_detection"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gem_lane_detection", "scripts"))
from gem_lane_control.pure_pursuit_core import (  # noqa: E402
    PathWatchdog, curvature_speed_limit, dead_reckon, pure_pursuit_steer)
from gem_lane_detection.classical import detect_lane_pixels  # noqa: E402
from gem_lane_detection.lane_estimator import LaneEstimator  # noqa: E402
from gem_lane_detection.undistort import Undistorter  # noqa: E402
from run_on_bag import VEHICLE_DEFAULTS, bag_camera_info  # noqa: E402

SPEED_TOPIC = "/pacmod/vehicle_speed_rpt"
# (wheelbase, rear_axle_offset, look_ahead) from config/<vehicle>_lane_pp.yaml
GEOMETRY = {"e2": (1.75, 0.87, 5.0), "e4": (2.57, 1.29, 7.5)}


def messages(bag_dir, image_topic):
    for f in sorted(glob.glob(os.path.join(bag_dir, "*.mcap"))):
        with open(f, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, msg, m in reader.iter_decoded_messages(topics=[image_topic, SPEED_TOPIC]):
                yield ch.topic, msg.log_time * 1e-9, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", choices=["classical", "enet"], default="enet")
    ap.add_argument("--model", default=os.path.join(HERE, "..", "..", "gem_lane_detection", "models",
                                                    "simple_enet_gray_track.pth"))
    ap.add_argument("--in-channels", type=int, default=1)
    ap.add_argument("--vehicle", choices=sorted(GEOMETRY), default=os.environ.get("VEHICLE_NAME", "e2"))
    ap.add_argument("--look-ahead", type=float, help="default: from <vehicle>_lane_pp.yaml")
    ap.add_argument("--desired-speed", type=float, default=1.5)
    args = ap.parse_args()
    cam = VEHICLE_DEFAULTS[args.vehicle]
    wheelbase, rear_axle_offset, look_ahead = GEOMETRY[args.vehicle]
    look_ahead = args.look_ahead if args.look_ahead is not None else look_ahead

    det_dir = os.path.join(HERE, "..", "..", "gem_lane_detection")
    with open(os.path.join(det_dir, "config", cam["bev_config"])) as f:
        bev_cfg = json.load(f)
    near = bev_cfg["bev_near"]
    # same waypoint window as the node configs (e2: 3..10 m, e4: bev_near..bev_near + 8 m)
    est = LaneEstimator(bev_cfg, min_ahead=near, max_ahead=10.0 if args.vehicle == "e2" else near + 8.0)
    undistort = Undistorter.from_camera_info(bag_camera_info(args.bag, cam["info_topic"])) \
        if cam["undistort"] else None
    if args.detector == "enet":
        import torch
        from gem_lane_detection.model_utils import load_model, inference
        dev = torch.device("cuda" if torch.cuda.is_available() else
                           "mps" if torch.backends.mps.is_available() else "cpu")
        model = load_model(args.model, args.in_channels).to(dev).eval()
        segment = lambda img: inference(model, img, dev)  # noqa: E731
    else:
        segment = detect_lane_pixels

    watchdog = PathWatchdog(0.3, 0.5)
    speed = 0.0
    path, path_t = None, None
    rows = []
    for topic, t, m in messages(args.bag, cam["topic"]):
        if topic == SPEED_TOPIC:
            speed = m.vehicle_speed
            continue
        ch = 4 if m.encoding in ("bgra8", "rgba8") else 3
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch)[:, :, :3].copy()
        if m.encoding.startswith("rgb"):
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if undistort is not None:
            img = undistort(img)
        if cam["resize_width"] and img.shape[1] != cam["resize_width"]:
            h = int(round(img.shape[0] * cam["resize_width"] / img.shape[1]))
            img = cv2.resize(img, (cam["resize_width"], h), interpolation=cv2.INTER_AREA)
        out = est.update(segment(img))
        if out["waypoints"] is not None:
            path, path_t = out["waypoints"], t
        # the node runs at 20 Hz on its own timer; evaluating once per frame (~29 Hz) is close enough
        age = None if path_t is None else t - path_t
        state = watchdog.state(age)
        steer, target_speed = np.nan, 0.0
        if state != "stop":
            p = path if state == "track" else dead_reckon(path, speed * age)
            cmd = pure_pursuit_steer(p, speed, look_ahead, wheelbase, rear_axle_offset)
            if cmd is not None:
                steer = cmd["steering_wheel_deg"]
                target_speed = curvature_speed_limit(cmd["curvature"], 1.0, args.desired_speed)
                if state == "hold":
                    target_speed = min(target_speed, 0.8)
            else:
                state = "stop"
        rows.append((t, out["mode"], state, steer, target_speed, speed))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "lane_mode", "state", "steering_wheel_deg", "target_speed", "recorded_speed"])
        w.writerows(rows)

    states = [r[2] for r in rows]
    steer = np.array([r[3] for r in rows], dtype=float)
    valid = ~np.isnan(steer)
    jumps = np.abs(np.diff(steer))[valid[1:] & valid[:-1]]
    print(f"{len(rows)} frames: " + ", ".join(f"{s} {100 * states.count(s) / len(rows):.0f}%"
                                              for s in ("track", "hold", "stop")))
    print(f"steering wheel deg: median |cmd| {np.nanmedian(np.abs(steer)):.0f}, "
          f"frame-to-frame change median {np.median(jumps):.1f}, 95th pct {np.percentile(jumps, 95):.1f}, "
          f"max {jumps.max():.0f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
