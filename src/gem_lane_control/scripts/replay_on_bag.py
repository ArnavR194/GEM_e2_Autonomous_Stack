"""
Open-loop replay: what would lane pure pursuit have commanded on a recorded bag? No ROS needed.

    python3 scripts/replay_on_bag.py ../../ros_bags/track_run_1 --out /tmp/replay.csv \
        --detector enet --model ../gem_lane_detection/models/simple_enet_gray_track.pth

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

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gem_lane_detection"))
from gem_lane_control.pure_pursuit_core import (  # noqa: E402
    PathMemory, curvature_speed_limit, pure_pursuit_steer)
from gem_lane_detection.classical import detect_lane_pixels  # noqa: E402
from gem_lane_detection.lane_estimator import LaneEstimator  # noqa: E402

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
SPEED_TOPIC = "/pacmod/vehicle_speed_rpt"


def messages(bag_dir):
    for f in sorted(glob.glob(os.path.join(bag_dir, "*.mcap"))):
        with open(f, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, msg, m in reader.iter_decoded_messages(topics=[IMAGE_TOPIC, SPEED_TOPIC]):
                yield ch.topic, msg.log_time * 1e-9, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", choices=["classical", "enet"], default="enet")
    ap.add_argument("--model", default=os.path.join(HERE, "..", "..", "gem_lane_detection", "models",
                                                    "simple_enet_gray_track_v3_night.pth"))
    ap.add_argument("--in-channels", type=int, default=1)
    ap.add_argument("--look-ahead", type=float, default=5.0)
    ap.add_argument("--desired-speed", type=float, default=1.5)
    ap.add_argument("--coast-distance", type=float, default=4.0,
                    help="m of driving on the remembered path after the lane is lost (0 = stop at once)")
    args = ap.parse_args()

    det_dir = os.path.join(HERE, "..", "..", "gem_lane_detection")
    with open(os.path.join(det_dir, "config", "bev_config.json")) as f:
        est = LaneEstimator(json.load(f))
    if args.detector == "enet":
        import torch
        from gem_lane_detection.model_utils import load_model, inference
        dev = torch.device("cuda" if torch.cuda.is_available() else
                           "mps" if torch.backends.mps.is_available() else "cpu")
        model = load_model(args.model, args.in_channels).to(dev).eval()
        segment = lambda img: inference(model, img, dev)  # noqa: E731
    else:
        segment = detect_lane_pixels

    # same lane-loss handling as the node: follow the remembered path, moved with the car's
    # recorded speed and our own steering command, for up to --coast-distance metres
    memory = PathMemory(1.75, 0.3, args.coast_distance)
    speed, front, last_t = 0.0, 0.0, None
    rows = []
    for topic, t, m in messages(args.bag):
        if topic == SPEED_TOPIC:
            speed = m.vehicle_speed
            continue
        ch = 4 if m.encoding in ("bgra8", "rgba8") else 3
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch)[:, :, :3].copy()
        out = est.update(segment(img))
        # the node runs at 20 Hz on its own timer; evaluating once per frame (~29 Hz) is close enough
        if last_t is not None:
            memory.advance(speed, np.radians(front), t - last_t)
        last_t = t
        if out["waypoints"] is not None:
            memory.set_path(out["waypoints"], t)
        state, p, _ = memory.current(t)
        steer, target_speed = np.nan, 0.0
        if state != "stop":
            cmd = pure_pursuit_steer(p, speed, args.look_ahead, 1.75, 0.87)
            if cmd is not None:
                steer = cmd["steering_wheel_deg"]
                front = cmd["front_wheel_deg"]
                target_speed = curvature_speed_limit(cmd["curvature"], 1.0, args.desired_speed)
                if state == "coast":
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
                                              for s in ("track", "coast", "stop")))
    print(f"steering wheel deg: median |cmd| {np.nanmedian(np.abs(steer)):.0f}, "
          f"frame-to-frame change median {np.median(jumps):.1f}, 95th pct {np.percentile(jumps, 95):.1f}, "
          f"max {jumps.max():.0f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
