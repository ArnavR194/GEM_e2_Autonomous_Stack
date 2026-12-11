"""
Run the lane pipeline offline on a recorded bag (no ROS install needed) and write debug frames.

    pip install numpy opencv-python mcap mcap-ros2-support   (+ torch for --detector enet)
    python3 scripts/run_on_bag.py ../../ros_bags/track_run_1 --out /tmp/lane_debug --every 5

Each output image is [camera overlay | BEV mask with fits + waypoints] with the mode
(both / left / right / lost) and lane-width estimate printed on it.
"""
import argparse
import glob
import json
import os
import sys

import csv

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_detection.classical import detect_lane_pixels  # noqa: E402
from gem_lane_detection.lane_estimator import LaneEstimator  # noqa: E402
from gem_lane_detection.line_fit import final_viz, bev_viz  # noqa: E402

PKG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def bag_images(bag_dir, topic):
    for f in sorted(glob.glob(os.path.join(bag_dir, "*.mcap"))):
        with open(f, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, _, _, m in reader.iter_decoded_messages(topics=[topic]):
                ch = 4 if m.encoding in ("bgra8", "rgba8") else 3
                img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch)
                if m.encoding.startswith("rgb"):
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                yield m.header.stamp, img[:, :, :3].copy()


def draw_waypoints(bev, est, wps, color=(0, 255, 0)):
    if wps is None:
        return
    for x, y in wps:
        col = int(est.bev_w / 2 - y / est.Sx)
        row = int(est.m_to_row(x))
        cv2.circle(bev, (col, row), 4, color, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5, help="write every Nth frame")
    ap.add_argument("--topic", default="/zed/zed_node/rgb/image_rect_color")
    ap.add_argument("--detector", choices=["classical", "enet"], default="classical")
    ap.add_argument("--model", default=os.path.join(PKG_DIR, "models", "simple_enet_gray_track_v3_night.pth"))
    ap.add_argument("--in-channels", type=int, default=1)
    ap.add_argument("--bev-config", default=os.path.join(PKG_DIR, "config", "bev_config.json"))
    ap.add_argument("--lane-width", type=float, default=3.5)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_file = open(os.path.join(args.out, "diag.csv"), "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["frame", "mode", "lane_width", "n_left", "n_right", "far_left", "far_right", "rejected"])
    with open(args.bev_config) as f:
        est = LaneEstimator(json.load(f), lane_width=args.lane_width)

    if args.detector == "enet":
        import torch
        from gem_lane_detection.model_utils import load_model, inference
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(args.model, args.in_channels).to(dev).eval()
        segment = lambda img: inference(model, img, dev)  # noqa: E731
    else:
        segment = detect_lane_pixels

    counts = {"both": 0, "left": 0, "right": 0, "lost": 0}
    for i, (_, img) in enumerate(bag_images(args.bag, args.topic)):
        mask = segment(img)
        out = est.update(mask)
        counts[out["mode"]] += 1
        d = out.get("diag", {})
        writer.writerow([
            i, out["mode"], f"{out['lane_width']:.3f}",
            d.get("n_left"), d.get("n_right"),
            d.get("far_left"), d.get("far_right"),
            ";".join(d.get("rejected", []))
        ])
        if i % args.every:
            continue
        fits = [out["left_fit"], out["center_fit"], out["right_fit"]]
        cam = final_viz(img, fits, out["Minv"], (est.bev_h, est.bev_w))
        bev = bev_viz(out["binary_warped"], out["ret"], fits)
        draw_waypoints(bev, est, out["waypoints"])
        bev = cv2.resize(bev, (int(bev.shape[1] * img.shape[0] / bev.shape[0]), img.shape[0]))
        panel = np.hstack((cam, bev))
        cv2.putText(panel, f"{i:05d} {out['mode']} w={out['lane_width']:.2f}m", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(args.out, f"{i:05d}.jpg"), panel)

    total = sum(counts.values())
    print(f"{total} frames: " + ", ".join(f"{k} {v} ({100 * v / total:.0f}%)" for k, v in counts.items()))
    csv_file.close()

if __name__ == "__main__":
    main()
