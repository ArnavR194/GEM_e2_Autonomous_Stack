"""
Generate the bird's-eye-view (BEV) config for the front camera of the GEM e2 (ZED2) or e4 (OAK-D).

Adapted from MP1's generate_bev_config.py. Differences from the sim version:
  * real camera intrinsics (camera_info) and pose (/tf_static)
  * the BEV rectangle starts at `bev_near` metres ahead of base_footprint instead of 0,
    because the ground right in front of the car is outside the camera's view
  * BEV column 0 is the vehicle's LEFT (+y), so lateral offset = (W/2 - col) * Sx.
    (MP1 put -y at column 0, i.e. the BEV image was mirrored.)

Run from the package root:

  e2 (built-in ZED values, writes config/bev_config.json):
    python3 scripts/generate_bev_config.py [--force]

  e4 (reads K from /oak/rgb/camera_info and the camera pose from /tf_static in a bag,
      writes config/bev_config_e4.json):
    python3 scripts/generate_bev_config.py --vehicle e4 --bag ../../ros_bags/e4_run_1 \
        --resize-width 640 [--extra-pitch-deg 0.0] [--force]

  --resize-width must match the lane_detection node's `resize_width` parameter. --extra-pitch-deg
  (positive = camera tilted further down) corrects a nominal URDF pitch: tune it until lane lines
  on a straight come out vertical and parallel in the BEV (scripts/run_on_bag.py).
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

# ---- e2 ZED2 (nominal values, verified on track_run_1) ------------------------------------------
# intrinsics (K) from /zed/zed_node/rgb/camera_info (640x360, already rectified, D = 0)
E2_K = np.array([
    [263.789, 0.0, 308.123],
    [0.0, 263.789, 179.608],
    [0.0, 0.0, 1.0]
])
E2_IMAGE_SIZE = (640, 360)
# extrinsics: base_footprint -> zed_left_camera_optical_frame (composed from /tf_static).
# base_footprint: x fwd, y left, z up. Optical frame: x right, y down, z fwd.
# Pitched 2.87 deg down (nominal URDF value; verified against straight ground lines).
E2_R = np.array([
    [0.0, -1.0, 0.0],
    [-0.05, 0.0, -0.9988],
    [0.9988, 0.0, -0.05]
])
E2_T = np.array([0.384, 0.06, 1.806])

VEHICLES = {
    "e2": dict(info_topic="/zed/zed_node/rgb/camera_info", out="bev_config.json", bev_near=3.0,
               node_config="lane_detection.yaml"),
    "e4": dict(info_topic="/oak/rgb/camera_info", out="bev_config_e4.json", bev_near=None,
               node_config="e4_lane_detection.yaml"),
}


# ---- geometry helpers ---------------------------------------------------------------------------
def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def compose_static_tf(edges, target, source):
    """
    edges: {child: (parent, R, t)} with p_parent = R @ p_child + t
    Returns (R, t) with p_target = R @ p_source + t, by walking both frames up to a common ancestor.
    """
    def chain_to_root(frame):
        R, t = np.eye(3), np.zeros(3)
        chain = {frame: (R, t)}  # frame -> transform frame_start -> this ancestor
        seen = {frame}
        while frame in edges:
            parent, Rp, tp = edges[frame]
            if parent in seen:
                raise ValueError(f"TF loop at {parent}")
            R, t = Rp @ R, Rp @ t + tp
            frame = parent
            seen.add(frame)
            chain[frame] = (R, t)
        return chain

    up_src = chain_to_root(source)
    up_tgt = chain_to_root(target)
    common = next((f for f in up_src if f in up_tgt), None)
    if common is None:
        raise ValueError(
            f"'{source}' and '{target}' are not connected in /tf_static. Frames seen: "
            f"{sorted(set(edges) | {p for p, _, _ in edges.values()})}")
    R_cs, t_cs = up_src[common]  # source -> common
    R_ct, t_ct = up_tgt[common]  # target -> common
    # p_target = R_ct^T (p_common - t_ct)
    return R_ct.T @ R_cs, R_ct.T @ (t_cs - t_ct)


def pitch_down(R_base_to_cam, deg):
    """Tilt the camera `deg` further down (rotation about its optical x axis)."""
    a = math.radians(deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return Rx @ R_base_to_cam


def nearest_visible_ground(K, R, t, image_size):
    """Forward distance (m, base_footprint) where the bottom-centre image row meets the ground."""
    w, h = image_size
    ray_cam = np.linalg.inv(K) @ np.array([w / 2, h - 1, 1.0])
    ray = R.T @ ray_cam  # in base_footprint
    if ray[2] >= 0:
        raise ValueError("bottom image row does not see the ground; check the camera pitch")
    s = -t[2] / ray[2]
    return float(t[0] + s * ray[0])


def compute_bev(K, R, t, bev_near, bev_height=12.0, bev_width=10.0, res=0.025, image_size=None):
    """pt_cam = R @ (pt_base_footprint - t). Returns the bev_config dict."""
    bev_img_height, bev_img_width = int(round(bev_height / res)), int(round(bev_width / res))
    unit_conversion_factor = (bev_height / bev_img_height, bev_width / bev_img_width)

    # order must match dst in line_fit.perspective_transform:
    # (0,0) top-left, (0,H) bottom-left, (W,H) bottom-right, (W,0) top-right
    far, near = bev_near + bev_height, bev_near
    bev_world_coords = np.float32([
        [far, bev_width / 2, 0],     # top-left     = far, left
        [near, bev_width / 2, 0],    # bottom-left  = near, left
        [near, -bev_width / 2, 0],   # bottom-right = near, right
        [far, -bev_width / 2, 0],    # top-right    = far, right
    ])

    src = []
    for pt in bev_world_coords:
        pt_cam = R @ (pt - t)
        assert pt_cam[2] > 0, f"BEV corner {pt} is behind the camera"
        uvw = K @ pt_cam
        src.append(uvw[:2] / uvw[2])

    out = {
        "bev_world_dim": (bev_height, bev_width),
        "bev_img_dim": (bev_img_height, bev_img_width),
        "bev_near": bev_near,
        "unit_conversion_factor": unit_conversion_factor,
        "src": np.float32(src).tolist(),
    }
    if image_size is not None:
        out["image_size"] = list(image_size)  # (width, height) the node must feed in
    return out


# ---- bag reading (e4) ---------------------------------------------------------------------------
def read_bag_calibration(bag_dir, info_topic):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    info, edges, t0 = None, {}, None
    files = sorted(glob.glob(os.path.join(bag_dir, "*.mcap")))
    if not files:
        sys.exit(f"no .mcap files in {bag_dir}")
    done = False
    for f in files:
        with open(f, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, msg, m in reader.iter_decoded_messages(topics=[info_topic, "/tf_static"]):
                t0 = msg.log_time if t0 is None else t0
                if ch.topic == info_topic:
                    info = info or m
                else:
                    for tr in m.transforms:
                        q, p = tr.transform.rotation, tr.transform.translation
                        edges[tr.child_frame_id.lstrip("/")] = (
                            tr.header.frame_id.lstrip("/"),
                            quat_to_rot(q.x, q.y, q.z, q.w),
                            np.array([p.x, p.y, p.z]))
                # every static publisher latches its own /tf_static message at the start of the
                # bag, so a few seconds is enough; no need to decode the whole recording
                if info is not None and edges and msg.log_time - t0 > 5e9:
                    done = True
                    break
        if done:
            break
    if info is None:
        sys.exit(f"no {info_topic} messages in {bag_dir}")
    if not edges:
        sys.exit(f"no /tf_static in {bag_dir}; record it (`ros2 bag record ... /tf_static`)")
    return info, edges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", choices=sorted(VEHICLES), default=os.environ.get("VEHICLE_NAME", "e2"))
    ap.add_argument("--bag", help="bag with camera_info + /tf_static (required for e4)")
    ap.add_argument("--camera-info-topic")
    ap.add_argument("--camera-frame", help="optical frame (default: camera_info header.frame_id)")
    ap.add_argument("--base-frame", default="base_footprint")
    ap.add_argument("--resize-width", type=int, default=0,
                    help="width the node resizes images to before detection (0 = native)")
    ap.add_argument("--extra-pitch-deg", type=float, default=0.0)
    ap.add_argument("--bev-near", type=float, help="default: e2 3.0, e4 auto from the camera view")
    ap.add_argument("--bev-height", type=float, default=12.0, help="forward extent (m)")
    ap.add_argument("--bev-width", type=float, default=10.0, help="lateral extent (m)")
    ap.add_argument("--out")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    veh = VEHICLES[args.vehicle]
    info_topic = args.camera_info_topic or veh["info_topic"]

    if args.bag:
        info, edges = read_bag_calibration(args.bag, info_topic)
        K = np.array(info.k, dtype=float).reshape(3, 3)
        image_size = (int(info.width), int(info.height))
        cam_frame = (args.camera_frame or info.header.frame_id).lstrip("/")
        R_cam_to_base, t = compose_static_tf(edges, args.base_frame, cam_frame)
        R = R_cam_to_base.T
        print(f"camera_info {image_size[0]}x{image_size[1]}, frame {cam_frame}, "
              f"distortion {info.distortion_model} {np.round(np.array(info.d), 4).tolist()}")
        if np.any(np.abs(np.array(info.d)) > 1e-9):
            print("  -> image is distorted: run the node with undistort: true (the e4 config does)")
    elif args.vehicle == "e2":
        K, R, t, image_size = E2_K.copy(), E2_R.copy(), E2_T.copy(), E2_IMAGE_SIZE
    else:
        sys.exit("e4 needs --bag: record a few seconds with /oak/rgb/camera_info and /tf_static")

    if args.resize_width and args.resize_width != image_size[0]:
        s = args.resize_width / image_size[0]
        K = K.copy()
        K[0, :] *= s
        K[1, :] *= s
        image_size = (args.resize_width, int(round(image_size[1] * s)))

    if args.extra_pitch_deg:
        R = pitch_down(R, args.extra_pitch_deg)

    pitch = math.degrees(math.asin(-R[2, 2]))  # optical z (fwd) vs base z (up): >0 = looking down
    vis = nearest_visible_ground(K, R, t, image_size)
    bev_near = args.bev_near if args.bev_near is not None else veh["bev_near"]
    if bev_near is None:
        bev_near = math.ceil((vis + 0.2) * 2) / 2  # round up to 0.5 m with a small margin
    print(f"K fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} at "
          f"{image_size[0]}x{image_size[1]}")
    print(f"camera at {np.round(t, 3).tolist()} in {args.base_frame}, pitch {pitch:.2f} deg down")
    print(f"nearest visible ground {vis:.2f} m -> bev_near {bev_near:.2f} m "
          f"(BEV covers {bev_near:.1f}..{bev_near + args.bev_height:.1f} m)")
    if bev_near < vis:
        print("  WARNING: bev_near is closer than the camera can see; the BEV bottom will be empty")

    output = compute_bev(K, R, t, bev_near, args.bev_height, args.bev_width, image_size=image_size)

    save_fn = args.out or os.path.join("config", veh["out"])
    os.makedirs(os.path.dirname(save_fn) or ".", exist_ok=True)
    if os.path.isfile(save_fn) and not args.force:
        if input(f"{save_fn} already exists. Overwrite? (y/n):").lower() != 'y':
            print("Exiting...")
            sys.exit()
    with open(save_fn, "w") as f:
        json.dump(output, f, indent=2)
    print(f"wrote {save_fn}")
    print(f"set min_ahead >= {bev_near:.1f} in config/{veh['node_config']}")


if __name__ == "__main__":
    main()
