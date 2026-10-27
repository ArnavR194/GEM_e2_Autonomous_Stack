"""
Generate the bird's-eye-view (BEV) config for the GEM e2 ZED camera.

Adapted from MP1's generate_bev_config.py. Differences from the sim version:
  * real ZED intrinsics (from /zed/zed_node/rgb/camera_info) and pose (from /tf_static)
  * the BEV rectangle starts at `bev_near` metres ahead of base_footprint instead of 0,
    because the ground closer than ~2.8 m is outside the camera's view
  * BEV column 0 is the vehicle's LEFT (+y), so lateral offset = (W/2 - col) * Sx.
    (MP1 put -y at column 0, i.e. the BEV image was mirrored.)

Run from the package root:  python3 scripts/generate_bev_config.py [--force]
"""
import os
import sys
import json
import numpy as np


def main():
    # intrinsics (K) from /zed/zed_node/rgb/camera_info (640x360, already rectified, D = 0)
    K = np.array([
        [263.789, 0.0, 308.123],
        [0.0, 263.789, 179.608],
        [0.0, 0.0, 1.0]
    ])
    # extrinsics: base_footprint -> zed_left_camera_optical_frame (composed from /tf_static).
    # base_footprint: x fwd, y left, z up. Optical frame: x right, y down, z fwd.
    # Pitched 2.87 deg down (nominal URDF value; verify against straight ground lines).
    R = np.array([
        [0.0, -1.0, 0.0],
        [-0.05, 0.0, -0.9988],
        [0.9988, 0.0, -0.05]
    ])
    t = np.array([0.384, 0.06, 1.806])

    # HYPERPARAMETERS: BEV rectangle in base_footprint (m)
    bev_near = 3.0       # closest visible ground is ~2.8 m ahead
    bev_height = 12.0    # forward extent -> covers 3..15 m
    bev_width = 10.0     # lateral extent -> -5..+5 m

    # 2.5 cm / px, same resolution as MP1
    res = 0.025
    bev_img_height, bev_img_width = int(bev_height / res), int(bev_width / res)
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
        # base_footprint -> camera frame, then project with the intrinsics
        pt_cam = R @ (pt - t)
        assert pt_cam[2] > 0, f"BEV corner {pt} is behind the camera"
        uvw = K @ pt_cam
        src.append(uvw[:2] / uvw[2])
    src = np.float32(src)

    output = {
        "bev_world_dim": (bev_height, bev_width),
        "bev_img_dim": (bev_img_height, bev_img_width),
        "bev_near": bev_near,
        "unit_conversion_factor": unit_conversion_factor,
        "src": src.tolist(),
    }

    save_fn = os.path.join("config", "bev_config.json")
    os.makedirs("config", exist_ok=True)
    if os.path.isfile(save_fn) and "--force" not in sys.argv:
        if input("File already exists. Overwrite? (y/n):").lower() != 'y':
            print("Exiting...")
            sys.exit()
    with open(save_fn, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved BEV config to {save_fn}.")


if __name__ == "__main__":
    main()
