"""
ROS 2 lane detection node (adapted from MP1 lane_detect.py).

  front camera -> lane mask (SimpleENet or classical) -> BEV -> sliding-window fit
  -> centreline waypoints -> nav_msgs/Path in base_link, stamped with the image time

Subscribes:  image_topic (sensor_msgs/Image, default /zed/zed_node/rgb/image_rect_color)
Publishes:   /lane/path        nav_msgs/Path    waypoints (x fwd, y left) in base_link, z = 0
             /lane/debug_image sensor_msgs/Image camera overlay | BEV (only if publish_debug)
             /lane/status      std_msgs/String  JSON per frame: image stamp, tracker mode
                                                (both/left/right/lost), lane width, whether a
                                                path was published, processing time (ms)

Nothing is published on /lane/path when the lane is lost; the controller's watchdog decides
what to do when the path goes stale.

Waypoints are relative to base_link (midway between the axles). Pure pursuit works from the
rear axle, so it must add rear_axle_offset (0.87 m on the e2) to x.
"""
import json
import os
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory

from .classical import detect_lane_pixels
from .lane_estimator import LaneEstimator
from .line_fit import final_viz, bev_viz


class LaneDetectionNode(Node):
    def __init__(self):
        super().__init__("lane_detection")

        share = get_package_share_directory("gem_lane_detection")
        self.declare_parameter("image_topic", "/zed/zed_node/rgb/image_rect_color")
        self.declare_parameter("detector", "classical")  # "classical" or "enet"
        self.declare_parameter("model_path", os.path.join(share, "models", "simple_enet_gray_track_v3_night.pth"))
        self.declare_parameter("model_in_channels", 1)    # 1 = MP1 grayscale weights, 3 = RGB
        self.declare_parameter("bev_config", os.path.join(share, "config", "bev_config.json"))
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("lane_width", 3.5)
        self.declare_parameter("lane_width_alpha", 0.05)
        self.declare_parameter("smoothing", 5)
        self.declare_parameter("max_misses", 10)
        self.declare_parameter("waypoint_spacing", 0.5)
        self.declare_parameter("min_ahead", 3.0)
        self.declare_parameter("max_ahead", 10.0)
        # arc lane model (see lane_estimator.py)
        self.declare_parameter("fit_range", 8.0)       # only paint up to this far ahead is fitted
        self.declare_parameter("min_radius", 2.5)      # tighter arcs are rejected
        self.declare_parameter("search_band", 0.4)     # m around last frame's line
        self.declare_parameter("extrapolate", 1.5)     # m of path beyond the farthest paint seen
        self.declare_parameter("publish_debug", True)

        p = lambda name: self.get_parameter(name).value  # noqa: E731

        with open(p("bev_config")) as f:
            bev_cfg = json.load(f)
        self._est = LaneEstimator(
            bev_cfg,
            lane_width=p("lane_width"),
            lane_width_alpha=p("lane_width_alpha"),
            smoothing=p("smoothing"),
            max_misses=p("max_misses"),
            spacing=p("waypoint_spacing"),
            min_ahead=p("min_ahead"),
            max_ahead=p("max_ahead"),
            fit_range=p("fit_range"),
            min_radius=p("min_radius"),
            band=p("search_band"),
            extrapolate=p("extrapolate"),
        )

        self._detector = p("detector")
        if self._detector == "enet":
            # torch is only needed for the network, so import it lazily
            import torch
            from .model_utils import load_model, inference
            self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model = load_model(p("model_path"), p("model_in_channels")).to(self._dev).eval()
            self._segment = lambda img: inference(self._model, img, self._dev)
            self.get_logger().info(f"SimpleENet loaded from {p('model_path')} on {self._dev}")
        elif self._detector == "classical":
            self._segment = detect_lane_pixels
        else:
            raise ValueError(f"unknown detector '{self._detector}'")

        self._frame_id = p("frame_id")
        self._publish_debug = p("publish_debug")
        self._bridge = CvBridge()

        self._path_pub = self.create_publisher(Path, "/lane/path", 10)
        self._debug_pub = self.create_publisher(Image, "/lane/debug_image", 1)
        # per-frame tracker status for run analysis (scripts/analyze_run.py), JSON in a String
        self._status_pub = self.create_publisher(String, "/lane/status", 10)
        self.create_subscription(Image, p("image_topic"), self._on_image, qos_profile_sensor_data)

        self._last_mode = None
        self.get_logger().info(f"lane detection ({self._detector}) on {p('image_topic')}")

    def _on_image(self, msg):
        t0 = time.monotonic()
        image = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        mask = self._segment(image)
        out = self._est.update(mask)

        if out["mode"] != self._last_mode:
            self.get_logger().info(f"lane mode: {out['mode']} (width {out['lane_width']:.2f} m)")
            self._last_mode = out["mode"]

        if out["waypoints"] is not None:
            self._path_pub.publish(self._to_path(out["waypoints"], msg.header.stamp))
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._status_pub.publish(String(data=json.dumps({
            "stamp": stamp, "mode": out["mode"], "lane_width": float(out["lane_width"]),
            "path": out["waypoints"] is not None,
            "detector_ms": round(1000.0 * (time.monotonic() - t0), 1)})))

        if self._publish_debug and self._debug_pub.get_subscription_count() > 0:
            self._debug_pub.publish(self._debug_image(image, out, msg.header))
        
        self.get_logger().info(f"{out['mode']} {out['diag']}", throttle_duration_sec=0.5)

    def _to_path(self, waypoints, stamp):
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = self._frame_id
        # heading of each pose = direction to the next waypoint
        d = np.diff(waypoints, axis=0)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        yaw = np.append(yaw, yaw[-1])
        for (x, y), th in zip(waypoints, yaw):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = float(np.sin(th / 2))
            pose.pose.orientation.w = float(np.cos(th / 2))
            path.poses.append(pose)
        return path

    def _debug_image(self, image, out, header):
        est = self._est
        fits = [out["left_fit"], out["center_fit"], out["right_fit"]]
        cam = final_viz(image, fits, out["Minv"], (est.bev_h, est.bev_w))
        bev = bev_viz(out["binary_warped"], out["ret"], fits)
        if out["waypoints"] is not None:
            for x, y in out["waypoints"]:
                col = int(est.bev_w / 2 - y / est.Sx)
                cv2.circle(bev, (col, int(est.m_to_row(x))), 4, (0, 255, 0), -1)
        bev = cv2.resize(bev, (int(bev.shape[1] * image.shape[0] / bev.shape[0]), image.shape[0]))
        panel = np.hstack((cam, bev))
        cv2.putText(panel, f"{out['mode']}  w={out['lane_width']:.2f} m", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        img_msg = self._bridge.cv2_to_imgmsg(panel, "bgr8")
        img_msg.header = header
        return img_msg


def main(args=None):
    rclpy.init(args=args)

    node = LaneDetectionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
