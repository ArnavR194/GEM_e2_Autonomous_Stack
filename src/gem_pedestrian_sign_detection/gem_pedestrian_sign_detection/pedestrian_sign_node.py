import json
import os

import cv2
import numpy as np
import rclpy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401  (registers PointStamped with tf2)
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Path
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from ultralytics import YOLO

from gem_pedestrian_sign_detection.geometry import classify_person, path_lateral_at

PACKAGE_NAME = "gem_pedestrian_sign_detection"

# COCO class id -> the "kind" string the FSM expects
KINDS = {0: "person", 11: "stop_sign"}
ID_PREFIX = {"person": "person", "stop_sign": "sign"}


def median_depth(depth, cx, cy, w, h):
    """Median valid depth (m) over the middle ~50% of the box, or None."""
    H, W = depth.shape[:2]
    x0 = int(max(cx - w * 0.25, 0))
    x1 = int(min(cx + w * 0.25, W))
    y0 = int(max(cy - h * 0.25, 0))
    y1 = int(min(cy + h * 0.25, H))
    if x1 <= x0 or y1 <= y0:
        return None
    patch = depth[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size < 10:  # too few good pixels to trust
        return None
    return float(np.median(valid))


class PedestrianSignNode(Node):
    def __init__(self):
        super().__init__("pedestrian_sign_node")

        # ---- parameters ----
        self.declare_parameter("model_path", "")
        self.declare_parameter("person_conf", 0.3)
        self.declare_parameter("sign_conf", 0.5)
        # false = stop signs only: people are not tracked or reported, so the FSM never yields
        self.declare_parameter("detect_people", True)
        self.declare_parameter("imgsz", 640)               # try 320-416 for CPU speed
        self.declare_parameter("target_frame", "base_link")
        # in_path: +- this around the lane path
        self.declare_parameter("corridor_half_width_m", 1.3)
        # people within this much of the corridor are relevant (waiting beside it to cross);
        # farther out they are bystanders and cannot start a stop
        self.declare_parameter("near_path_margin_m", 2.0)
        # the corridor follows /lane/path if one arrived within this time, else straight ahead
        self.declare_parameter("lane_path_timeout_s", 1.0)
        # YOLO calls a stop sign on its stand a "person" at 10-13 m (e2_run2: 0.58-0.66 conf, in
        # the corridor -> pedestrian stop + endless two-crossing wait). A person box with a stop
        # sign in its upper part (second YOLO pass on a window around it) is dropped. 0 = off
        self.declare_parameter("sign_veto_conf", 0.4)
        self.declare_parameter("max_age_s", 0.0)           # skip frames older than this; 0 = off
        self.declare_parameter("publish_debug", True)      # turn off on the car

        self.declare_parameter("ground_fallback", False)  # people only, when depth is missing
        self.declare_parameter("ground_z", -0.07)           # road height in base_link (m); calibrate!
        self.ground_fallback = self.get_parameter("ground_fallback").value
        self.ground_z = self.get_parameter("ground_z").value
        self.declare_parameter("debug_ground_compare", False)
        self.debug_ground = self.get_parameter("debug_ground_compare").value

        self.person_conf = self.get_parameter("person_conf").value
        self.sign_conf = self.get_parameter("sign_conf").value
        self.kinds = dict(KINDS) if self.get_parameter("detect_people").value \
            else {cid: k for cid, k in KINDS.items() if k != "person"}
        self.imgsz = self.get_parameter("imgsz").value
        self.target_frame = self.get_parameter("target_frame").value
        self.half_width = self.get_parameter("corridor_half_width_m").value
        self.near_margin = self.get_parameter("near_path_margin_m").value
        self.lane_path_timeout = self.get_parameter("lane_path_timeout_s").value
        self.sign_veto_conf = self.get_parameter("sign_veto_conf").value
        self.max_age = self.get_parameter("max_age_s").value
        self.publish_debug = self.get_parameter("publish_debug").value

        # ---- model ----
        model_path = self.get_parameter("model_path").value
        if not model_path:
            model_path = os.path.join(
                get_package_share_directory(PACKAGE_NAME), "models", "yolov8n.pt")
        self.model = YOLO(model_path)
        # separate instance: predict() on the tracking model would feed the crops to its tracker
        self.veto_model = YOLO(model_path) if self.sign_veto_conf > 0.0 else None
        for cid, kind in self.kinds.items():
            name = self.model.names.get(cid)
            self.get_logger().info(f"class {cid} = '{name}' (expected for {kind})")

        # ---- state ----
        self.bridge = CvBridge()
        self.K = None          # (fx, fy, cx, cy)
        self.cam_frame = None  # optical frame from camera_info

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ---- subscriptions (bag topics are Best Effort -> sensor-data QoS) ----
        self.create_subscription(
            CameraInfo, "/zed/zed_node/rgb/camera_info",
            self.info_callback, qos_profile_sensor_data)
        img_sub = Subscriber(self, Image, "/zed/zed_node/rgb/image_rect_color",
                             qos_profile=qos_profile_sensor_data)
        depth_sub = Subscriber(self, Image, "/zed/zed_node/depth/depth_registered",
                               qos_profile=qos_profile_sensor_data)
        # queue_size=1: an old frame is worse than a dropped one
        self.sync = ApproximateTimeSynchronizer(
            [img_sub, depth_sub], queue_size=1, slop=0.05)
        self.sync.registerCallback(self.frame_callback)

        # planned path (base_link) for the in_path corridor; on curves the straight-ahead corridor
        # pointed off the track at bystanders
        self.lane_xy = None
        self.lane_time = None
        self.create_subscription(Path, "/lane/path", self.path_callback, qos_profile_sensor_data)

        # ---- publishers ----
        self.pub = self.create_publisher(String, "/perception/obstacles", 10)
        self.debug_pub = self.create_publisher(Image, "/perception/debug_image", 1)

    def info_callback(self, msg):
        if self.K is None:
            k = msg.k
            self.K = (k[0], k[4], k[2], k[5])  # fx, fy, cx, cy
            self.cam_frame = msg.header.frame_id
            self.get_logger().info(f"camera_info received, frame={self.cam_frame}")

    def path_callback(self, msg):
        if msg.header.frame_id != self.target_frame or len(msg.poses) < 2:
            return
        self.lane_xy = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.lane_time = self.get_clock().now()

    def corridor_center(self, forward_m):
        """Lateral (m, + left) of the corridor centre at forward_m: on /lane/path if fresh."""
        if self.lane_time is None:
            return 0.0
        age = (self.get_clock().now() - self.lane_time).nanoseconds * 1e-9
        if age > self.lane_path_timeout:
            return 0.0
        return path_lateral_at(self.lane_xy, forward_m)

    def is_sign_stand(self, frame, cx, cy, w, h):
        """True if a stop sign sits in the upper part of this person box (a sign on its stand)."""
        H, W = frame.shape[:2]
        top = cy - h / 2
        half = max(128.0, 2.0 * h) / 2       # square window around the top quarter of the box
        wy = top + 0.25 * h
        x0, x1 = int(max(cx - half, 0)), int(min(cx + half, W))
        y0, y1 = int(max(wy - half, 0)), int(min(wy + half, H))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return False
        res = self.veto_model.predict(frame[y0:y1, x0:x1], classes=[11], conf=self.sign_veto_conf,
                                      imgsz=320, verbose=False)
        for (sx, sy, _, _) in res[0].boxes.xywh.tolist():
            if abs(sx + x0 - cx) < 0.75 * w and top - 0.2 * h < sy + y0 < cy:
                return True
        return False

    def project(self, u, v, z):
        """Pixel (u, v) at depth z (m) -> (forward_m, left_m) in base_link, or None if TF fails."""
        fx, fy, ppx, ppy = self.K
        pt = PointStamped()
        pt.header.frame_id = self.cam_frame
        pt.header.stamp = Time().to_msg()  # zero stamp = latest available transform
        pt.point.x = (u - ppx) * z / fx    # optical frame: x right, y down, z forward
        pt.point.y = (v - ppy) * z / fy
        pt.point.z = z
        try:
            out = self.tf_buffer.transform(
                pt, self.target_frame, timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException as e:
            self.get_logger().warn(f"TF failed: {e}", throttle_duration_sec=2.0)
            return None
        return out.point.x, out.point.y    # base_link: x forward, y left

    def to_base_link(self, depth, cx, cy, w, h, kind, img_h):
        """-> (forward, left, lat_min, lat_max, source) or None. source: 'depth' | 'ground'."""
        z = median_depth(depth, cx, cy, w, h)
        if z is None:
            feet = cy + h / 2
            if (not self.ground_fallback or kind != "person"
                    or feet > img_h - 3):          # feet cut off by the image bottom
                return None
            g = self.ground_extent(cx, feet, w)
            return None if g is None else (*g, "ground")
        center = self.project(cx, cy, z)
        if center is None:
            return None
        a = self.project(cx - w / 2, cy, z)
        b = self.project(cx + w / 2, cy, z)
        if a is None or b is None:
            return center[0], center[1], center[1], center[1], "depth"
        return center[0], center[1], min(a[1], b[1]), max(a[1], b[1]), "depth"

    def ground_extent(self, cx, feet_v, w):
        """Feet pixel row -> (forward, left, lat_min, lat_max) on the ground plane, or None."""
        fx, fy, ppx, ppy = self.K

        def tf(x, y, z):
            pt = PointStamped()
            pt.header.frame_id = self.cam_frame
            pt.header.stamp = Time().to_msg()
            pt.point.x, pt.point.y, pt.point.z = x, y, z
            return self.tf_buffer.transform(
                pt, self.target_frame, timeout=Duration(seconds=0.05)).point

        def hit(o, p):
            dz = p.z - o.z
            if dz >= -1e-6:           # ray doesn't point down
                return None
            t = (self.ground_z - o.z) / dz
            if t <= 0.0:
                return None
            return o.x + t * (p.x - o.x), o.y + t * (p.y - o.y)

        try:
            o = tf(0.0, 0.0, 0.0)     # camera origin in base_link
            ray = lambda u: tf((u - ppx) / fx, (feet_v - ppy) / fy, 1.0)
            c = hit(o, ray(cx))
            a = hit(o, ray(cx - w / 2))
            b = hit(o, ray(cx + w / 2))
        except tf2_ros.TransformException:
            return None
        if c is None or a is None or b is None:
            return None
        return c[0], c[1], min(a[1], b[1]), max(a[1], b[1])

    def frame_callback(self, img_msg, depth_msg):
        if self.K is None:
            self.get_logger().warn("waiting for camera_info", throttle_duration_sec=2.0)
            return

        # Age of this frame on the node's clock (meaningful with use_sim_time:=true)
        clock = self.get_clock()
        stamp_time = Time.from_msg(img_msg.header.stamp, clock_type=clock.clock_type)
        age = (clock.now() - stamp_time).nanoseconds * 1e-9
        self.get_logger().info(f"frame age {age:.3f}s", throttle_duration_sec=2.0)
        if self.max_age > 0.0 and age > self.max_age:
            return  # too stale to be useful; skip without publishing

        try:
            frame = self.bridge.imgmsg_to_cv2(img_msg, "bgr8")
            depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
            # v = depth[np.isfinite(depth) & (depth > 0)]
            # self.get_logger().info(
            #     f"depth valid={v.size/depth.size:.0%} max={float(v.max()) if v.size else None}",
            #     throttle_duration_sec=1.0)
            stamp_s = img_msg.header.stamp.sec + img_msg.header.stamp.nanosec * 1e-9
            results = self.model.track(
                frame, persist=True, tracker="botsort.yaml",
                classes=list(self.kinds),
                conf=min(self.person_conf, self.sign_conf) if "person" in self.kinds.values()
                else self.sign_conf,
                imgsz=self.imgsz, verbose=False)
        except Exception as e:
            # Don't publish an empty "all clear" when inference failed
            self.get_logger().error(f"inference failed: {e}")
            return

        vis = frame.copy() if self.publish_debug else None
        objects = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                kind = self.kinds.get(int(box.cls[0].item()))
                conf = float(box.conf[0].item())
                if kind is None:
                    continue
                if kind == "person" and conf < self.person_conf:
                    continue
                if kind == "stop_sign" and conf < self.sign_conf:
                    continue
                if box.id is None:  # tracker hasn't assigned an ID yet
                    continue
                track_id = f"{ID_PREFIX[kind]}-{int(box.id[0].item())}"

                cx, cy, w, h = box.xywh[0].tolist()
                pos = self.to_base_link(depth, cx, cy, w, h, kind, frame.shape[0])
                forward_m = left_m = lat_min = lat_max = None
                src = ""
                if pos is not None:
                    forward_m, left_m, lat_min, lat_max, src = pos

                if (self.debug_ground and kind == "person" and src == "depth"
                        and cy + h / 2 <= frame.shape[0] - 3):
                    g = self.ground_extent(cx, cy + h / 2, w)
                    if g:
                        self.get_logger().info(
                            f"GCMP,{stamp_s:.3f},{track_id},{forward_m:.3f},{g[0]:.3f},"
                            f"{cy + h / 2:.0f},{conf:.2f}")

                # in_path: any part of the box overlaps +-half_width around the lane path at the
                # object's distance. near: within half_width + near_path_margin_m of it.
                in_path = near = False
                if lat_min is not None:
                    center = self.corridor_center(forward_m)
                    in_path, near = classify_person(lat_min, lat_max, center,
                                                    self.half_width, self.near_margin)
                # No distance (no valid depth in the box, or TF failed): report it as not relevant.
                # gem_stop_logic treats a relevant object without forward_m as invalid input and
                # goes to FAILSAFE (target 0), which held the car at signs cut off by the image
                # edge.
                # People are relevant only on or beside the route: at a stop sign the stop logic
                # waits for two crossings if ANY relevant person is in view, so a bystander off
                # to the side would hold the car there forever. (The stop logic keeps following a
                # person who already entered the path after they walk out of this zone.)
                # TODO: signs governing our lane only
                relevant = forward_m is not None and (kind != "person" or near)
                if (relevant and kind == "person" and self.veto_model is not None
                        and self.is_sign_stand(frame, cx, cy, w, h)):
                    self.get_logger().info(f"{track_id}: stop sign on a stand, not a person",
                                           throttle_duration_sec=2.0)
                    continue
                if forward_m is None:
                    self.get_logger().warn(f"{track_id}: no depth/TF, ignored this frame",
                                           throttle_duration_sec=2.0)

                objects.append({
                    "kind": kind,
                    "track_id": track_id,
                    # plain Python types only: TF returns numpy floats, and json.dumps raised on a
                    # numpy bool_ (node crashed -> stale detections -> FAILSAFE, car held at 0)
                    "confidence": float(conf),
                    "forward_m": None if forward_m is None else float(forward_m),
                    "in_path": bool(in_path),
                    "relevant": bool(relevant),
                })

                if vis is not None:
                    x0, y0 = int(cx - w / 2), int(cy - h / 2)
                    x1, y1 = int(cx + w / 2), int(cy + h / 2)
                    # red = in path, orange = beside it (relevant), green = ignored
                    color = (0, 0, 255) if in_path else (0, 165, 255) if relevant else (0, 255, 0)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
                    dist = (f"{forward_m:.1f}m{'*' if src == 'ground' else ''}"
                                if forward_m is not None else "no depth")
                    lat = f" [{lat_min:+.1f},{lat_max:+.1f}]" if lat_min is not None else ""
                    cv2.putText(vis, f"{track_id} {conf:.2f} {dist}{lat}",
                                (x0, max(y0 - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        stamp = img_msg.header.stamp  # original image time, not now()
        payload = {
            "stamp": stamp.sec + stamp.nanosec * 1e-9,
            "frame_id": self.target_frame,
            "objects": objects,  # empty list = successful frame, nothing found
        }
        self.pub.publish(String(data=json.dumps(payload)))

        if vis is not None:
            out = self.bridge.cv2_to_imgmsg(vis, "bgr8")
            out.header = img_msg.header  # keep original stamp and frame
            self.debug_pub.publish(out)


def main():
    rclpy.init()
    node = PedestrianSignNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()