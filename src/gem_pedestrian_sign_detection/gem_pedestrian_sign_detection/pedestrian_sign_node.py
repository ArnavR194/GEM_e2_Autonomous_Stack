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
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from ultralytics import YOLO

PACKAGE_NAME = "gem_pedestrian_sign_detection"

# COCO class id -> the "kind" string the FSM expects
KINDS = {0: "person", 11: "stop_sign"}
ID_PREFIX = {"person": "person", "stop_sign": "sign"}

# front camera topics per vehicle (VEHICLE_NAME); each can be overridden by parameter
CAMERA_TOPICS = {
    # ZED2: rectified bgra8 + 32FC1 depth in metres, both 640x360
    "e2": dict(image="/zed/zed_node/rgb/image_rect_color",
               depth="/zed/zed_node/depth/depth_registered",
               info="/zed/zed_node/rgb/camera_info"),
    # OAK-D (depthai_ros_driver rgbd_pcl): raw bgr8 + 16UC1 depth in millimetres, aligned to RGB
    "e4": dict(image="/oak/rgb/image_raw",
               depth="/oak/stereo/image_raw",
               info="/oak/rgb/camera_info"),
}


def depth_to_metres(depth):
    """ZED depth is float metres; OAK depth is uint16 millimetres (0 = invalid)."""
    if depth.dtype == np.uint16:
        return depth.astype(np.float32) * 0.001
    return depth.astype(np.float32, copy=False)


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
        self.declare_parameter("imgsz", 640)               # try 320-416 for CPU speed
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("corridor_half_width_m", 1.5)  # placeholder for in_path
        self.declare_parameter("max_age_s", 0.0)           # skip frames older than this; 0 = off
        self.declare_parameter("publish_debug", True)      # turn off on the car
        vehicle = os.environ.get("VEHICLE_NAME", "e2")
        topics = CAMERA_TOPICS.get(vehicle, CAMERA_TOPICS["e2"])
        self.declare_parameter("image_topic", topics["image"])
        self.declare_parameter("depth_topic", topics["depth"])
        self.declare_parameter("camera_info_topic", topics["info"])

        self.person_conf = self.get_parameter("person_conf").value
        self.sign_conf = self.get_parameter("sign_conf").value
        self.imgsz = self.get_parameter("imgsz").value
        self.target_frame = self.get_parameter("target_frame").value
        self.half_width = self.get_parameter("corridor_half_width_m").value
        self.max_age = self.get_parameter("max_age_s").value
        self.publish_debug = self.get_parameter("publish_debug").value

        # ---- model ----
        model_path = self.get_parameter("model_path").value
        if not model_path:
            model_path = os.path.join(
                get_package_share_directory(PACKAGE_NAME), "models", "yolov8n.pt")
        self.model = YOLO(model_path)
        for cid, kind in KINDS.items():
            name = self.model.names.get(cid)
            self.get_logger().info(f"class {cid} = '{name}' (expected for {kind})")

        # ---- state ----
        self.bridge = CvBridge()
        self.K = None          # (fx, fy, cx, cy)
        self.cam_frame = None  # optical frame from camera_info

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ---- subscriptions (bag topics are Best Effort -> sensor-data QoS) ----
        image_topic = self.get_parameter("image_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        info_topic = self.get_parameter("camera_info_topic").value
        self.get_logger().info(f"vehicle {vehicle}: image {image_topic}, depth {depth_topic}")
        self.create_subscription(
            CameraInfo, info_topic, self.info_callback, qos_profile_sensor_data)
        img_sub = Subscriber(self, Image, image_topic, qos_profile=qos_profile_sensor_data)
        depth_sub = Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        # queue_size=1: an old frame is worse than a dropped one
        self.sync = ApproximateTimeSynchronizer(
            [img_sub, depth_sub], queue_size=1, slop=0.05)
        self.sync.registerCallback(self.frame_callback)

        # TODO: subscribe to /lane/path for the real in_path corridor check

        # ---- publishers ----
        self.pub = self.create_publisher(String, "/perception/obstacles", 10)
        self.debug_pub = self.create_publisher(Image, "/perception/debug_image", 1)

    def info_callback(self, msg):
        if self.K is None:
            k = msg.k
            self.K = (k[0], k[4], k[2], k[5])  # fx, fy, cx, cy
            self.cam_frame = msg.header.frame_id
            self.get_logger().info(f"camera_info received, frame={self.cam_frame}")

    def to_base_link(self, depth, cx, cy, w, h):
        """Box -> (forward_m, left_m) in base_link, or None if unavailable."""
        z = median_depth(depth, cx, cy, w, h)
        if z is None:
            return None
        fx, fy, ppx, ppy = self.K
        pt = PointStamped()
        pt.header.frame_id = self.cam_frame
        pt.header.stamp = Time().to_msg()  # zero stamp = latest available transform
        pt.point.x = (cx - ppx) * z / fx   # optical frame: x right, y down, z forward
        pt.point.y = (cy - ppy) * z / fy
        pt.point.z = z
        try:
            out = self.tf_buffer.transform(
                pt, self.target_frame, timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException as e:
            self.get_logger().warn(f"TF failed: {e}", throttle_duration_sec=2.0)
            return None
        return out.point.x, out.point.y  # base_link: x forward, y left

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
            depth = depth_to_metres(self.bridge.imgmsg_to_cv2(depth_msg, "passthrough"))
            if depth.shape[:2] != frame.shape[:2]:
                # boxes are in RGB pixels; resample depth onto the RGB grid (nearest keeps
                # invalid pixels invalid instead of blending them into the background)
                depth = cv2.resize(depth, (frame.shape[1], frame.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
            results = self.model.track(
                frame, persist=True, tracker="botsort.yaml",
                classes=list(KINDS), conf=min(self.person_conf, self.sign_conf),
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
                kind = KINDS.get(int(box.cls[0].item()))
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
                pos = self.to_base_link(depth, cx, cy, w, h)
                forward_m = left_m = None
                if pos is not None:
                    forward_m, left_m = pos

                # TODO: replace with the /lane/path corridor + person footprint
                in_path = left_m is not None and abs(left_m) < self.half_width
                # TODO: real relevance logic (sign governs our lane, people near the route)
                relevant = True

                objects.append({
                    "kind": kind,
                    "track_id": track_id,
                    "confidence": conf,
                    "forward_m": forward_m,
                    "in_path": bool(in_path),
                    "relevant": relevant,
                })

                if vis is not None:
                    x0, y0 = int(cx - w / 2), int(cy - h / 2)
                    x1, y1 = int(cx + w / 2), int(cy + h / 2)
                    color = (0, 0, 255) if in_path else (0, 255, 0)  # red = in path
                    cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
                    dist = f"{forward_m:.1f}m" if forward_m is not None else "no depth"
                    cv2.putText(vis, f"{track_id} {conf:.2f} {dist}",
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