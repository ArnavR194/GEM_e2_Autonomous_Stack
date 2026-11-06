"""ROS bridge. Publishes behavior requests only; it does not actuate PACMod."""

from dataclasses import asdict, fields
import json

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Path
from pacmod2_msgs.msg import VehicleSpeedRpt
from std_msgs.msg import Bool, Float32, String

from .fsm import Config, StopLogic
from .protocol import parse_frame


def _seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class StopLogicNode(Node):
    def __init__(self):
        super().__init__('stop_logic')
        defaults = Config()
        for field in fields(defaults):
            self.declare_parameter(field.name, getattr(defaults, field.name))
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('detections_topic', '/perception/obstacles')
        config = Config(**{field.name: self.get_parameter(field.name).value
                           for field in fields(defaults)})
        self._fsm = StopLogic(config)
        self._frame = None
        self._speed = None
        self._speed_stamp = None
        self._lane_stamp = None
        self._last_state = None
        self._target_pub = self.create_publisher(Float32, '/behavior/target_speed', 10)
        self._brake_pub = self.create_publisher(Bool, '/behavior/hold_brake', 10)
        self._state_pub = self.create_publisher(String, '/behavior/status', 10)
        self.create_subscription(String, self.get_parameter('detections_topic').value,
                                 self._on_frame, qos_profile_sensor_data)
        self.create_subscription(VehicleSpeedRpt, '/pacmod/vehicle_speed_rpt',
                                 self._on_speed, qos_profile_sensor_data)
        self.create_subscription(Path, '/lane/path', self._on_lane, qos_profile_sensor_data)
        rate = self.get_parameter('rate_hz').value
        if rate <= 0:
            raise ValueError('rate_hz must be positive')
        self.create_timer(1.0 / rate, self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_frame(self, msg):
        try:
            frame = parse_frame(msg.data)
            if self._frame is not None and frame.stamp < self._frame.stamp:
                raise ValueError('out-of-order detection frame')
            self._frame = frame
        except ValueError as error:
            self._frame = None
            self.get_logger().warning(f'Detector input rejected: {error}')

    def _on_speed(self, msg):
        self._speed = float(msg.vehicle_speed)
        # Use source time when the report has a header. A headerless report can
        # only be checked for receipt freshness; transport delay is then unknown.
        header = getattr(msg, 'header', None)
        self._speed_stamp = _seconds(header.stamp) if header is not None else self._now()

    def _on_lane(self, msg):
        self._lane_stamp = (_seconds(msg.header.stamp)
                            if len(msg.poses) >= 2 and msg.header.frame_id == 'base_link'
                            else None)

    def _tick(self):
        now = self._now()
        decision = self._fsm.step(now=now, frame=self._frame,
                                  speed_mps=self._speed, speed_stamp=self._speed_stamp,
                                  lane_stamp=self._lane_stamp)
        self._target_pub.publish(Float32(data=decision.target_speed_mps))
        self._brake_pub.publish(Bool(data=decision.hold_brake))
        status = {'stamp': now, **asdict(decision)}
        self._state_pub.publish(String(data=json.dumps(status, allow_nan=False)))
        if decision.state != self._last_state:
            self.get_logger().info(f'{decision.state.value}: {decision.reason}')
            self._last_state = decision.state

    def publish_stop(self):
        self._target_pub.publish(Float32(data=0.0))
        self._brake_pub.publish(Bool(data=True))


def main(args=None):
    rclpy.init(args=args)
    node = StopLogicNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish_stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
