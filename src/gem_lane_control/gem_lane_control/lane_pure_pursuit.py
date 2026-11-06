#!/usr/bin/env python3
"""
Camera lane following: /lane/path (gem_lane_detection) -> pure pursuit + speed PID -> PACMod.

Adapted from gem_gnss_control/pure_pursuit.py. Kept as-is: joystick enable (LB+RB) / disable (LB),
PACMod override disengage, disable on shutdown, speed PID + Butterworth filter, e2 kick-start,
brake ramp, gear-shift-needs-brake rule. Changed:
  * steering follows the camera path in base_link (shifted to the rear axle), no GPS / map frame
  * path watchdog: track while /lane/path is fresh, hold the last (dead-reckoned) path at reduced
    speed for a short window, then brake to a stop and wait for the lane to come back
  * when stopped, hold the brake in FORWARD instead of shifting to NEUTRAL (re-shifting needs
    brake > 50%, so neutral would block an automatic resume)
  * target speed = min(desired_speed, curvature limit, optional external limit from stop logic)
  * dry_run: compute and publish debug topics only, never command PACMod (for bag replay)
"""
import math

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from std_msgs.msg import Bool, Float32, String
from nav_msgs.msg import Path
from geometry_msgs.msg import PointStamped
from pacmod2_msgs.msg import (PositionWithSpeed, VehicleSpeedRpt, GlobalCmd, SystemCmdFloat,
                              SystemCmdInt, GlobalRpt, SystemRptFloat, SystemRptInt)

from .pure_pursuit_core import (PID, OnlineFilter, PathWatchdog, pure_pursuit_steer,
                                curvature_speed_limit, dead_reckon)

FORWARD, NEUTRAL = 3, 2


class LanePurePursuit(Node):
    def __init__(self):
        super().__init__('lane_pure_pursuit')
        self.declare_parameter('vehicle_name', 'e2')
        self.declare_parameter('rate_hz', 20)
        self.declare_parameter('dry_run', False)
        self.declare_parameter('path_topic', '/lane/path')
        # geometry (e2): base_link is midway between the axles, rear axle 0.87 m behind it
        self.declare_parameter('wheelbase', 1.75)
        self.declare_parameter('rear_axle_offset', 0.87)
        self.declare_parameter('look_ahead', 5.0)
        # speed
        self.declare_parameter('desired_speed', 1.5)
        self.declare_parameter('max_speed', 3.0)        # hard cap, whatever desired_speed says
        self.declare_parameter('max_lat_accel', 1.0)    # m/s^2, slows the loops
        self.declare_parameter('hold_speed', 0.8)       # m/s while the lane is briefly lost
        self.declare_parameter('max_accel', 0.5)
        # watchdog
        self.declare_parameter('path_fresh_timeout', 0.3)
        self.declare_parameter('path_hold_timeout', 0.5)
        # optional speed limit from the stop-sign / pedestrian logic ('' = not used)
        self.declare_parameter('speed_limit_topic', '')
        self.declare_parameter('speed_limit_timeout', 0.5)
        # stopping
        self.declare_parameter('max_stop_brake', 0.7)
        self.declare_parameter('stop_ramp_duration', 1.5)
        self.declare_parameter('hold_brake', 0.6)       # brake held when stopped, > 0.5 so FORWARD can be re-engaged
        # e2 kick-start (see gem_gnss_control/pure_pursuit.py for why this is a fixed value)
        self.declare_parameter('kick_start_accel', 0.3)
        self.declare_parameter('kick_start_duration', 1.0)
        self.declare_parameter('kick_start_speed_threshold', 0.10)

        self.declare_parameter('pid/kp', 0.6)
        self.declare_parameter('pid/ki', 0.0)
        self.declare_parameter('pid/kd', 0.1)
        self.declare_parameter('pid/wg', 10.0)
        self.declare_parameter('filter/cutoff', 1.2)
        self.declare_parameter('filter/fs', 30.0)
        self.declare_parameter('filter/order', 4)

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.vehicle_name = p('vehicle_name')
        self.rate_hz = p('rate_hz')
        self.dry_run = p('dry_run')
        self.wheelbase = p('wheelbase')
        self.rear_axle_offset = p('rear_axle_offset')
        self.look_ahead = p('look_ahead')
        self.max_speed = min(5.0, p('max_speed'))
        self.desired_speed = min(self.max_speed, p('desired_speed'))
        self.max_lat_accel = p('max_lat_accel')
        self.hold_speed = p('hold_speed')
        self.max_accel = min(2.0, p('max_accel'))
        self.watchdog = PathWatchdog(p('path_fresh_timeout'), p('path_hold_timeout'))
        self.speed_limit_timeout = p('speed_limit_timeout')
        self.max_stop_brake = p('max_stop_brake')
        self.ramp_duration = p('stop_ramp_duration')
        self.hold_brake = p('hold_brake')
        self.kick_start_accel = p('kick_start_accel')
        self.kick_start_duration = p('kick_start_duration')
        self.kick_start_speed_threshold = p('kick_start_speed_threshold')

        self.pid_speed = PID(kp=p('pid/kp'), ki=p('pid/ki'), kd=p('pid/kd'), wg=p('pid/wg'))
        self.speed_filter = OnlineFilter(cutoff=p('filter/cutoff'), fs=p('filter/fs'), order=p('filter/order'))

        if self.dry_run:
            self.joystick = None
            self.get_logger().warn('dry_run: computing commands only, PACMod will NOT be commanded')
        else:
            self.joystick = self._init_joystick()

        # Subscriptions
        self.create_subscription(Path, p('path_topic'), self.path_callback, 10)
        self.create_subscription(Bool, '/pacmod/enabled', self.enable_callback, 10)
        self.create_subscription(VehicleSpeedRpt, '/pacmod/vehicle_speed_rpt', self.speed_callback, 10)
        self.create_subscription(SystemRptFloat, '/pacmod/brake_rpt', self.brake_rpt_callback, 10)
        self.create_subscription(SystemRptInt, '/pacmod/shift_rpt', self.shift_rpt_callback, 10)
        self.create_subscription(Float32, '/joystick/brake_value', self.brake_callback, 10)
        self.create_subscription(GlobalRpt, '/pacmod/global_rpt', self.global_rpt_callback, 10)
        self.speed_limit = None
        self.speed_limit_time = None
        if p('speed_limit_topic'):
            self.create_subscription(Float32, p('speed_limit_topic'), self.speed_limit_callback, 10)
        self.use_speed_limit = bool(p('speed_limit_topic'))

        # Publishers
        self.global_pub = self.create_publisher(GlobalCmd, '/pacmod/global_cmd', 10)
        self.gear_pub = self.create_publisher(SystemCmdInt, '/pacmod/shift_cmd', 10)
        self.brake_pub = self.create_publisher(SystemCmdFloat, '/pacmod/brake_cmd', 10)
        self.accel_pub = self.create_publisher(SystemCmdFloat, '/pacmod/accel_cmd', 10)
        self.turn_pub = self.create_publisher(SystemCmdInt, '/pacmod/turn_cmd', 10)
        self.steer_pub = self.create_publisher(PositionWithSpeed, '/pacmod/steering_cmd', 10)
        self.target_point_pub = self.create_publisher(PointStamped, '/lane_control/target_point', 10)
        self.state_pub = self.create_publisher(String, '/lane_control/state', 10)
        self.steer_debug_pub = self.create_publisher(Float32, '/lane_control/steering_wheel_deg', 10)
        self.speed_target_pub = self.create_publisher(Float32, '/lane_control/target_speed', 10)

        # Commands
        self.global_cmd = GlobalCmd(enable=False, clear_override=True, ignore_override=False)
        self.gear_cmd = SystemCmdInt(command=NEUTRAL)
        self.brake_cmd = SystemCmdFloat(command=0.0)
        self.accel_cmd = SystemCmdFloat(command=0.0)
        self.turn_cmd = SystemCmdInt(command=1)  # no signal
        self.steer_cmd = PositionWithSpeed(angular_position=0.0, angular_velocity_limit=4.0)

        # State
        self.path = None
        self.path_stamp = None
        self.speed = 0.0
        self.pacmod_enable = False
        self.pacmod_override_active = False
        self.brake_value = 0.0
        self.current_brake = 0.0
        self.current_gear = NEUTRAL
        self.is_stopping = False
        self.stop_start_time = 0.0
        self.kick_start_active = False
        self.kick_start_end_time = 0.0
        self.last_state = None

        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_loop)

    # ---- joystick (same buttons as gem_gnss_control) --------------------------------------
    def _init_joystick(self):
        import pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick connected")
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        self._pygame = pygame
        return joystick

    def check_joystick_enable(self):
        if self.joystick is None:
            return 2
        self._pygame.event.pump()
        try:
            lb = self.joystick.get_button(6)
            rb = self.joystick.get_button(7)
        except self._pygame.error:
            self.get_logger().warn("Joystick read failed")
            return 2
        if lb and rb:
            self.get_logger().warn("Joystick Pressed")
            return 1
        elif lb and not rb:
            self.get_logger().warn("Joystick Released")
            return 0
        return 2

    # ---- callbacks --------------------------------------------------------------------------
    def path_callback(self, msg):
        if not msg.poses:
            return
        self.path = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses])
        self.path_stamp = Time.from_msg(msg.header.stamp)

    def speed_callback(self, msg):
        self.speed = self.speed_filter.get_data(msg.vehicle_speed)

    def speed_limit_callback(self, msg):
        self.speed_limit = msg.data
        self.speed_limit_time = self.get_clock().now()

    def enable_callback(self, msg):
        self.pacmod_enable = msg.data

    def global_rpt_callback(self, msg):
        self.pacmod_override_active = msg.override_active
        if self.pacmod_override_active and not self.dry_run:
            # Operator physically grabbed the steering wheel/brake/accelerator.
            self.global_cmd.enable = False
            self.get_logger().warn(
                'Manual override detected on PACMod - disengaging autonomous control',
                throttle_duration_sec=1.0)
            self.gear_cmd.command = NEUTRAL
            self.gear_pub.publish(self.gear_cmd)
            self.global_pub.publish(self.global_cmd)

    def brake_callback(self, msg):
        self.brake_value = msg.data

    def brake_rpt_callback(self, msg):
        self.current_brake = msg.output

    def shift_rpt_callback(self, msg):
        self.current_gear = msg.output

    # ---- helpers ----------------------------------------------------------------------------
    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def path_age(self):
        if self.path_stamp is None:
            return None
        # clamp: a stamp slightly in the future (clock skew) counts as fresh
        return max(0.0, (self.get_clock().now() - self.path_stamp).nanoseconds * 1e-9)

    def external_speed_limit(self):
        """None = no limit configured; 0.0 if the stop logic went quiet (fail safe)."""
        if not self.use_speed_limit:
            return None
        if self.speed_limit_time is None:
            return 0.0
        age = (self.get_clock().now() - self.speed_limit_time).nanoseconds * 1e-9
        return 0.0 if age > self.speed_limit_timeout else max(0.0, self.speed_limit)

    def publish_debug(self, state, steer_deg, target, target_speed):
        self.state_pub.publish(String(data=state))
        self.steer_debug_pub.publish(Float32(data=float(steer_deg)))
        self.speed_target_pub.publish(Float32(data=float(target_speed)))
        if target is not None:
            pt = PointStamped()
            pt.header.stamp = self.get_clock().now().to_msg()
            pt.header.frame_id = 'base_link'
            # target is in the rear-axle frame; shift back to base_link for RViz
            pt.point.x = float(target[0] - self.rear_axle_offset)
            pt.point.y = float(target[1])
            self.target_point_pub.publish(pt)

    def compute(self):
        """
        Steering and target speed for this tick, without commanding anything.
        Returns (state, steer_deg or None, target, target_speed).
        """
        age = self.path_age()
        state = self.watchdog.state(age)
        limit = self.external_speed_limit()
        if state == "stop":
            return "stop_lane_lost", None, None, 0.0

        path = self.path if state == "track" else dead_reckon(self.path, self.speed * age)
        cmd = pure_pursuit_steer(path, self.speed, self.look_ahead, self.wheelbase, self.rear_axle_offset)
        if cmd is None:
            return "stop_no_path_ahead", None, None, 0.0

        target_speed = curvature_speed_limit(cmd["curvature"], self.max_lat_accel, self.desired_speed)
        if state == "hold":
            target_speed = min(target_speed, self.hold_speed)
        if limit is not None:
            target_speed = min(target_speed, limit)
            if limit <= 0.0:
                return "stop_speed_limit", cmd["steering_wheel_deg"], cmd["target"], 0.0
        return state, cmd["steering_wheel_deg"], cmd["target"], target_speed

    # ---- main loop --------------------------------------------------------------------------
    def control_loop(self):
        state, steer_deg, target, target_speed = self.compute()
        if steer_deg is not None:
            self.steer_cmd.angular_position = math.radians(steer_deg)
        self.publish_debug(state, math.degrees(self.steer_cmd.angular_position), target, target_speed)
        if state != self.last_state:
            self.get_logger().info(f"lane control: {state}")
            self.last_state = state

        if self.dry_run:
            return

        joy_enable = self.check_joystick_enable()

        if joy_enable == 1 and not self.pacmod_enable:
            # joystick enable when vehicle disabled
            self.global_cmd.enable = True
            self.global_cmd.clear_override = True
            self.global_pub.publish(self.global_cmd)
            self.brake_cmd.command = 0.0
            self.brake_pub.publish(self.brake_cmd)
            self.accel_cmd.command = 0.0
            self.accel_pub.publish(self.accel_cmd)
            self.turn_cmd.command = 3
            self.turn_pub.publish(self.turn_cmd)
            self.get_logger().warn('Joystick enabled, Pacmod enabled, forward gear engaged')

        elif joy_enable == 0 and self.pacmod_enable:
            # joystick disable when vehicle enabled
            self.global_cmd.enable = False
            self.turn_cmd.command = 1
            self.turn_pub.publish(self.turn_cmd)
            self.gear_cmd.command = NEUTRAL
            self.gear_pub.publish(self.gear_cmd)
            self.global_pub.publish(self.global_cmd)
            self.get_logger().warn('Joystick Disabled, Pacmod disabled')

        elif joy_enable != 0 and self.pacmod_enable:
            if state.startswith("stop"):
                self.stop(state)
            else:
                self.drive(target_speed)
            self.steer_pub.publish(self.steer_cmd)
            self.global_cmd.enable = True
            self.global_pub.publish(self.global_cmd)

    def stop(self, reason):
        """Ramp the brake up, hold it in FORWARD once stopped. Steering keeps its last command."""
        now = self.now_sec()
        if not self.is_stopping:
            self.is_stopping = True
            self.stop_start_time = now
            self.pid_speed.reset()
            self.kick_start_active = False
            self.get_logger().warn(f"Stopping ({reason}), speed {self.speed:.2f} m/s")
        elapsed = now - self.stop_start_time

        self.accel_cmd.command = 0.0
        brake = min(self.max_stop_brake, self.max_stop_brake * elapsed / self.ramp_duration)
        if self.speed < 0.05:
            brake = max(brake, self.hold_brake)
        self.brake_cmd.command = max(brake, min(self.brake_value, 0.8))
        self.accel_pub.publish(self.accel_cmd)
        self.brake_pub.publish(self.brake_cmd)
        self.gear_cmd.command = FORWARD
        self.gear_pub.publish(self.gear_cmd)

    def drive(self, target_speed):
        now = self.now_sec()
        if self.is_stopping:
            self.is_stopping = False
            self.get_logger().info("Lane back - resuming")

        # Shifting gear to drive if not already in drive (needs brake > 50%)
        if self.current_gear != FORWARD:
            self.get_logger().info(
                f"Attempting to shift to FORWARD. Current brake: {self.current_brake:.2f}. "
                "Press brake above 50% to proceed.", throttle_duration_sec=1.0)
            if self.current_brake > 0.50:
                self.gear_cmd.command = FORWARD
                self.gear_pub.publish(self.gear_cmd)

        speed_error = target_speed - self.speed
        if abs(speed_error) < 0.05:
            speed_error = 0.0
        pid_throttle_cmd = self.pid_speed.get_control(now, speed_error)
        pid_throttle_cmd = max(0.0, min(pid_throttle_cmd, self.max_accel))

        # E2 kick-start: hold exactly kick_start_accel from a standstill (see gem_gnss_control)
        if (self.vehicle_name == "e2" and self.current_gear == FORWARD
                and self.speed < self.kick_start_speed_threshold and target_speed > 0.0):
            if not self.kick_start_active:
                self.kick_start_active = True
                self.kick_start_end_time = now + self.kick_start_duration
                self.get_logger().info(
                    f"Kick-start: holding accel={self.kick_start_accel:.2f} for up to "
                    f"{self.kick_start_duration:.1f}s to break static friction")
            if now < self.kick_start_end_time:
                throttle_cmd = self.kick_start_accel
            else:
                self.kick_start_active = False
                throttle_cmd = pid_throttle_cmd
        else:
            self.kick_start_active = False
            throttle_cmd = pid_throttle_cmd

        # going faster than allowed (e.g. entering a loop): brake gently instead of coasting
        overspeed = self.speed - target_speed
        auto_brake = min(0.3, 0.2 * overspeed) if overspeed > 0.3 else 0.0
        if auto_brake > 0.0:
            throttle_cmd = 0.0

        self.accel_cmd.command = throttle_cmd
        self.brake_cmd.command = max(auto_brake, min(self.brake_value, 0.8))
        self.accel_pub.publish(self.accel_cmd)
        self.brake_pub.publish(self.brake_cmd)
        self.get_logger().info(
            f"speed {self.speed:.2f} -> {target_speed:.2f} m/s, throttle {throttle_cmd:.2f}, "
            f"brake {self.brake_cmd.command:.2f}, steer {math.degrees(self.steer_cmd.angular_position):.1f} deg",
            throttle_duration_sec=0.5)

    def destroy_node(self):
        self.timer.cancel()
        self.destroy_timer(self.timer)
        if not self.dry_run:
            self.get_logger().info("Publishing final disable command...")
            self.global_cmd.enable = False
            for _ in range(3):
                self.global_pub.publish(self.global_cmd)
                rclpy.spin_once(self, timeout_sec=0.05)
        self.get_logger().info("Destroying LanePurePursuit node")
        super().destroy_node()


def main(args=None):
    # See gem_gnss_control/pure_pursuit.py: disable rclpy's SIGINT handler so the context is
    # still alive when destroy_node() publishes the final disable command.
    rclpy.init(args=args, signal_handler_options=rclpy.SignalHandlerOptions.NO)
    node = LanePurePursuit()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
