#!/usr/bin/env python3
"""
Camera lane following: /lane/path (gem_lane_detection) -> pure pursuit + speed PID -> PACMod.

Adapted from gem_gnss_control/pure_pursuit.py. Kept as-is: joystick enable (LB+RB) / disable (LB),
PACMod override disengage, disable on shutdown, speed PID + Butterworth filter, e2 0.3 launch throttle,
brake ramp, gear-shift-needs-brake rule. Changed:
  * steering follows the camera path in base_link (shifted to the rear axle), no GPS / map frame
  * lane loss: keep following the last path, carried along with the car's own motion (speed +
    steering, bicycle model), at reduced speed for up to coast_distance metres of driving; only
    then brake to a stop. A fixed 0.5 s window left the car stopped on curves, where a stationary
    car never sees the lane again
  * at a standstill, steering changes under standstill_steer_deadband are held so the wheels do not hunt
  * in steady turns, a learned gain scales the front wheel angle so the car does not settle
    outside the curve when it turns less than commanded (SteerGainAdapter)
  * FORWARD is engaged automatically after enable: hold shift_brake (0.8), shift once PACMod
    reports more than 50% brake, or after shift_fallback_s of holding it if the report reads low.
    With 0.6 held and the report as the only trigger, the e2 never shifted until the operator
    pulled the joystick brake
  * launch: from a standstill in FORWARD, hold a fixed base throttle (launch_accel, the e2's 0.3)
    with the brake released until the car passes launch_exit_speed; only then the speed PID. The
    e2 does not move on a sustained 0.5, so the old kick-start falling back to the PID after 1 s
    could leave it sitting
  * steering command is low-pass filtered (steer_filter_tau) against frame-to-frame lane noise
  * while enabled but not moving for more than a few seconds, the reason is logged
  * the joystick brake is ignored while it reads exactly 0.5 before the trigger was ever moved
    (Linux reports an untouched trigger as 0.0, which joystick_command maps to 50% brake)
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

from .pure_pursuit_core import (PID, OnlineFilter, PathMemory, SteerGainAdapter,
                                curvature_speed_limit, front2steer, path_offset_heading,
                                pure_pursuit_steer, steer2front)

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
        self.declare_parameter('hold_speed', 0.8)       # m/s while coasting on the remembered path
        self.declare_parameter('max_accel', 0.5)
        # lane loss: a path older than this is "lost"; keep following the remembered path (moved
        # with the car's own motion) for up to coast_distance metres of driving, then stop
        self.declare_parameter('path_fresh_timeout', 0.3)
        self.declare_parameter('coast_distance', 4.0)
        # standstill steering: below this speed, steering changes smaller than the deadband
        # (steering-wheel degrees) are not sent, so the wheels do not hunt while parked
        self.declare_parameter('standstill_speed', 0.2)
        self.declare_parameter('standstill_steer_deadband', 30.0)
        # first-order low-pass on the steering wheel command (s); 0 = off
        self.declare_parameter('steer_filter_tau', 0.15)
        # curve steering gain: learned in steady turns from the car's offset to the path, so it
        # does not settle outside the loops if it turns less than commanded. 0 = off (gain 1)
        self.declare_parameter('steer_gain_rate', 0.15)
        self.declare_parameter('steer_gain_min', 0.8)
        self.declare_parameter('steer_gain_max', 1.5)
        # optional speed limit from the stop-sign / pedestrian logic ('' = not used)
        self.declare_parameter('speed_limit_topic', '')
        self.declare_parameter('speed_limit_timeout', 0.5)
        # stopping
        self.declare_parameter('max_stop_brake', 0.7)
        self.declare_parameter('stop_ramp_duration', 1.5)
        self.declare_parameter('hold_brake', 0.6)       # brake held when stopped
        # engaging FORWARD: PACMod shifts only above 50% brake. Hold shift_brake, shift when the
        # brake report passes 0.5 or after shift_fallback_s of holding it
        self.declare_parameter('shift_brake', 0.8)
        self.declare_parameter('shift_fallback_s', 1.5)
        # launch from a standstill: fixed base throttle until rolling (the e2 needs exactly ~0.3,
        # see gem_gnss_control/pure_pursuit.py), then the speed PID
        self.declare_parameter('launch_accel', 0.3)
        self.declare_parameter('launch_start_speed', 0.10)   # below this the car counts as stopped
        self.declare_parameter('launch_exit_speed', 0.5)     # hand over to the PID above this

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
        self.memory = PathMemory(self.wheelbase, p('path_fresh_timeout'), p('coast_distance'))
        self.standstill_speed = p('standstill_speed')
        self.standstill_deadband = p('standstill_steer_deadband')
        self.steer_filter_tau = p('steer_filter_tau')
        self.steer_gain = SteerGainAdapter(rate=p('steer_gain_rate'), lo=p('steer_gain_min'),
                                           hi=p('steer_gain_max'))
        self.speed_limit_timeout = p('speed_limit_timeout')
        self.max_stop_brake = p('max_stop_brake')
        self.ramp_duration = p('stop_ramp_duration')
        self.hold_brake = p('hold_brake')
        self.shift_brake = p('shift_brake')
        self.shift_fallback_s = p('shift_fallback_s')
        self.launch_accel = p('launch_accel')
        self.launch_start_speed = p('launch_start_speed')
        self.launch_exit_speed = p('launch_exit_speed')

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
        self.create_subscription(SystemRptFloat, '/pacmod/steering_rpt', self.steer_rpt_callback, 10)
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
        self.gain_pub = self.create_publisher(Float32, '/lane_control/steer_gain', 10)
        self.xte_pub = self.create_publisher(Float32, '/lane_control/cross_track', 10)
        self.heading_pub = self.create_publisher(Float32, '/lane_control/heading_error', 10)
        self.curvature_pub = self.create_publisher(Float32, '/lane_control/curvature', 10)

        # Commands
        self.global_cmd = GlobalCmd(enable=False, clear_override=True, ignore_override=False)
        self.gear_cmd = SystemCmdInt(command=NEUTRAL)
        self.brake_cmd = SystemCmdFloat(command=0.0)
        self.accel_cmd = SystemCmdFloat(command=0.0)
        self.turn_cmd = SystemCmdInt(command=1)  # no signal
        self.steer_cmd = PositionWithSpeed(angular_position=0.0, angular_velocity_limit=4.0)

        # State
        self.speed = 0.0
        self.steer_rpt_deg = None      # measured steering wheel angle, for the coasting model
        self.steer_rpt_time = None
        self.last_tick = None
        self.brake_touched = False
        self.still_since = None        # when the car (enabled) last started standing still
        self.pacmod_enable = False
        self.pacmod_override_active = False
        self.brake_value = 0.0
        self.current_brake = 0.0
        self.current_gear = NEUTRAL
        self.is_stopping = False
        self.stop_start_time = 0.0
        self.launching = False
        self.launch_start_time = 0.0
        self.engage_start_time = None  # when drive() started holding the brake to shift
        self.steer_filtered = None     # low-passed steering wheel target (deg)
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
        path = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses])
        self.memory.set_path(path, Time.from_msg(msg.header.stamp).nanoseconds * 1e-9)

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
        # An Xbox trigger reads 0.0 on Linux until it is first pulled, and joystick_command maps
        # 0.0 to a brake of exactly 0.5: the car would drive against half brake until the trigger
        # is touched. Ignore that value until the trigger has moved once.
        if not self.brake_touched:
            if abs(msg.data - 0.5) < 1e-6:
                self.get_logger().warn(
                    'Joystick brake reads 0.5 (trigger never moved): ignoring it until you pull '
                    'and release the brake trigger once', throttle_duration_sec=5.0)
                self.brake_value = 0.0
                return
            self.brake_touched = True
        self.brake_value = msg.data

    def steer_rpt_callback(self, msg):
        self.steer_rpt_deg = math.degrees(msg.output)
        self.steer_rpt_time = self.now_sec()

    def brake_rpt_callback(self, msg):
        self.current_brake = msg.output

    def shift_rpt_callback(self, msg):
        self.current_gear = msg.output

    # ---- helpers ----------------------------------------------------------------------------
    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def front_wheel_rad(self):
        """Current front wheel angle: measured if PACMod reports it, else what we command."""
        fresh = self.steer_rpt_time is not None and self.now_sec() - self.steer_rpt_time < 0.5
        steer = self.steer_rpt_deg if fresh else math.degrees(self.steer_cmd.angular_position)
        return math.radians(steer2front(steer))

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

    def compute(self, dt=0.0):
        """
        Steering and target speed for this tick, without commanding anything.
        Returns (state, steer_deg or None, target, target_speed).
        """
        state, path, _ = self.memory.current(self.now_sec())
        limit = self.external_speed_limit()
        if state == "stop":
            return "stop_lane_lost", None, None, 0.0

        cmd = pure_pursuit_steer(path, self.speed, self.look_ahead, self.wheelbase, self.rear_axle_offset)
        if cmd is None:
            return "stop_no_path_ahead", None, None, 0.0
        # learn the curve steering gain only from camera paths (not the remembered one)
        offset = path_offset_heading(path) if state == "track" else None
        xte = None if offset is None else offset[0]
        gain = self.steer_gain.update(xte, cmd["curvature"], self.speed, dt if state == "track" else 0.0)
        if offset is not None:
            # for run analysis (scripts/analyze_run.py): + = lane centre / lane direction LEFT of car
            self.xte_pub.publish(Float32(data=float(offset[0])))
            self.heading_pub.publish(Float32(data=float(offset[1])))
        self.curvature_pub.publish(Float32(data=float(cmd["curvature"])))
        self.gain_pub.publish(Float32(data=float(gain)))
        cmd["steering_wheel_deg"] = front2steer(cmd["front_wheel_deg"] * gain)

        target_speed = curvature_speed_limit(cmd["curvature"], self.max_lat_accel, self.desired_speed)
        if state == "coast":
            target_speed = min(target_speed, self.hold_speed)
        if limit is not None:
            target_speed = min(target_speed, limit)
            if limit <= 0.0:
                return "stop_speed_limit", cmd["steering_wheel_deg"], cmd["target"], 0.0
        return state, cmd["steering_wheel_deg"], cmd["target"], target_speed

    # ---- main loop --------------------------------------------------------------------------
    def control_loop(self):
        now = self.now_sec()
        dt = 0.0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        # carry the remembered path along with the car (no-op while a fresh path arrives)
        self.memory.advance(self.speed, self.front_wheel_rad(), dt)

        state, steer_deg, target, target_speed = self.compute(dt)
        if steer_deg is not None:
            # low-pass the target: lane noise moved the wheel every frame
            if self.steer_filtered is None or self.steer_filter_tau <= 0.0:
                self.steer_filtered = steer_deg
            else:
                a = dt / (self.steer_filter_tau + dt) if dt > 0.0 else 0.0
                self.steer_filtered += a * (steer_deg - self.steer_filtered)
            steer_deg = self.steer_filtered
            current = math.degrees(self.steer_cmd.angular_position)
            parked = abs(self.speed) < self.standstill_speed
            if not parked or abs(steer_deg - current) > self.standstill_deadband:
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
            self.engage_start_time = None
            self.launching = False
            self.get_logger().warn('Joystick enabled, Pacmod enabled; engaging FORWARD next')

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
            self.explain_standstill(now, state, target_speed)
        else:
            self.still_since = None

    def explain_standstill(self, now, state, target_speed):
        """Enabled but not moving for > 3 s: say why, every 3 s (the car otherwise just sits)."""
        if abs(self.speed) > 0.1:
            self.still_since = None
            return
        if self.still_since is None:
            self.still_since = now
            return
        waited = now - self.still_since
        if waited < 3.0:
            return
        if state == "stop_lane_lost":
            why = ("no lane path: lane detection has not found the lane (or it was lost for more "
                   "than coast_distance). Check /lane/path and /lane/debug_image")
        elif state == "stop_speed_limit":
            why = ("the stop logic requests speed 0 (FAILSAFE, stop sign or pedestrian): "
                   "ros2 topic echo /behavior/status")
        elif state.startswith("stop"):
            why = f"{state}: the lane path has no point ahead of the car"
        elif self.current_gear != FORWARD:
            why = (f"engaging FORWARD: gear report {self.current_gear}, brake report "
                   f"{self.current_brake:.2f} (needs > 0.50 to shift)")
        else:
            why = (f"in FORWARD, target {target_speed:.2f} m/s, throttle {self.accel_cmd.command:.2f}, "
                   f"brake cmd {self.brake_cmd.command:.2f}, brake report {self.current_brake:.2f}"
                   " - if throttle > 0.3 and brake ~0, the car should be moving: check PACMod")
        self.get_logger().warn(f"Not moving for {waited:.0f} s: {why}", throttle_duration_sec=3.0)

    def stop(self, reason):
        """Ramp the brake up, hold it in FORWARD once stopped. Steering keeps its last command."""
        now = self.now_sec()
        if not self.is_stopping:
            self.is_stopping = True
            self.stop_start_time = now
            self.pid_speed.reset()
            self.launching = False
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

        # Engage FORWARD before anything else. PACMod only shifts with more than 50% brake: hold
        # shift_brake, shift once the brake report confirms it (or after shift_fallback_s, in case
        # the report reads low), then release and launch. No throttle meanwhile.
        if self.current_gear != FORWARD:
            if self.engage_start_time is None:
                self.engage_start_time = now
            held = now - self.engage_start_time
            self.accel_cmd.command = 0.0
            self.brake_cmd.command = max(self.shift_brake, min(self.brake_value, 0.8))
            self.accel_pub.publish(self.accel_cmd)
            self.brake_pub.publish(self.brake_cmd)
            if self.current_brake > 0.50 or held > self.shift_fallback_s:
                self.gear_cmd.command = FORWARD
                self.gear_pub.publish(self.gear_cmd)
            self.pid_speed.reset()
            self.launching = False
            self.get_logger().info(
                f"Engaging FORWARD: brake cmd {self.brake_cmd.command:.2f}, brake report "
                f"{self.current_brake:.2f}, gear report {self.current_gear}, {held:.1f} s",
                throttle_duration_sec=1.0)
            if held > 3.0 * self.shift_fallback_s:
                self.get_logger().warn(
                    f"Still not in FORWARD after {held:.0f} s (gear report {self.current_gear}, brake "
                    f"report {self.current_brake:.2f}): check /pacmod/shift_rpt and /pacmod/brake_rpt",
                    throttle_duration_sec=3.0)
            return
        self.engage_start_time = None

        # Launch: from a standstill hold a fixed base throttle, brake released, until rolling.
        if self.speed < self.launch_start_speed and target_speed > 0.0 and not self.launching:
            self.launching = True
            self.launch_start_time = now
            self.pid_speed.reset()
            self.get_logger().info(f"Launch: base throttle {self.launch_accel:.2f} until "
                                   f"{self.launch_exit_speed:.2f} m/s")
        if self.launching and (self.speed >= self.launch_exit_speed or target_speed <= 0.0):
            self.launching = False
            self.pid_speed.reset()
            self.get_logger().info(f"Launch done at {self.speed:.2f} m/s after "
                                   f"{now - self.launch_start_time:.1f} s; speed PID")
        if self.launching:
            if now - self.launch_start_time > 5.0:
                self.get_logger().warn(
                    f"Launch: {now - self.launch_start_time:.0f} s at throttle {self.launch_accel:.2f} "
                    f"and still {self.speed:.2f} m/s; brake report {self.current_brake:.2f}",
                    throttle_duration_sec=3.0)
            self.accel_cmd.command = self.launch_accel
            self.brake_cmd.command = min(self.brake_value, 0.8)
            self.accel_pub.publish(self.accel_cmd)
            self.brake_pub.publish(self.brake_cmd)
            return

        speed_error = target_speed - self.speed
        if abs(speed_error) < 0.05:
            speed_error = 0.0
        throttle_cmd = self.pid_speed.get_control(now, speed_error)
        throttle_cmd = max(0.0, min(throttle_cmd, self.max_accel))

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
