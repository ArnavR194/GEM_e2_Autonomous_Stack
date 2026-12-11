"""Deterministic behavior FSM. All times are seconds on one shared clock."""

from collections import deque
from dataclasses import dataclass, fields
from enum import Enum
import math
from typing import Optional, Tuple


def _finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


class State(str, Enum):
    FAILSAFE = 'FAILSAFE'
    CRUISE = 'CRUISE'
    STOPPING_SIGN = 'STOPPING_SIGN'
    STOPPED_SIGN = 'STOPPED_SIGN'
    YIELD_PEDESTRIANS = 'YIELD_PEDESTRIANS'
    RESUME = 'RESUME'


@dataclass(frozen=True)
class Config:
    # Starting values for offline testing, not measured vehicle limits.
    cruise_speed_mps: float = 1.0
    resume_accel_mps2: float = 0.3
    decel_mps2: float = 0.8
    confidence_threshold: float = 0.5
    detection_range_m: float = 15.0
    stop_standoff_m: float = 3.0
    stop_tolerance_m: float = 0.25
    stopped_speed_mps: float = 0.05
    stopped_confirm_s: float = 0.3
    sign_hold_s: float = 3.0
    sign_confirm_k: int = 3
    sign_confirm_n: int = 5
    sign_cooldown_s: float = 5.0
    sign_absent_s: float = 2.0
    # A roadside sign leaves the camera view before the car reaches its stop point. If it was
    # last seen at most this far from the stop point, finish the approach on measured distance
    # travelled (speed report x dt) instead of waiting forever for it to reappear.
    sign_dead_reckon_m: float = 3.0
    # After a served stop, no new sign stop until the car has driven this far (standoff + past
    # the sign). The tracker can give the same sign a new ID after the stop; without this the car
    # saw a 'new' sign at its stop point and stopped again, over and over.
    sign_rearm_m: float = 6.0
    required_pedestrians: int = 2
    ped_exit_frames: int = 3
    ped_exit_confirm_s: float = 0.3
    corridor_clear_s: float = 0.7
    # An entered person not seen at all for this long stops blocking the release. Last seen
    # outside the path: they walked out of the camera view (people crossing close in front of the
    # car do), counted as crossed. Last seen inside it (tracker lost them / new ID): not counted.
    # Without this one lost track held the car forever, even after two real crossings.
    ped_lost_s: float = 3.0
    input_timeout_s: float = 0.5
    # /lane/path may be older than input_timeout_s: when the lane is briefly lost the lane
    # controller keeps following the remembered path for a few metres (gem_lane_control
    # coast_distance) and stops by itself after that, so a short lane gap is not a fault here
    lane_timeout_s: float = 0.5
    future_tolerance_s: float = 0.05

    def __post_init__(self):
        integers = {'sign_confirm_k', 'sign_confirm_n',
                    'required_pedestrians', 'ped_exit_frames'}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in integers:
                if type(value) is not int or value < 1:
                    raise ValueError(f'{field.name} must be a positive integer')
            elif not _finite_number(value) or value <= 0:
                raise ValueError(f'{field.name} must be finite and positive')
        if self.sign_confirm_k > self.sign_confirm_n:
            raise ValueError('sign_confirm_k must not exceed sign_confirm_n')
        if self.confidence_threshold > 1:
            raise ValueError('confidence_threshold must be <= 1')
        if self.stop_standoff_m >= self.detection_range_m:
            raise ValueError('stop_standoff_m must be less than detection_range_m')


@dataclass(frozen=True)
class Detection:
    """One tracked object, already associated with the vehicle's planned path.

    kind is 'stop_sign' or 'person'; track_id must remain stable across frames.
    forward_m is measured along base_link's forward axis, not pixel size or
    raw optical-axis depth. in_path includes the pedestrian's full footprint
    and clearance margin. relevant selects signs governing our lane and people
    associated with the route/crossing, including those waiting beside it.
    """

    kind: str
    track_id: str
    confidence: float
    forward_m: Optional[float]
    in_path: bool
    relevant: bool = True


@dataclass(frozen=True)
class DetectionFrame:
    stamp: float  # original camera acquisition time, even for empty frames
    detections: Tuple[Detection, ...] = ()


@dataclass(frozen=True)
class Decision:
    state: State
    target_speed_mps: float
    hold_brake: bool
    reason: str
    pedestrians_crossed: int
    active_sign_id: Optional[str]


@dataclass
class _Sign:
    track_id: str
    remaining_m: float
    last_seen: float
    holding: bool = False
    stopped_since: Optional[float] = None
    hold_since: Optional[float] = None
    pedestrian_wait_started: bool = False
    travelled_m: float = 0.0  # measured distance driven since the last range measurement


@dataclass
class _Pedestrian:
    last_seen: float
    blocking: bool = True
    seen_outside: bool = False   # last observation was outside the path
    exit_since: Optional[float] = None
    exit_frames: int = 0


class StopLogic:
    """Priority: invalid/stale inputs > pedestrian encounter > sign > cruise.

    Call step at the control rate. Repeated calls with the same frame do not
    add confirmation votes. Faults preserve stop/crossing obligations.
    """

    def __init__(self, config=None):
        self.config = config or Config()
        self.state = State.FAILSAFE
        self._last_now = None
        self._last_frame = None
        self._target = 0.0
        self._sign = None
        self._votes = {}
        # id -> (time served, last time seen). Rearm only after cooldown AND absence.
        self._served = {}
        # May start with people waiting beside the path, before any track enters.
        self._pedestrian_encounter = False
        self._pedestrians = {}
        self._crossed = set()
        self._clear_since = None
        self._driven_since_served = None   # metres driven since the last served sign stop

    def step(self, *, now, frame, speed_mps, speed_stamp, lane_stamp):
        c = self.config
        if not _finite_number(now):
            return self._fault('invalid control clock')
        previous_now = self._last_now
        self._last_now = now
        if previous_now is not None and now < previous_now:
            return self._fault('control clock moved backwards')
        dt = 0.0 if previous_now is None else now - previous_now
        if dt > c.input_timeout_s:
            self._reset_timers()
            self._target = 0.0
            dt = 0.0
        if frame is None:
            return self._fault('no detection frame')
        lane_fault = None
        for name, stamp, timeout in [('detections', frame.stamp, c.input_timeout_s),
                                     ('speed', speed_stamp, c.input_timeout_s),
                                     ('lane path', lane_stamp, c.lane_timeout_s)]:
            reason = None
            if not _finite_number(stamp):
                reason = f'missing/invalid {name} timestamp'
            elif now - stamp > timeout:
                reason = f'stale {name}'
            elif stamp - now > c.future_tolerance_s:
                reason = f'future {name} timestamp'
            if reason is None:
                continue
            if name != 'lane path':
                return self._fault(reason)
            # People standing on the lane hide its lines: keep counting their crossings from the
            # (fresh) detections, but stop and grant no hold/release time until the lane is back.
            lane_fault = reason
        if not _finite_number(speed_mps):
            return self._fault('invalid vehicle speed')
        if self._last_frame is not None and frame.stamp < self._last_frame:
            return self._fault('out-of-order detection frame')

        objects = []
        ids = set()
        for detection in frame.detections:
            if detection.kind not in ('stop_sign', 'person'):
                return self._fault('unsupported detection kind')
            if (not isinstance(detection.track_id, str) or not detection.track_id
                    or detection.track_id in ids):
                return self._fault('missing/duplicate stable track ID')
            ids.add(detection.track_id)
            if (not isinstance(detection.in_path, bool)
                    or not isinstance(detection.relevant, bool)
                    or not _finite_number(detection.confidence)
                    or not 0 <= detection.confidence <= 1):
                return self._fault('invalid detection confidence/path flags')
            if detection.confidence < c.confidence_threshold:
                continue
            if not detection.relevant and not (
                    detection.kind == 'person' and detection.track_id in self._pedestrians
                    and _finite_number(detection.forward_m)):
                # An entered pedestrian stays followed while walking away from the route, so
                # their exit can still be confirmed.
                continue
            if (not _finite_number(detection.forward_m)
                    or detection.forward_m < 0):
                return self._fault('missing/invalid obstacle distance')
            objects.append(detection)

        if self._sign is not None:
            self._sign.travelled_m += abs(speed_mps) * dt
        if self._driven_since_served is not None:
            self._driven_since_served += abs(speed_mps) * dt

        if frame.stamp != self._last_frame:
            if (self._last_frame is not None
                    and frame.stamp - self._last_frame > c.input_timeout_s):
                self._reset_timers()
                self._target = 0.0
                dt = 0.0
            self._last_frame = frame.stamp
            self._process_frame(frame.stamp, objects, speed_mps)

        if lane_fault is not None:
            self._reset_timers(keep_pedestrian_exits=True)
            return self._decision(State.FAILSAFE, 0.0, lane_fault)

        # Maintain sign obligations even while pedestrians have priority.
        sign = self._sign
        if sign is not None:
            remaining = self._sign_remaining(sign, now)
            near = remaining is not None and remaining <= c.stop_tolerance_m
            stationary = abs(speed_mps) <= c.stopped_speed_mps
            if stationary and (sign.holding or near):
                if sign.stopped_since is None:
                    sign.stopped_since = now
                if now - sign.stopped_since >= c.stopped_confirm_s:
                    sign.holding = True
                    if sign.hold_since is None:
                        sign.hold_since = now
                    if now - sign.hold_since >= c.sign_hold_s:
                        self._served[sign.track_id] = (now, sign.last_seen)
                        self._sign = None
                        self._driven_since_served = 0.0
            else:
                sign.stopped_since = None
                sign.hold_since = None

        if self._pedestrian_encounter:
            if (len(self._crossed) >= c.required_pedestrians
                    and not any(p.blocking for p in self._pedestrians.values())):
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since >= c.corridor_clear_s:
                    self._pedestrians.clear()
                    self._crossed.clear()
                    self._clear_since = None
                    self._pedestrian_encounter = False
            else:
                self._clear_since = None
            if self._pedestrian_encounter:
                return self._decision(State.YIELD_PEDESTRIANS, 0.0,
                                      f'waiting for {c.required_pedestrians} crossings '
                                      f'and a clear corridor; {len(self._crossed)} complete')

        sign = self._sign
        if sign is not None:
            if sign.holding:
                return self._decision(State.STOPPED_SIGN, 0.0, 'timed full stop')
            remaining = self._sign_remaining(sign, now)
            if remaining is None:
                return self._decision(State.STOPPING_SIGN, 0.0,
                                      'latched sign lost; waiting for distance recovery')
            cap = math.sqrt(2 * c.decel_mps2
                            * max(0.0, remaining - c.stop_tolerance_m))
            target = min(c.cruise_speed_mps, cap,
                         self._target + c.resume_accel_mps2 * dt)
            reason = ('approaching stop point' if now - sign.last_seen <= c.input_timeout_s
                      else 'sign out of view; stopping on distance travelled')
            return self._decision(State.STOPPING_SIGN, target, reason)

        target = min(c.cruise_speed_mps, self._target + c.resume_accel_mps2 * dt)
        state = State.CRUISE if target >= c.cruise_speed_mps else State.RESUME
        return self._decision(state, target, 'path clear')

    def _process_frame(self, stamp, objects, speed_mps):
        c = self.config
        signs = {d.track_id: d for d in objects if d.kind == 'stop_sign'}
        for track_id, (served_at, last_seen) in list(self._served.items()):
            if track_id in signs:
                self._served[track_id] = (served_at, stamp)
            elif (stamp - served_at >= c.sign_cooldown_s
                  and stamp - last_seen >= c.sign_absent_s):
                del self._served[track_id]

        rearmed = (self._driven_since_served is None
                   or self._driven_since_served >= c.sign_rearm_m)
        candidates = {k: d for k, d in signs.items()
                      if rearmed and d.forward_m <= c.detection_range_m and k not in self._served}
        for track_id in set(self._votes) | set(candidates):
            votes = self._votes.setdefault(track_id, deque(maxlen=c.sign_confirm_n))
            votes.append(track_id in candidates)
            if not any(votes):
                del self._votes[track_id]
        if self._sign is None:
            confirmed = [d for k, d in candidates.items()
                         if sum(self._votes[k]) >= c.sign_confirm_k]
            if confirmed:
                nearest = min(confirmed, key=lambda d: d.forward_m)
                self._sign = _Sign(nearest.track_id,
                                   nearest.forward_m - c.stop_standoff_m, stamp)
        if self._sign is not None and self._sign.track_id in signs:
            detection = signs[self._sign.track_id]
            self._sign.remaining_m = detection.forward_m - c.stop_standoff_m
            self._sign.last_seen = stamp
            self._sign.travelled_m = 0.0

        sign = self._sign
        remaining = None if sign is None else self._sign_remaining(sign, stamp)
        at_sign_stop = (sign is not None and abs(speed_mps) <= c.stopped_speed_mps
                        and (sign.holding
                             or (remaining is not None and remaining <= c.stop_tolerance_m)))
        if (at_sign_stop and not sign.pedestrian_wait_started
                and any(d.kind == 'person' and d.forward_m <= c.detection_range_m
                        for d in objects)):
            # Waiting people need not step into our path before we commit to wait.
            # Their mere presence does not count as an entered/completed crossing.
            self._pedestrian_encounter = True

        for detection in objects:
            if detection.kind != 'person':
                continue
            track_id = detection.track_id
            if detection.in_path and (detection.forward_m <= c.detection_range_m
                                      or track_id in self._pedestrians):
                self._pedestrian_encounter = True
                ped = self._pedestrians.setdefault(track_id, _Pedestrian(stamp))
                ped.last_seen = stamp
                ped.seen_outside = False
                ped.blocking = True
                ped.exit_since = None
                ped.exit_frames = 0
            elif not detection.in_path and track_id in self._pedestrians:
                ped = self._pedestrians[track_id]
                ped.last_seen = stamp
                ped.seen_outside = True
                if ped.blocking:
                    if ped.exit_since is None:
                        ped.exit_since = stamp
                    ped.exit_frames += 1
                    if (ped.exit_frames >= c.ped_exit_frames
                            and stamp - ped.exit_since >= c.ped_exit_confirm_s):
                        ped.blocking = False
                        self._crossed.add(track_id)
        if sign is not None and self._pedestrian_encounter:
            # Apply the quota once per sign stop. Otherwise the same people still
            # visible outside the path could restart it after their two exits.
            sign.pedestrian_wait_started = True
        # A missing track is not evidence that a pedestrian has crossed.
        observed_people = {d.track_id for d in objects if d.kind == 'person'}
        for track_id, ped in self._pedestrians.items():
            if track_id not in observed_people and ped.blocking:
                ped.exit_since = None
                ped.exit_frames = 0
                if stamp - ped.last_seen >= c.ped_lost_s:
                    ped.blocking = False
                    if ped.seen_outside:
                        self._crossed.add(track_id)   # walked out of view after leaving the path

    def _sign_remaining(self, sign, now):
        """Distance left to the stop point, or None if it is unknown.

        Visible (seen within input_timeout_s): the last range measurement, as before.
        Out of view: last measurement minus measured distance travelled, but only if the sign
        was last seen within sign_dead_reckon_m of the stop point. Elapsed time alone never
        counts; a sign lost farther away must be seen again.
        """
        c = self.config
        if now - sign.last_seen <= c.input_timeout_s:
            return sign.remaining_m
        if sign.remaining_m <= c.sign_dead_reckon_m:
            return sign.remaining_m - sign.travelled_m
        return None

    def _reset_timers(self, keep_pedestrian_exits=False):
        self._votes.clear()
        self._clear_since = None
        if self._sign is not None:
            self._sign.stopped_since = None
            self._sign.hold_since = None
        if keep_pedestrian_exits:
            return
        for ped in self._pedestrians.values():
            ped.exit_since = None
            ped.exit_frames = 0

    def _fault(self, reason):
        self._reset_timers()
        return self._decision(State.FAILSAFE, 0.0, reason)

    def _decision(self, state, target, reason):
        self.state = state
        self._target = target
        return Decision(state, target, target == 0.0, reason, len(self._crossed),
                        self._sign.track_id if self._sign else None)
