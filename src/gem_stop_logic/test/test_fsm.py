"""Behavior scenarios; runnable with unittest without ROS or ML dependencies."""

from dataclasses import replace
import math
import unittest

from gem_stop_logic import Config, Detection, DetectionFrame, State, StopLogic


def sign(distance=3.0, track='s1', confidence=0.9):
    return Detection('stop_sign', track, confidence, distance, False)


def person(track='p1', inside=True, distance=5.0):
    return Detection('person', track, 0.9, distance, inside)


class BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(resume_accel_mps2=2.0, stopped_confirm_s=0.2,
                             sign_hold_s=0.5, sign_cooldown_s=1.0,
                             sign_absent_s=0.3, ped_exit_frames=2,
                             ped_exit_confirm_s=0.1, corridor_clear_s=0.3)
        self.fsm = StopLogic(self.config)
        self.time = 10.0

    def tick(self, *objects, speed=0.0, dt=0.1, **overrides):
        self.time = round(self.time + dt, 6)
        arguments = dict(now=self.time, frame=DetectionFrame(self.time, objects),
                         speed_mps=speed, speed_stamp=self.time, lane_stamp=self.time)
        arguments.update(overrides)
        return self.fsm.step(**arguments)

    def repeat(self, count, *objects, **kwargs):
        for _ in range(count):
            decision = self.tick(*objects, **kwargs)
        return decision

    def confirm_sign(self, distance=3.0):
        return self.repeat(3, sign(distance))

    def cross(self, track):
        self.tick(person(track))
        # Enough source frames AND enough elapsed time are required for exit.
        return self.repeat(3, person(track, inside=False))

    def test_startup_requires_all_streams_and_recovers_with_ramp(self):
        decision = self.tick(frame=None)
        self.assertEqual(decision.state, State.FAILSAFE)
        self.assertEqual(decision.target_speed_mps, 0)
        self.assertTrue(decision.hold_brake)
        decision = self.tick()
        self.assertEqual(decision.state, State.RESUME)
        self.assertLessEqual(decision.target_speed_mps, 0.2 + 1e-8)
        self.assertEqual(self.repeat(6).state, State.CRUISE)

    def test_one_frame_false_sign_does_not_stop(self):
        self.repeat(7)
        self.assertEqual(self.tick(sign()).state, State.CRUISE)
        self.assertEqual(self.repeat(6).state, State.CRUISE)

    def test_confirmation_is_per_track_and_supports_missed_frames(self):
        self.tick(sign(track='a'))
        self.tick(sign(track='b'))
        self.tick(sign(track='a'))
        self.assertIsNone(self.tick().active_sign_id)
        decision = self.tick(sign(track='a'))
        self.assertEqual(decision.active_sign_id, 'a')

    def test_timer_ticks_do_not_count_as_detection_frames(self):
        self.tick(sign())
        frame = DetectionFrame(self.time, (sign(),))
        for _ in range(4):
            decision = self.tick(dt=0.01, frame=frame)
        self.assertIsNone(decision.active_sign_id)

    def test_sign_uses_distance_speed_cap(self):
        self.repeat(7, speed=1.0)
        decision = self.confirm_sign(3.4)
        expected = math.sqrt(2 * self.config.decel_mps2 * (0.4 - 0.25))
        self.assertAlmostEqual(decision.target_speed_mps, expected)
        self.assertEqual(decision.state, State.STOPPING_SIGN)

    def test_stationary_far_from_sign_does_not_complete_stop(self):
        self.confirm_sign(9.0)
        decision = self.repeat(20, sign(9.0))
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertEqual(decision.active_sign_id, 's1')

    def test_hold_starts_after_measured_full_stop_and_restarts_if_rolling(self):
        self.confirm_sign()
        self.assertEqual(self.repeat(10, sign(), speed=0.3).state, State.STOPPING_SIGN)
        self.assertEqual(self.repeat(4, sign()).state, State.STOPPED_SIGN)
        self.tick(sign(), speed=0.3)
        self.assertEqual(self.repeat(4, sign()).state, State.STOPPED_SIGN)
        self.assertEqual(self.repeat(7, sign()).state, State.RESUME)

    def test_served_sign_not_retriggered_even_after_cooldown_if_still_visible(self):
        self.confirm_sign()
        decision = self.repeat(40, sign())
        self.assertEqual(decision.state, State.CRUISE)
        self.assertIsNone(decision.active_sign_id)
        self.repeat(70, speed=1.0)   # drive on (past sign_rearm_m), e.g. the next lap
        self.assertEqual(self.confirm_sign().active_sign_id, 's1')

    def test_different_sign_is_not_suppressed_by_previous_sign(self):
        self.confirm_sign()
        self.repeat(12, sign())
        self.repeat(70, speed=1.0)   # drive on past sign_rearm_m
        decision = self.repeat(3, sign(track='s2'))
        self.assertEqual(decision.active_sign_id, 's2')

    def test_same_sign_with_new_track_id_after_stop_does_not_stop_again(self):
        # the tracker re-IDs the sign the car just stopped at: it must drive on, not stop again
        self.confirm_sign()
        self.assertIn(self.repeat(12, sign()).state, (State.RESUME, State.CRUISE))  # served
        for _ in range(20):
            decision = self.tick(sign(track='s1-new'), speed=0.2)
            self.assertNotEqual(decision.state, State.STOPPING_SIGN)
            self.assertIsNone(decision.active_sign_id)
        self.assertGreater(decision.target_speed_mps, 0)
        # once it has driven sign_rearm_m, a sign ahead counts again
        self.repeat(60, speed=1.0)   # 0.4 + 6.0 m driven since the stop
        self.assertEqual(self.repeat(3, sign(8.0, track='s3')).active_sign_id, 's3')

    def test_lost_sign_remains_latched_until_recovered(self):
        self.confirm_sign(8.0)
        decision = self.repeat(8)
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertEqual(decision.target_speed_mps, 0)
        self.assertEqual(decision.active_sign_id, 's1')
        self.assertGreater(self.tick(sign(6.0)).target_speed_mps, 0)

    def test_sign_leaving_view_near_stop_point_finishes_on_distance_travelled(self):
        # last seen 2.0 m short of the stop point (5 m away, 3 m standoff), then out of view
        self.confirm_sign(5.0)
        decision = self.repeat(6, speed=1.0)
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertGreater(decision.target_speed_mps, 0)  # keeps rolling toward the stop point
        # 6 ticks x 0.1 s x 1 m/s = 0.6 m driven; 1.4 m left
        cap = math.sqrt(2 * self.config.decel_mps2 * (2.0 - 0.6 - 0.25))
        self.assertAlmostEqual(decision.target_speed_mps, min(cap, self.config.cruise_speed_mps))
        self.repeat(14, speed=1.0)  # 2.0 m in total: at the stop point
        self.assertEqual(self.tick(speed=1.0).target_speed_mps, 0)
        self.assertEqual(self.repeat(4).state, State.STOPPED_SIGN)
        self.assertEqual(self.repeat(7).state, State.RESUME)

    def test_sign_lost_far_from_stop_point_does_not_use_distance_travelled(self):
        self.confirm_sign(8.0)  # 5 m short of the stop point > sign_dead_reckon_m
        self.repeat(30, speed=1.0)
        decision = self.repeat(10)
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertEqual(decision.target_speed_mps, 0)

    def test_stationary_out_of_view_short_of_stop_point_does_not_complete_stop(self):
        self.confirm_sign(5.0)
        decision = self.repeat(20)  # never moves: 2 m left, so no full stop at the sign
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertGreater(decision.target_speed_mps, 0)

    def test_pedestrian_stops_immediately(self):
        self.repeat(7)
        decision = self.tick(person())
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        self.assertEqual(decision.target_speed_mps, 0)

    def test_pedestrian_outside_path_does_not_start_encounter(self):
        self.repeat(7)
        self.assertEqual(self.tick(person(inside=False)).state, State.CRUISE)

    def test_two_distinct_crossings_then_clear_interval_then_resume(self):
        decision = self.cross('p1')
        self.assertEqual(decision.pedestrians_crossed, 1)
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)
        decision = self.cross('p2')
        self.assertEqual(decision.pedestrians_crossed, 2)
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        decision = self.repeat(6)
        self.assertEqual(decision.state, State.RESUME)
        self.assertGreater(decision.target_speed_mps, 0)

    def test_lost_track_is_not_a_completed_crossing(self):
        self.tick(person())
        decision = self.repeat(30)
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        self.assertEqual(decision.pedestrians_crossed, 0)

    def test_lost_track_stops_blocking_after_ped_lost_s_but_is_not_counted(self):
        # p2's track is lost inside the path (tracker drop / ID switch); p1 and p3 cross
        self.cross('p1')
        self.tick(person('p2'))
        self.assertEqual(self.cross('p3').pedestrians_crossed, 2)
        self.assertEqual(self.repeat(20).state, State.YIELD_PEDESTRIANS)  # p2 lost < 3 s
        decisions = [self.tick() for _ in range(20)]  # lost 3 s, then the clear interval
        # p2 was never seen leaving the path: it stops blocking but is not counted
        self.assertEqual(max(d.pedestrians_crossed for d in decisions), 2)
        decision = decisions[-1]
        self.assertIn(decision.state, (State.RESUME, State.CRUISE))

    def test_two_people_crossing_at_once_from_opposite_sides(self):
        self.repeat(7)
        decision = self.tick(person('p1'), person('p2'))
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        self.repeat(10, person('p1'), person('p2'))      # both on the road
        decision = self.repeat(3, person('p1', inside=False), person('p2', inside=False))
        self.assertEqual(decision.pedestrians_crossed, 2)
        self.assertIn(self.repeat(6).state, (State.RESUME, State.CRUISE))

    def test_simultaneous_crossing_with_tracker_id_switch_when_they_pass(self):
        # they overlap in the image mid-road: p2's track is lost and the person comes back as p3
        self.repeat(7)
        self.repeat(5, person('p1'), person('p2'))
        self.repeat(5, person('p1'), person('p3'))
        decision = self.repeat(3, person('p1', inside=False), person('p3', inside=False))
        self.assertEqual(decision.pedestrians_crossed, 2)
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)  # p2 lost < ped_lost_s
        self.assertIn(self.repeat(30).state, (State.RESUME, State.CRUISE))

    def test_person_leaving_the_view_after_exiting_the_path_counts_after_ped_lost_s(self):
        # crossing close in front of the car: seen outside the path once, then out of view
        for track in ('p1', 'p2'):
            self.tick(person(track))
            self.tick(person(track, inside=False))
            self.assertEqual(self.repeat(25).state, State.YIELD_PEDESTRIANS)
            decision = self.repeat(6)
        self.assertEqual(decision.pedestrians_crossed, 2)
        self.assertIn(self.repeat(6).state, (State.RESUME, State.CRUISE))

    def test_entered_person_is_followed_after_walking_out_of_the_relevant_zone(self):
        self.tick(person('p1'))
        far_side = replace(person('p1', inside=False), relevant=False)
        self.assertEqual(self.repeat(3, far_side).pedestrians_crossed, 1)
        # someone who never entered stays ignored
        self.assertEqual(self.repeat(3, replace(person('p9'), relevant=False))
                         .pedestrians_crossed, 1)

    def test_crossings_still_count_while_the_lane_path_is_stale(self):
        # people standing on the lane hide its lines; the car stays stopped, crossings count
        stale = dict(lane_stamp=None)
        self.tick(person('p1'))
        decision = self.repeat(3, person('p1', inside=False), **stale)
        self.assertEqual(decision.state, State.FAILSAFE)
        self.assertEqual(decision.pedestrians_crossed, 1)
        self.tick(person('p2'), **stale)
        decision = self.repeat(3, person('p2', inside=False), **stale)
        self.assertEqual(decision.pedestrians_crossed, 2)
        self.assertEqual(self.repeat(10, **stale).state, State.FAILSAFE)  # no release without lane
        self.assertEqual(self.repeat(6).state, State.RESUME)

    def test_exit_requires_continuous_observation_and_not_duplicate_ticks(self):
        self.tick(person())
        self.tick(person(inside=False))
        self.repeat(4)  # track vanished before exit confirmation
        frame = DetectionFrame(self.time + 0.1, (person(inside=False),))
        for _ in range(3):
            decision = self.tick(frame=frame)
        self.assertEqual(decision.pedestrians_crossed, 0)
        self.assertEqual(self.repeat(3, person(inside=False)).pedestrians_crossed, 1)

    def test_one_person_reentering_is_not_counted_twice(self):
        self.cross('p1')
        decision = self.cross('p1')
        self.assertEqual(decision.pedestrians_crossed, 1)
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)

    def test_third_person_blocks_release_and_resets_clear_timer(self):
        self.cross('p1')
        self.cross('p2')
        self.tick(person('p3'))
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)
        self.repeat(3, person('p3', inside=False))
        self.assertEqual(self.repeat(6).state, State.RESUME)

    def test_pedestrian_priority_preserves_unserved_sign(self):
        self.confirm_sign(8.0)
        self.cross('p1')
        self.cross('p2')
        decision = self.repeat(6, sign(8.0))
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        self.assertEqual(decision.active_sign_id, 's1')

    def test_sign_can_be_served_while_yielding_if_stopped_at_stop_point(self):
        self.confirm_sign()
        decision = self.repeat(12, sign(), person())
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        self.assertIsNone(decision.active_sign_id)

    def test_pedestrians_waiting_beside_sign_stop_require_two_crossings(self):
        self.confirm_sign()
        decision = self.tick(sign(), person('p1', inside=False),
                             person('p2', inside=False))
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)
        self.assertTrue(decision.hold_brake)
        self.assertEqual(decision.pedestrians_crossed, 0)
        # Completing the sign timer or losing the waiting detections cannot release.
        self.repeat(12, sign())
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)
        self.assertEqual(self.cross('p1').pedestrians_crossed, 1)
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)
        self.assertEqual(self.cross('p2').pedestrians_crossed, 2)
        self.assertEqual(self.repeat(6).state, State.RESUME)

    def test_sign_stop_without_pedestrians_uses_normal_timed_hold(self):
        self.confirm_sign()
        self.assertEqual(self.repeat(4, sign()).state, State.STOPPED_SIGN)
        decision = self.repeat(10, sign())
        self.assertIn(decision.state, (State.RESUME, State.CRUISE))
        self.assertGreater(decision.target_speed_mps, 0.0)

    def test_waiting_pedestrian_during_approach_latches_only_when_stopped_at_sign(self):
        self.confirm_sign(9.0)
        decision = self.tick(sign(9.0), person(inside=False), speed=0.5)
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        decision = self.tick(sign(), person(inside=False), speed=0.5)
        self.assertEqual(decision.state, State.STOPPING_SIGN)
        decision = self.tick(sign(), person(inside=False), speed=0.0)
        self.assertEqual(decision.state, State.YIELD_PEDESTRIANS)

    def test_pedestrian_appearing_later_during_sign_hold_starts_two_crossing_wait(self):
        self.confirm_sign()
        self.assertEqual(self.repeat(4, sign()).state, State.STOPPED_SIGN)
        self.assertEqual(self.tick(sign(), person(inside=False)).state,
                         State.YIELD_PEDESTRIANS)

    def test_completed_crossings_do_not_restart_wait_during_same_sign_hold(self):
        self.fsm = StopLogic(replace(self.config, sign_hold_s=3.0))
        self.confirm_sign()
        self.repeat(4, sign(), person('p1', inside=False), person('p2', inside=False))
        self.cross('p1')
        self.cross('p2')
        decision = self.repeat(6, sign(), person('p1', inside=False),
                               person('p2', inside=False))
        self.assertEqual(decision.state, State.STOPPED_SIGN)
        decision = self.repeat(35, sign(), person('p1', inside=False),
                               person('p2', inside=False))
        self.assertEqual(decision.state, State.CRUISE)

    def test_fault_preserves_wait_for_pedestrians_not_yet_in_path(self):
        self.confirm_sign()
        self.tick(sign(), person(inside=False))
        self.assertEqual(self.tick(lane_stamp=None).state, State.FAILSAFE)
        self.assertEqual(self.repeat(12, sign()).state, State.YIELD_PEDESTRIANS)

    def test_far_irrelevant_or_low_confidence_people_do_not_start_sign_wait(self):
        for detection in [person(inside=False, distance=20.0),
                          replace(person(inside=False), relevant=False),
                          replace(person(inside=False), confidence=0.1)]:
            with self.subTest(detection=detection):
                self.setUp()
                self.confirm_sign()
                self.assertEqual(self.repeat(20, sign(), detection).state, State.CRUISE)

    def test_each_input_watchdog_and_invalid_geometry(self):
        cases = [dict(frame=None), dict(speed_stamp=None), dict(lane_stamp=None),
                 dict(speed_stamp=8.0), dict(lane_stamp=8.0),
                 dict(frame=DetectionFrame(8.0)), dict(speed_stamp=100.0),
                 dict(speed_mps=float('nan')),
                 dict(frame=DetectionFrame(10.1, (sign(float('nan')),))),
                 dict(frame=DetectionFrame(10.1, (sign(None),))),
                 dict(frame=DetectionFrame(10.1, (replace(sign(), track_id=''),)))]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.setUp()
                decision = self.tick(**overrides)
                self.assertEqual(decision.state, State.FAILSAFE)
                self.assertTrue(decision.hold_brake)

    def test_lane_gap_shorter_than_lane_timeout_is_not_a_fault(self):
        self.config = replace(self.config, lane_timeout_s=6.0)
        self.fsm = StopLogic(self.config)
        self.repeat(5)
        decision = self.tick(lane_stamp=self.time + 0.1 - 3.0)  # lane path 3 s old
        self.assertNotEqual(decision.state, State.FAILSAFE)
        decision = self.tick(lane_stamp=self.time + 0.1 - 7.0)  # 7 s: the detector is dead
        self.assertEqual(decision.state, State.FAILSAFE)

    def test_fault_preserves_pedestrian_obligation(self):
        self.tick(person())
        self.assertEqual(self.tick(lane_stamp=None).state, State.FAILSAFE)
        self.assertEqual(self.repeat(10).state, State.YIELD_PEDESTRIANS)

    def test_fault_does_not_credit_unobserved_sign_hold_time(self):
        self.confirm_sign()
        self.repeat(4, sign())
        self.assertEqual(self.tick(dt=1.0, lane_stamp=None).state, State.FAILSAFE)
        decision = self.tick(sign())
        self.assertEqual(decision.state, State.STOPPED_SIGN)
        self.assertEqual(decision.active_sign_id, 's1')

    def test_out_of_order_frame_and_clock_reversal_fail_closed(self):
        self.tick()
        self.assertEqual(self.tick(frame=DetectionFrame(10.05)).state, State.FAILSAFE)
        self.assertEqual(self.tick(dt=-0.1).state, State.FAILSAFE)

    def test_gap_in_control_calls_restarts_resume_ramp(self):
        self.repeat(7)
        decision = self.tick(dt=3.0)
        self.assertEqual(decision.state, State.RESUME)
        self.assertEqual(decision.target_speed_mps, 0.0)

    def test_first_valid_frame_after_long_startup_wait_does_not_jump_to_cruise(self):
        self.tick(frame=None)
        decision = self.tick(dt=3.0)
        self.assertEqual(decision.state, State.RESUME)
        self.assertEqual(decision.target_speed_mps, 0.0)

    def test_gap_in_frames_cannot_join_confirmation_votes(self):
        self.repeat(2, sign())
        decision = self.tick(sign(), dt=1.0)
        self.assertIsNone(decision.active_sign_id)

    def test_untyped_invalid_numbers_fail_closed(self):
        for overrides in [dict(speed_mps='unknown'), dict(speed_stamp=True),
                          dict(frame=DetectionFrame(10.1, (sign('bad-depth'),))),
                          dict(frame=DetectionFrame(10.1, (sign(confidence=None),)))]:
            with self.subTest(overrides=overrides):
                self.setUp()
                self.assertEqual(self.tick(**overrides).state, State.FAILSAFE)

    def test_invalid_configuration(self):
        for kwargs in [dict(sign_confirm_k=6), dict(required_pedestrians=0),
                       dict(ped_exit_frames=1.5), dict(input_timeout_s=0),
                       dict(cruise_speed_mps=float('nan'))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)


if __name__ == '__main__':
    unittest.main()
