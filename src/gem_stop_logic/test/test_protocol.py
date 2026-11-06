import json
import unittest

from gem_stop_logic.protocol import parse_frame


class ProtocolTests(unittest.TestCase):
    def payload(self, **updates):
        data = dict(stamp=10.0, frame_id='base_link', objects=[dict(
            kind='person', track_id='p1', confidence=0.9, forward_m=5.0,
            in_path=True, relevant=True)])
        data.update(updates)
        return json.dumps(data)

    def test_round_trip_and_empty_frame_heartbeat(self):
        frame = parse_frame(self.payload())
        self.assertEqual(frame.stamp, 10.0)
        self.assertEqual(frame.detections[0].track_id, 'p1')
        self.assertEqual(parse_frame(self.payload(objects=[])).detections, ())

    def test_reject_wrong_frame_or_malformed_data(self):
        for payload in ['not JSON', '{}', 'null', self.payload(frame_id='camera'),
                        self.payload(stamp=float('nan')), self.payload(stamp=True),
                        self.payload(objects={}), self.payload(objects=[{}]),
                        self.payload(objects=[None])]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_frame(payload)

    def test_do_not_replace_missing_distance_with_zero_or_clear_frame(self):
        data = json.loads(self.payload())
        data['objects'][0]['forward_m'] = None
        self.assertIsNone(parse_frame(json.dumps(data)).detections[0].forward_m)
        del data['objects'][0]['forward_m']
        with self.assertRaises(ValueError):
            parse_frame(json.dumps(data))


if __name__ == '__main__':
    unittest.main()
