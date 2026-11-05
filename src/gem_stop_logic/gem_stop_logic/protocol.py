"""Proposed detector-to-behavior JSON contract, until a detector message exists."""

import json
import math

from .fsm import Detection, DetectionFrame


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a number')
    if not math.isfinite(value):
        raise ValueError('expected a finite number')
    return float(value)


def parse_frame(payload):
    """Decode source-stamped geometry; never infer an empty frame on failure."""
    try:
        data = json.loads(payload)
        if data['frame_id'] != 'base_link':
            raise ValueError('obstacle coordinates must be in base_link')
        stamp = _number(data['stamp'])
        if not isinstance(data['objects'], list):
            raise ValueError('objects must be an array')
        detections = []
        for item in data['objects']:
            if item['kind'] not in ('stop_sign', 'person'):
                raise ValueError('kind must be stop_sign or person')
            if not isinstance(item['track_id'], str) or not item['track_id']:
                raise ValueError('track_id must be a nonempty string')
            if not isinstance(item['in_path'], bool) or not isinstance(item['relevant'], bool):
                raise ValueError('in_path and relevant must be boolean')
            detections.append(Detection(
                kind=item['kind'], track_id=item['track_id'],
                confidence=_number(item['confidence']),
                forward_m=None if item['forward_m'] is None else _number(item['forward_m']),
                in_path=item['in_path'], relevant=item['relevant'],
            ))
        return DetectionFrame(stamp, tuple(detections))
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f'invalid detection frame: {error}') from error
