"""Usage: python3 replay_peds.py out.json BAG_DIR
Offline replay of the pedestrian pipeline on e2_run2: lane path + YOLO people + depth/TF -> per-person records."""
import glob, json, sys, time
import numpy as np
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src') + '/'
sys.path[:0] = [R + 'gem_lane_detection', R + 'gem_pedestrian_sign_detection']
from gem_lane_detection.lane_estimator import LaneEstimator
from gem_lane_detection.classical import detect_lane_pixels
from gem_pedestrian_sign_detection.geometry import classify_person, path_lateral_at
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from ultralytics import YOLO
import cv2

OUT, BAG = sys.argv[1], sys.argv[2]   # output json, folder with the bag's .mcap files
IMG, DEP, INFO, SPD, TFS = ('/zed/zed_node/rgb/image_rect_color', '/zed/zed_node/depth/depth_registered',
                           '/zed/zed_node/rgb/camera_info', '/pacmod/vehicle_speed_rpt', '/tf_static')
HW, NEAR, GROUND_Z = 1.5, 2.0, -0.07

def quat_R(x, y, z, w):
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

static = {}
def cam_to_base(frame):
    T = np.eye(4); f = frame
    while f != 'base_link':
        parent, M = static[f]; T = M @ T; f = parent
    return T

def median_depth(depth, cx, cy, w, h):
    H, W = depth.shape[:2]
    x0, x1 = int(max(cx - w*.25, 0)), int(min(cx + w*.25, W))
    y0, y1 = int(max(cy - h*.25, 0)), int(min(cy + h*.25, H))
    if x1 <= x0 or y1 <= y0: return None
    p = depth[y0:y1, x0:x1]; v = p[np.isfinite(p) & (p > 0)]
    return None if v.size < 10 else float(np.median(v))

est = LaneEstimator(json.load(open(R + 'gem_lane_detection/config/bev_config.json')))
model = YOLO(R + 'gem_pedestrian_sign_detection/models/yolov8n.pt')
veto = YOLO(R + 'gem_pedestrian_sign_detection/models/yolov8n.pt')
def is_sign_stand(frame, cx, cy, w, h):     # same as the node
    H, W = frame.shape[:2]; top = cy - h / 2; half = max(128.0, 2.0 * h) / 2; wy = top + 0.25 * h
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, W)); y0, y1 = int(max(wy - half, 0)), int(min(wy + half, H))
    if x1 - x0 < 8 or y1 - y0 < 8: return False
    r = veto.predict(frame[y0:y1, x0:x1], classes=[11], conf=0.4, imgsz=320, verbose=False)
    return any(abs(sx + x0 - cx) < 0.75 * w and top - 0.2 * h < sy + y0 < cy for sx, sy, _, _ in r[0].boxes.xywh.tolist())
fac = DecoderFactory(); dec = {}
K = T = None; depth = None; lane = None; lane_t = None
recs, frames, speeds, lanes = [], [], [], []
n = 0; t0 = time.time()
for f in sorted(glob.glob(os.path.join(BAG, '*.mcap'))):
    fac = DecoderFactory(); dec = {}     # per file: schema ids differ between split files
    with open(f, 'rb') as fh:
        for schema, ch, msg in make_reader(fh).iter_messages(topics=[IMG, DEP, INFO, SPD, TFS], log_time_order=True):
            try:
                m = dec.setdefault((f, schema.id), fac.decoder_for(ch.message_encoding, schema))(msg.data)
            except Exception as e:
                print('skip corrupt', ch.topic, msg.log_time * 1e-9, type(e).__name__, flush=True)
                continue
            if ch.topic == TFS:
                for tr in m.transforms:
                    q, p = tr.transform.rotation, tr.transform.translation
                    M = np.eye(4); M[:3, :3] = quat_R(q.x, q.y, q.z, q.w); M[:3, 3] = (p.x, p.y, p.z)
                    static[tr.child_frame_id] = (tr.header.frame_id, M)
            elif ch.topic == INFO and K is None:
                K = (m.k[0], m.k[4], m.k[2], m.k[5]); cam = m.header.frame_id
            elif ch.topic == SPD:
                speeds.append((msg.log_time * 1e-9, float(m.vehicle_speed)))
            elif ch.topic == DEP:
                depth = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
            elif ch.topic == IMG and K is not None and depth is not None:
                st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                nch = 4 if m.encoding in ('bgra8', 'rgba8') else 3
                img = np.ascontiguousarray(np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, nch)[:, :, :3])
                out = est.update(detect_lane_pixels(img))
                if out['waypoints'] is not None:
                    lane, lane_t = np.asarray(out['waypoints'], float), st
                    lanes.append(st)
                n += 1
                if n % 3: continue                       # detector at ~10 Hz
                if T is None: T = cam_to_base(cam)
                fresh = lane if (lane_t is not None and st - lane_t <= 1.0) else None
                frames.append(st)
                res = model.track(img, persist=True, tracker='botsort.yaml', classes=[0, 11], conf=0.5, imgsz=640, verbose=False)
                fx, fy, ppx, ppy = K
                for b in res[0].boxes:
                    if b.id is None: continue
                    kind = 'person' if int(b.cls[0]) == 0 else 'stop_sign'
                    cx, cy, w, h = b.xywh[0].tolist(); conf = float(b.conf[0])
                    z = median_depth(depth, cx, cy, w, h); src = 'depth'
                    pts = None
                    if z is not None:
                        pts = [T @ np.array([(u - ppx) * z / fx, (cy - ppy) * z / fy, z, 1.0]) for u in (cx, cx - w/2, cx + w/2)]
                        pts = [(p[0], p[1]) for p in pts]
                    elif kind == 'person' and cy + h/2 <= img.shape[0] - 3:   # ground fallback
                        o = T[:3, 3]; src = 'ground'; pts = []
                        for u in (cx, cx - w/2, cx + w/2):
                            d = T[:3, :3] @ np.array([(u - ppx) / fx, (cy + h/2 - ppy) / fy, 1.0])
                            if d[2] >= -1e-6: pts = None; break
                            t = (GROUND_Z - o[2]) / d[2]; pts.append((o[0] + t*d[0], o[1] + t*d[1]))
                    rec = dict(t=st, kind=kind, id=f"{'person' if kind == 'person' else 'sign'}-{int(b.id[0])}", conf=conf,
                               fwd=None, left=None, lo=None, hi=None, src=src if pts else None,
                               box=[cx, cy, w, h], has_lane=fresh is not None)
                    if pts:
                        fwd, left = pts[0]; lo, hi = min(pts[1][1], pts[2][1]), max(pts[1][1], pts[2][1])
                        c = path_lateral_at(fresh, fwd) if fresh is not None else 0.0
                        old_in, _ = classify_person(lo, hi, 0.0, HW, NEAR)
                        new_in, near = classify_person(lo, hi, c, HW, NEAR)
                        rec.update(fwd=fwd, left=left, lo=lo, hi=hi, center=c, old_in=old_in, new_in=new_in, near=near)
                        if kind == 'person' and near: rec['veto'] = is_sign_stand(img, cx, cy, w, h)
                    recs.append(rec)
                if len(frames) % 200 == 0:
                    print(f'{f[-14:]} frames {len(frames)} t={st:.1f} people/sign recs {len(recs)} {time.time()-t0:.0f}s', flush=True)
json.dump(dict(recs=recs, frames=frames, speeds=speeds, lanes=lanes), open(OUT, 'w'), default=lambda o: o.item())
print('done', len(frames), 'frames', len(recs), 'records', f'{time.time()-t0:.0f}s')
