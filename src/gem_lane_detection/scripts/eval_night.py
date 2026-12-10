"""
Lane pixel IoU on the held-out e2_run2 lap 2 (data/test_e2_lap2), inside the BEV source region:
as recorded, and re-lit as dusk / night by a renderer that is independent of the training
augmentation (linear light, headlight pool, Poisson photon noise, auto-exposure).

    python3 scripts/eval_night.py v2=models/simple_enet_gray_track_v2.pth \
        v3=models/simple_enet_gray_track_v3_night.pth
"""
import os, sys, numpy as np, cv2, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..') + os.sep
sys.path.insert(0, R)
from gem_lane_detection.model_utils import load_model, inference
from gem_lane_detection.classical import detect_lane_pixels

# (ambient light, headlight light on the near road), linear units; the sky only gets ambient
LEVELS = {'day': None, 'dusk': (0.25, 0.0), 'night+headlights': (0.01, 0.3), 'dark': (0.004, 0.06)}

def render(img, level, rng):
    amb, head = LEVELS[level]
    h, w = img.shape[:2]
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = np.clip((yy - 0.5 * h) / (0.5 * h), 0, 1) ** 1.5 * np.exp(-((xx - w / 2) / (0.45 * w)) ** 2)
    lin = lin * (amb + head * ramp)[..., None]
    lin = lin * np.array([0.8, 0.95, 1.15], np.float32)        # sodium-ish tint (BGR)
    full_well = 600.0
    e = rng.poisson(np.clip(lin, 0, None) * full_well).astype(np.float32) + rng.normal(0, 3, lin.shape)
    lin = e / full_well
    lin = lin * min(0.18 / max(float(lin.mean()), 1e-4), 16.0)  # auto exposure
    return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)

def main(models):
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    nets = {k: load_model(p, 1).to(dev).eval() for k, p in models.items()}
    d = R + 'data/test_e2_lap2/'
    names = sorted(os.listdir(d + 'masks'))
    # score only inside the BEV source quadrilateral: the road region the lane estimator uses
    import json
    src = np.array(json.load(open(R + 'config/bev_config.json'))['src'], np.int32)
    roi = np.zeros(cv2.imread(d + 'masks/' + names[0], 0).shape, np.uint8)
    cv2.fillPoly(roi, [src], 1); roi = roi > 0
    stats = {(m, l): [0, 0] for m in ['classical', *nets] for l in LEVELS}
    for i, n in enumerate(names):
        img = cv2.imread(d + 'images/' + n); gt = (cv2.imread(d + 'masks/' + n, 0) > 127) & roi
        for l in LEVELS:
            x = img if LEVELS[l] is None else render(img, l, np.random.default_rng(i))
            preds = {'classical': detect_lane_pixels(x) > 0}
            for k, net in nets.items():
                preds[k] = inference(net, x, dev) > 0
            for k, p in preds.items():
                p = p & roi
                stats[(k, l)][0] += (p & gt).sum(); stats[(k, l)][1] += (p | gt).sum()
    print(f'{len(names)} held-out frames (e2_run2 lap 2). lane pixel IoU inside the BEV road region:')
    print('%-14s' % 'detector' + ''.join('%18s' % l for l in LEVELS))
    for k in ['classical', *nets]:
        print('%-14s' % k + ''.join('%18.3f' % (stats[(k, l)][0] / max(stats[(k, l)][1], 1)) for l in LEVELS))

if __name__ == '__main__':
    main(dict(a.split('=', 1) for a in sys.argv[1:]))
