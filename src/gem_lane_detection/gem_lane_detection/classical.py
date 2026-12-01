"""
Classical white-paint detector: baseline / fallback for the SimpleENet segmenter.

The track is white paint on light-grey concrete in direct sun, so a global brightness threshold
does not separate paint from road. Instead:
  1. white top-hat on the L channel: pixels brighter than their local background (a thin bright
     stripe), which ignores the overall brightness of the concrete
  2. low chroma (max - min of B, G, R): paint is white, cones / grass / dumpsters are coloured.
     (HLS saturation is not used: it blows up for bright pixels, so sky-lit bluish-white paint
     reads as S ~ 90 while its chroma is only ~30.)
  3. Sobel gradient magnitude: keep only pixels near a strong edge (removes blotchy patches)

Both the top-hat and the gradient work in x and y, so paint that runs across the image (loops,
crossing lines) is found as well as paint running away from the car.

Returns a binary {0, 1} uint8 mask the same size as the input, like model_utils.inference().
"""
import numpy as np
import cv2


def detect_lane_pixels(image, tophat_thresh=20, tophat_ksize=15, chroma_max=50,
                       sobel_thresh=15, horizon_row=None, shade_chroma_max=None):
    """
    :param image: BGR camera image
    :param tophat_thresh: minimum brightness above the local background (0-255)
    :param tophat_ksize: structuring element length (px); must be longer than the paint is wide
    :param chroma_max: maximum max(B,G,R) - min(B,G,R) for "white"
    :param sobel_thresh: minimum gradient magnitude of the lightness near a paint pixel
    :param horizon_row: rows above this are zeroed (sky / buildings); None keeps everything
    :param shade_chroma_max: if set, bluish pixels (B >= G >= R) may have chroma up to this value.
        Paint in a shadow is lit only by the blue sky (chroma 55-62 inside the car's own shadow on
        e2_run2), so chroma_max alone drops it. None keeps the plain chroma_max test.
    """
    light = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1]
    chroma = image.max(axis=2).astype(np.int16) - image.min(axis=2)

    # a stripe is brighter than its surroundings across its width; test a horizontal window for
    # paint running up the image and a vertical one for paint running across it
    tophat = np.maximum(
        cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((3, tophat_ksize), np.uint8)),
        cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((tophat_ksize, 3), np.uint8)),
    )

    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    # a paint pixel's own centre has ~0 gradient; dilate so its edges cover it
    edges = cv2.dilate((np.hypot(gx, gy) > sobel_thresh).astype(np.uint8), np.ones((7, 7), np.uint8))

    white = chroma < chroma_max
    if shade_chroma_max is not None:
        b, g, r = (image[:, :, i].astype(np.int16) for i in range(3))
        white |= (b >= g) & (g >= r) & (chroma < shade_chroma_max)

    mask = (tophat > tophat_thresh) & white & (edges > 0)
    mask = mask.astype(np.uint8)
    # remove 1-px speckle in either direction
    mask = mask & (cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
                   | cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8)))

    if horizon_row is not None:
        mask[:int(horizon_row)] = 0
    return mask
