"""
Classical white-paint detector: baseline / fallback for the SimpleENet segmenter.

The track is white paint on light-grey concrete in direct sun, so a global brightness threshold
does not separate paint from road. Instead:
  1. white top-hat on the L channel: pixels brighter than their local background (a thin bright
     stripe), which ignores the overall brightness of the concrete
  2. low chroma (max - min of B, G, R): paint is white, cones / grass / dumpsters are coloured.
     (HLS saturation is not used: it blows up for bright pixels, so sky-lit bluish-white paint
     reads as S ~ 90 while its chroma is only ~30.)
  3. horizontal Sobel: keep only pixels near a strong left/right edge (removes blotchy patches)

Returns a binary {0, 1} uint8 mask the same size as the input, like model_utils.inference().
"""
import numpy as np
import cv2


def detect_lane_pixels(image, tophat_thresh=20, tophat_ksize=15, chroma_max=50,
                       sobel_thresh=15, horizon_row=None):
    """
    :param image: BGR camera image
    :param tophat_thresh: minimum brightness above the local background (0-255)
    :param tophat_ksize: structuring element width (px); must be wider than the paint
    :param chroma_max: maximum max(B,G,R) - min(B,G,R) for "white"
    :param sobel_thresh: minimum |d/dx| of the lightness near a paint pixel
    :param horizon_row: rows above this are zeroed (sky / buildings); None keeps everything
    """
    light = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1]
    chroma = image.max(axis=2).astype(np.int16) - image.min(axis=2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_ksize, 3))
    tophat = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel)

    sobelx = np.abs(cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3))
    # a paint pixel's own centre has ~0 gradient; dilate so its edges cover it
    edges = cv2.dilate((sobelx > sobel_thresh).astype(np.uint8), np.ones((1, 7), np.uint8))

    mask = (tophat > tophat_thresh) & (chroma < chroma_max) & (edges > 0)
    mask = mask.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))

    if horizon_row is not None:
        mask[:int(horizon_row)] = 0
    return mask
