"""
Lens undistortion for cameras that publish raw (distorted) images.

The e2 ZED publishes image_rect_color (already rectified, D = 0), so it needs nothing.
The e4 OAK-D publishes /oak/rgb/image_raw, which is NOT rectified. The BEV homography assumes
a pinhole camera, so undistort first.

The output keeps the same camera matrix K, so the K that generate_bev_config.py reads from
camera_info is still the right one for the undistorted image.
"""
import cv2
import numpy as np


class Undistorter:
    def __init__(self, K, D, width, height):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        D = np.asarray(D, dtype=np.float64).ravel()
        # OpenCV takes 4, 5, 8, 12 or 14 coefficients (rational_polynomial is 8, depthai often sends 14)
        if D.size < 4:
            D = np.pad(D, (0, 4 - D.size))
        elif D.size not in (4, 5, 8, 12, 14):
            D = D[:max(n for n in (4, 5, 8, 12, 14) if n <= D.size)]
        self.D = D
        self.size = (int(width), int(height))
        self.identity = not np.any(np.abs(D) > 1e-9)
        if not self.identity:
            self.map1, self.map2 = cv2.initUndistortRectifyMap(
                self.K, self.D, None, self.K, self.size, cv2.CV_16SC2)

    @classmethod
    def from_camera_info(cls, msg):
        """msg: sensor_msgs/CameraInfo (ROS 2 field names k, d, width, height)."""
        return cls(msg.k, msg.d, msg.width, msg.height)

    def __call__(self, image):
        if self.identity:
            return image
        h, w = image.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"image is {w}x{h} but camera_info is {self.size[0]}x{self.size[1]}")
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)
