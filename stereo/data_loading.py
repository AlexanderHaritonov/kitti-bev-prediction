"""From my 3D Ascension course work, mono_vs_stereo_vs_lidar/data_loading.py, with snippets of the course code. Only load_image, copied unchanged.
"""
import cv2

def load_image(path):
    """Read an image file and return it as an RGB numpy array (H, W, 3)."""
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # channel swap
