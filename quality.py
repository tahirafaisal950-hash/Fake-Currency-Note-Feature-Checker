import cv2
import numpy as np

def check_quality(img):
    """Return a list of problems. Thresholds are starting values; tune on your photos."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (1000, max(1, int(h * 1000 / w))))
    problems = []
    if w < 800:
        problems.append("Resolution kam hai")
    if cv2.Laplacian(small, cv2.CV_64F).var() < 80:
        problems.append("Photo blur hai")
    if np.percentile(small, 90) < 80:  # dark background se false alarm na ho
        problems.append("Roshni kam hai")
    if (small > 250).mean() > 0.08:
        problems.append("Glare bohot zyada hai")
    return problems
