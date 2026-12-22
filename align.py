import cv2
import numpy as np

def order_points(p):
    s, d = p.sum(axis=1), np.diff(p, axis=1).ravel()
    return np.float32([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]])

def align_note(img, width=1000, height=440):
    """Find the biggest 4-corner shape and flatten it. Returns None if not found."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), None, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        quad = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(quad) == 4 and cv2.contourArea(quad) > 0.2 * gray.size:
            src = order_points(quad.reshape(4, 2).astype(np.float32))
            if np.linalg.norm(src[1] - src[0]) < np.linalg.norm(src[3] - src[0]):
                src = np.roll(src, -1, axis=0)  # portrait photo
            dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (width, height))
    return None
