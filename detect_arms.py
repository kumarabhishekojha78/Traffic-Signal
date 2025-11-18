
# detect_arms.py
import cv2
import numpy as np
import math
from math import atan2, degrees, cos, sin, radians

def _line_angle_deg(x1, y1, x2, y2):
    # Return angle in degrees in [-180, 180)
    ang = degrees(atan2(y2 - y1, x2 - x1))
    if ang >= 180.0:
        ang -= 360.0
    if ang < -180.0:
        ang += 360.0
    return ang

def _norm180(a):
    # map to [0,180)
    a = a % 180.0
    if a < 0:
        a += 180.0
    return a

def _closest_peak_angle(theta, peaks):
    # return index of closest peak (in degrees domain mod 180)
    dists = []
    for p in peaks:
        d = min(abs(theta - p), 180 - abs(theta - p))
        dists.append(d)
    return int(np.argmin(dists))

def _find_two_orientation_peaks(theta_list_deg):
    """Given a list of angles (degrees, [0,180)), find two dominant peaks ~90 deg apart.
    Returns (a1, a2) in degrees. If not enough data, return (0, 90).
    """
    if len(theta_list_deg) == 0:
        return 0.0, 90.0
    # histogram with 36 bins (5deg)
    hist, edges = np.histogram(theta_list_deg, bins=36, range=(0.0, 180.0))
    # Find the top bin
    idx1 = int(np.argmax(hist))
    a1 = (edges[idx1] + edges[idx1+1]) * 0.5
    # Zero out +/- 25 degrees around the first peak to find the orthogonal family
    mask = np.ones_like(hist, dtype=bool)
    # bins around a1
    width_bins = max(1, int(25 / 5))  # +-25deg with 5deg bins -> 5 bins
    for k in range(-width_bins, width_bins + 1):
        mask[(idx1 + k) % len(hist)] = False
    hist2 = np.where(mask, hist, 0)
    if hist2.sum() == 0:
        # fallback: orthogonal
        a2 = (a1 + 90.0) % 180.0
        return float(a1), float(a2)
    idx2 = int(np.argmax(hist2))
    a2 = (edges[idx2] + edges[idx2+1]) * 0.5
    return float(a1), float(a2)

def _rotate_point(px, py, cx, cy, deg):
    # rotate (px,py) around (cx,cy) by deg degrees (positive = CCW in image coords)
    th = radians(deg)
    dx, dy = px - cx, py - cy
    rx =  dx * cos(th) - dy * sin(th)
    ry =  dx * sin(th) + dy * cos(th)
    return rx + cx, ry + cy

def detect_arms_from_image_bgr(
    image_bgr,
    debug=False,
    min_line_length=100,
    max_line_gap=25,
    hough_thresh=70,
    canny_low=60,
    canny_high=160,
    min_lines_per_arm=6,
    angle_tolerance_deg=25
):
    """
    Robust arm detection tuned for satellite images.
    Returns a list of unique arms (max one per compass direction). Each item:
      { 'angle': float, 'centroid': (x,y), 'direction_guess': 'North'|'East'|'South'|'West', 'line_count': int }

    If debug=True, also returns a BGR debug overlay image as second return value.
    """
    img = image_bgr
    if img is None or img.size == 0:
        return [] if not debug else ([], None)

    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Preprocess: mild denoise + contrast
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # CLAHE can help on satellite tiles
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    edges = cv2.Canny(gray, canny_low, canny_high, apertureSize=3, L2gradient=True)

    # Dense Hough (rho, theta) to get dominant orientations
    lines_std = cv2.HoughLines(edges, 1, np.pi / 180.0, max(80, hough_thresh))
    theta_list = []
    if lines_std is not None:
        for rho_theta in lines_std[:400]:  # limit
            theta = rho_theta[0][1]  # radians [0,pi)
            theta_list.append(_norm180(math.degrees(theta)))
    a1, a2 = _find_two_orientation_peaks(theta_list)

    # Probabilistic Hough to get actual segments
    linesP = cv2.HoughLinesP(edges, 1, np.pi/180.0, hough_thresh,
                             minLineLength=min_line_length, maxLineGap=max_line_gap)
    if linesP is None:
        return [] if not debug else ([], cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

    # Assign each line to the closer principal orientation (a1/a2)
    groups = {0: [], 1: []}  # 0 -> around a1, 1 -> around a2
    rot_deg = -a1  # rotate so that a1 becomes horizontal (0deg)
    for x1,y1,x2,y2 in linesP[:,0]:
        ang = _norm180(abs(_line_angle_deg(x1,y1,x2,y2)))  # use absolute orientation in [0,180)
        g = _closest_peak_angle(ang, [a1, a2])
        # Midpoint rotated
        mx, my = (x1+x2)/2.0, (y1+y2)/2.0
        rmx, rmy = _rotate_point(mx, my, cx, cy, rot_deg)
        groups[g].append((rmx, rmy, x1, y1, x2, y2))

    # For group 0 (aligned to ~horizontal after rotation) -> East/West by x' sign
    # For group 1 (aligned to ~vertical after rotation)   -> North/South by y' sign (remember: image y increases downward)
    # We'll aggregate by side and require a minimum count.
    min_sep = 0.08 * min(w, h)  # require the arm centroid be at least this far from center
    arms = []
    def _aggregate_arm(points, side):
        # points: list of rotated midpoints (rmx, rmy, x1,y1,x2,y2)
        if not points:
            return None
        # unrotated centroid for overlay/distance check
        xs = [p[2] for p in points]
        ys = [p[3] for p in points] + [p[5] for p in points]  # approximate
        mx = int(np.mean(xs))
        my = int(np.mean(ys))
        return (mx, my, len(points))

    # East/West (group 0)
    g0 = groups[0]
    east_pts  = [p for p in g0 if (p[0] - cx) > 0]  # x' > 0
    west_pts  = [p for p in g0 if (p[0] - cx) <= 0]
    # North/South (group 1)
    g1 = groups[1]
    # image y grows downwards: rmy < cy => "North", rmy > cy => "South"
    north_pts = [p for p in g1 if (p[1] - cy) < 0]
    south_pts = [p for p in g1 if (p[1] - cy) >= 0]

    cand = {
        "East":  _aggregate_arm(east_pts,  "E"),
        "West":  _aggregate_arm(west_pts,  "W"),
        "North": _aggregate_arm(north_pts, "N"),
        "South": _aggregate_arm(south_pts, "S"),
    }

    for dir_name, info in cand.items():
        if info is None:
            continue
        mx, my, count = info
        # distance check from center after rotation
        rmx, rmy = _rotate_point(mx, my, cx, cy, rot_deg)
        if math.hypot(rmx - cx, rmy - cy) < min_sep:
            continue
        if count < min_lines_per_arm:
            continue
        arms.append({
            "angle": 0.0,  # not used by planner
            "centroid": (int(mx), int(my)),
            "direction_guess": dir_name,
            "line_count": int(count)
        })

    # Build debug overlay if requested
    if debug:
        overlay = image_bgr.copy()
        # draw center
        cv2.circle(overlay, (int(cx), int(cy)), 5, (0,255,255), -1)
        # draw rotated axes
        # axis for a1 (x' axis) after rotation is horizontal; draw it in cyan through center
        cv2.line(overlay, (0, int(cy)), (w-1, int(cy)), (255,255,0), 1)
        cv2.line(overlay, (int(cx), 0), (int(cx), h-1), (255,255,0), 1)
        # plot points
        for (rmx, rmy, x1,y1,x2,y2) in g0:
            cv2.line(overlay, (x1,y1), (x2,y2), (255,0,0), 1)
        for (rmx, rmy, x1,y1,x2,y2) in g1:
            cv2.line(overlay, (x1,y1), (x2,y2), (0,0,255), 1)
        # draw detected arm centroids
        for a in arms:
            c = a["centroid"]
            color = (0,255,0)
            cv2.circle(overlay, (int(c[0]), int(c[1])), 7, color, -1)
            cv2.putText(overlay, a["direction_guess"], (int(c[0])+6, int(c[1])-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return arms, overlay

    return arms
