import cv2
import numpy as np
import argparse
import csv
import multiprocessing
from itertools import combinations
from functools import partial
from qr_decoder import decode_qr_content as decode_qr_from_scratch

# Detect

def get_thresholds(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_clahe = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray_clahe, (5, 5), 0)
    
    thresholds = []
    for block_size in [11, 31, 51]:
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 5
        )
        thresholds.append(thresh)
        
    b, g, r = cv2.split(img)
    thresh_r = cv2.adaptiveThreshold(r, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
    thresholds.append(thresh_r)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    thresh_v = cv2.adaptiveThreshold(
        v_channel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )
    thresholds.append(thresh_v)

    _, thresh_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresholds.append(thresh_otsu)

    thresh_mean = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8
    )
    thresholds.append(thresh_mean)

    sharpen_kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
    sharpened = cv2.GaussianBlur(sharpened, (3,3), 0)
    thresh_sharp = cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )
    thresholds.append(thresh_sharp)

    clahe2 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4,4))
    gray_clahe2 = clahe2.apply(gray)
    blur2 = cv2.GaussianBlur(gray_clahe2, (5, 5), 0)
    thresh_clahe2 = cv2.adaptiveThreshold(
        blur2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )
    thresholds.append(thresh_clahe2)

    return thresholds

def _check_contour_basic(cnt, area):
    x, y, w, h = cv2.boundingRect(cnt)
    aspect = w / float(h)
    if aspect < 0.5 or aspect > 2.0:
        return False
    epsilon = 0.05 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    if len(approx) < 4 or len(approx) > 12:
        return False
    return True

def find_finder_patterns_strict(thresh):
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None: return []
    hierarchy = hierarchy[0]
    centers = []

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 20 or area > 150000:
            continue
        if not _check_contour_basic(cnt, area):
            continue

        child = hierarchy[i][2]
        if child == -1: continue
        c_area = cv2.contourArea(contours[child])
        if c_area == 0: continue
        r1 = area / c_area
        if not (1.0 < r1 < 10.0): continue

        grandchild = hierarchy[child][2]
        if grandchild == -1: continue
        gc_area = cv2.contourArea(contours[grandchild])
        if gc_area == 0: continue
        r2 = c_area / gc_area
        if not (1.0 < r2 < 10.0): continue

        M = cv2.moments(cnt)
        if M["m00"]!= 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            centers.append((np.array([cx, cy]), cnt))

    if len(centers) > 25: centers = centers[:25]
    return centers

def find_finder_patterns_relaxed(thresh):
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None: return []
    hierarchy = hierarchy[0]
    centers = []

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 50 or area > 80000:
            continue
        if not _check_contour_basic(cnt, area):
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.85: continue

        x, y, w, h = cv2.boundingRect(cnt)
        if not (0.7 < w/float(h) < 1.4): continue

        child = hierarchy[i][2]
        if child == -1: continue
        c_area = cv2.contourArea(contours[child])
        if c_area == 0: continue
        r1 = area / c_area
        if not (1.3 < r1 < 6.0): continue

        M = cv2.moments(cnt)
        if M["m00"]!= 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            centers.append((np.array([cx, cy]), cnt))

    if len(centers) > 20: centers = centers[:20]
    return centers

def dedup_centers(centers, min_dist=8):
    if len(centers) <= 1:
        return centers
    deduped = []
    used = [False] * len(centers)
    for i in range(len(centers)):
        if used[i]: continue
        best = centers[i]
        best_area = cv2.contourArea(best[1])
        for j in range(i+1, len(centers)):
            if used[j]: continue
            dist = np.linalg.norm(centers[i][0] - centers[j][0])
            if dist < min_dist:
                used[j] = True
                j_area = cv2.contourArea(centers[j][1])
                if j_area > best_area:
                    best = centers[j]
                    best_area = j_area
        deduped.append(best)
    return deduped

def order_finder_patterns(pts):
    d01 = np.linalg.norm(pts[0] - pts[1])
    d12 = np.linalg.norm(pts[1] - pts[2])
    d02 = np.linalg.norm(pts[0] - pts[2])

    dists = [d01, d12, d02]
    hyp = np.argmax(dists)

    if hyp == 0: p1, p0, p2 = pts[2], pts[0], pts[1]
    elif hyp == 1: p1, p0, p2 = pts[0], pts[1], pts[2]
    else: p1, p0, p2 = pts[1], pts[0], pts[2]

    d1 = np.linalg.norm(p0 - p1)
    d2 = np.linalg.norm(p2 - p1)

    if d1 == 0 or d2 == 0: return None

    ratio = min(d1, d2) / max(d1, d2)
    if ratio < 0.5: return None

    v1 = p0 - p1
    v2 = p2 - p1
    cos_theta = np.dot(v1, v2) / (d1 * d2)

    if abs(cos_theta) > 0.8: return None

    cross = np.cross(v1, v2)
    if cross < 0: p0, p2 = p2, p0

    return p1, p0, p2

def get_extreme_point(cnt, v):
    pts = cnt.reshape(-1, 2)
    idx = np.argmax(np.dot(pts, v))
    return pts[idx]

def compute_quad(TL_cnt, TR_cnt, BL_cnt, TL_c, TR_c, BL_c):
    vX = TR_c - TL_c
    vY = BL_c - TL_c
    
    dir_TL = -vX - vY
    dir_TR = vX - vY
    dir_BL = -vX + vY
    
    pt_TL = get_extreme_point(TL_cnt, dir_TL).astype(float)
    pt_TR = get_extreme_point(TR_cnt, dir_TR).astype(float)
    pt_BL = get_extreme_point(BL_cnt, dir_BL).astype(float)
    
    pt_BR = pt_TR + (pt_BL - pt_TL)
    
    area_TL = cv2.contourArea(TL_cnt)
    area_TR = cv2.contourArea(TR_cnt)
    area_BL = cv2.contourArea(BL_cnt)
    avg_fp_area = (area_TL + area_TR + area_BL) / 3.0
    
    module_size = np.sqrt(avg_fp_area) / 7.0 if avg_fp_area > 0 else 1.0
    margin_modules = 2.0
    
    center = (pt_TL + pt_TR + pt_BR + pt_BL) / 4.0
    
    def expand_point(pt, center, margin_px):
        vec = pt - center
        length = np.linalg.norm(vec)
        if length == 0: return pt
        return pt + (vec / length) * margin_px

    expansion_px = margin_modules * module_size * np.sqrt(2)
    
    pt_TL = expand_point(pt_TL, center, expansion_px)
    pt_TR = expand_point(pt_TR, center, expansion_px)
    pt_BR = expand_point(pt_BR, center, expansion_px)
    pt_BL = expand_point(pt_BL, center, expansion_px)
    
    return [pt_TL, pt_TR, pt_BR, pt_BL]

def quad_valid(q, TL_cnt, TR_cnt, BL_cnt, TL_c, TR_c, BL_c):
    d1 = np.linalg.norm(q[0] - q[1])
    d2 = np.linalg.norm(q[1] - q[2])
    d3 = np.linalg.norm(q[2] - q[3])
    d4 = np.linalg.norm(q[3] - q[0])
    if not (15 < d1 < 2000 and 15 < d2 < 2000): return False
    if d2 == 0 or d4 == 0 or d3 == 0: return False
    if not (0.5 < d1/d2 < 2.0): return False
    if not (0.5 < d3/d4 < 2.0): return False
    if not (0.5 < d1/d3 < 2.0): return False
    
    a1 = cv2.contourArea(TL_cnt)
    a2 = cv2.contourArea(TR_cnt)
    a3 = cv2.contourArea(BL_cnt)
    if a1 == 0 or a2 == 0 or a3 == 0: return False
    if not (0.2 < a1/a2 < 5.0): return False
    if not (0.2 < a1/a3 < 5.0): return False
    
    fp_size = np.sqrt(a1)
    dist1 = np.linalg.norm(TL_c - TR_c)
    dist2 = np.linalg.norm(TL_c - BL_c)
    ratio1 = dist1 / fp_size if fp_size > 0 else 0
    ratio2 = dist2 / fp_size if fp_size > 0 else 0
    if not (1.5 < ratio1 < 40.0): return False
    if not (1.5 < ratio2 < 40.0): return False
    return True

def iou_quad(q1, q2):
    r1 = cv2.boundingRect(np.array(q1).astype(np.float32))
    r2 = cv2.boundingRect(np.array(q2).astype(np.float32))
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0

def nms_quads(scored_quads):
    scored_quads.sort(key=lambda x: x[1])
    filtered = []
    for q, sq_score in scored_quads:
        keep = True
        for f in filtered:
            if iou_quad(q, f) > 0.2:
                keep = False
                break
        if keep: filtered.append(q)
    return filtered

def verify_qr_content(img, quad):
    try:
        src_pts = np.array(quad, dtype="float32")
        dst_pts = np.array([[0,0],[104,0],[104,104],[0,104]], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (105, 105))
        if len(warped.shape) == 3:
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        else:
            gray = warped

        center_roi = gray[30:75, 30:75]
        variance = np.var(center_roi)
        edges = cv2.Canny(center_roi, 30, 100)
        edge_density = cv2.countNonZero(edges) / float(center_roi.size)
        if variance < 50 and edge_density < 0.01:
            return False

        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tl_corner = bw[3:28, 3:28]
        tl_dark = np.sum(tl_corner == 0) / float(tl_corner.size)
        if tl_dark < 0.25:
            return False

        row_mid = bw[52, 25:80]
        col_mid = bw[25:80, 52]
        trans_row = np.sum(row_mid[:-1]!= row_mid[1:])
        trans_col = np.sum(col_mid[:-1]!= col_mid[1:])
        if trans_row < 2 and trans_col < 2:
            return False
        return True
    except:
        return False

def _try_triplets(centers_data, all_quads, img):
    for triplet in combinations(centers_data, 3):
        pts = np.array([t[0] for t in triplet])
        ordered = order_finder_patterns(pts)
        if ordered is None: continue

        TL_c, TR_c, BL_c = ordered
        
        TL_cnt = triplet[0][1] if np.all(triplet[0][0] == TL_c) else (triplet[1][1] if np.all(triplet[1][0] == TL_c) else triplet[2][1])
        TR_cnt = triplet[0][1] if np.all(triplet[0][0] == TR_c) else (triplet[1][1] if np.all(triplet[1][0] == TR_c) else triplet[2][1])
        BL_cnt = triplet[0][1] if np.all(triplet[0][0] == BL_c) else (triplet[1][1] if np.all(triplet[1][0] == BL_c) else triplet[2][1])

        quad = compute_quad(TL_cnt, TR_cnt, BL_cnt, TL_c, TR_c, BL_c)
        if not quad_valid(quad, TL_cnt, TR_cnt, BL_cnt, TL_c, TR_c, BL_c): continue
        if not verify_qr_content(img, quad): continue

        d1 = np.linalg.norm(quad[0] - quad[1])
        d2 = np.linalg.norm(quad[1] - quad[2])
        d3 = np.linalg.norm(quad[2] - quad[3])
        d4 = np.linalg.norm(quad[3] - quad[0])
        sq_score = abs(1.0 - d1/d2) + abs(1.0 - d3/d4) if d2 > 0 and d4 > 0 else 100.0

        all_quads.append((quad, sq_score))

def detect_qr(img):
    threshold_images = get_thresholds(img)
    all_quads = []
    
    for thresh in threshold_images:
        centers_data = find_finder_patterns_strict(thresh)
        centers_data = dedup_centers(centers_data)
        if len(centers_data) < 3 or len(centers_data) > 30:
            continue
        _try_triplets(centers_data, all_quads, img)

    if len(all_quads) == 0:
        for thresh in threshold_images:
            centers_data = find_finder_patterns_relaxed(thresh)
            centers_data = dedup_centers(centers_data)
            if len(centers_data) < 3 or len(centers_data) > 15:
                continue
            _try_triplets(centers_data, all_quads, img)

    if len(all_quads) == 0:
        for scale in [1.5, 2.0]:
            scaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            scaled_thresholds = get_thresholds(scaled)
            for thresh in scaled_thresholds:
                centers_data = find_finder_patterns_strict(thresh)
                centers_data = dedup_centers(centers_data)
                if len(centers_data) < 3 or len(centers_data) > 30:
                    continue
                scaled_quads = []
                _try_triplets(centers_data, scaled_quads, scaled)
                for q, sc in scaled_quads:
                    all_quads.append(([pt / scale for pt in q], sc))
            if len(all_quads) > 0:
                break

    return nms_quads(all_quads)

# Process

def process_single(item, do_decode=True):
    image_id, path = item
    img = cv2.imread(path)
    empty = [image_id, "", "", "", "", "", "", "", "", "", ""]
    if img is None: return [empty]
    
    quads = detect_qr(img)
    if len(quads) == 0: return [empty]

    rows = []
    for i, q in enumerate(quads):
        
        # only run decode if do_decode=True
        content = ""
        if do_decode:
            content = decode_qr_from_scratch(img, q)
        
        rows.append([
            image_id, i,
            round(q[0][0], 2), round(q[0][1], 2),
            round(q[1][0], 2), round(q[1][1], 2),
            round(q[2][0], 2), round(q[2][1], 2),
            round(q[3][0], 2), round(q[3][1], 2),
            content
        ])
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--decode", default="yes", choices=["yes", "no"], help="Có giải mã hay không")
    args = parser.parse_args()
    
    do_decode = (args.decode.lower() == "yes")

    items = []
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2: items.append((row[0], row[1]))

    worker = partial(process_single, do_decode=do_decode)

    pool = multiprocessing.Pool()
    results = pool.map(worker, items)
    pool.close()
    pool.join()

    with open("output.csv", "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "qr_index", "x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3", "content"])
        for res in results:
            for row in res:
                writer.writerow(row)
    print("Saved to output.csv")

if __name__ == "__main__":
    main()