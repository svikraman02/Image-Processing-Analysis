import cv2
import numpy as np
import matplotlib.pyplot as plt

# Assuming 'gray' is the grayscale input image
H, W = gray.shape

# --- band where bins live
band_y0, band_y1 = int(0.25 * H), int(0.92 * H)
band_mask = np.zeros_like(gray)
band_mask[band_y0:band_y1, :] = 255

# --- edges + morphological close to get nicer verticals
edges = cv2.Canny(gray, 50, 150)
edges_band = cv2.bitwise_and(edges, edges, mask=band_mask)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
edges_closed = cv2.morphologyEx(edges_band, cv2.MORPH_CLOSE, kernel)

# --- column density, stronger smoothing
col_density = edges_closed.sum(axis=0).astype(np.float32)
col_density = cv2.GaussianBlur(col_density.reshape(1, -1), (1, 121), 0).ravel()
cd_max = col_density.max() if col_density.max() > 0 else 1.0
cd_norm = col_density / cd_max


# --- peak centers (bin centers) for candidate minima search
def find_peaks(signal, thr_ratio=0.06, min_distance=50):
    thr = signal.max() * thr_ratio
    cand = [i for i in range(1, len(signal) - 1)
            if signal[i - 1] < signal[i] >= signal[i + 1] and signal[i] > thr]

    cand.sort(key=lambda i: signal[i], reverse=True)
    peaks = []
    for i in cand:
        if all(abs(i - p) >= min_distance for p in peaks):
            peaks.append(i)
        if len(peaks) >= 6:  # keep several candidates
            break
    peaks.sort()
    return peaks


peak_centers = find_peaks(col_density, thr_ratio=0.05, min_distance=int(0.08 * W))

if len(peak_centers) == 0:
    # fallback to uniform centers
    peak_centers = [int(W * (i + 0.5) / 3) for i in range(3)]

# --- local minima between adjacent peaks (candidate separators)
minima = []
for i in range(len(peak_centers) - 1):
    a, b = peak_centers[i], peak_centers[i + 1]
    seg = col_density[a:b + 1]
    if len(seg) > 0:
        rel_min = np.argmin(seg)
        minima.append(a + int(rel_min))

# --- Hough vertical lines (candidate separators)
hough_x = []
lines = cv2.HoughLinesP(edges_closed, rho=1, theta=np.pi / 180, threshold=60,
                        minLineLength=int(0.35 * H), maxLineGap=30)

if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        if abs(x2 - x1) < 35 and abs(y2 - y1) > 0.3 * H:  # near-vertical long lines
            hough_x.append(int((x1 + x2) / 2))

# --- cluster hough_x (optional step, depending on next code)
hough_x = sorted(hough_x)

# --- Cluster Hough X values into unique separators
hough_unique = []
for x in hough_x:
    if not hough_unique or abs(x - hough_unique[-1]) > 25:
        hough_unique.append(x)

# --- Sliding window minima detection
sliding_min = []
window = int(0.06 * W)

# --- also add low-edge positions (global minima in sliding windows)
for start in range(0, W, int(window / 2)):
    seg = col_density[start:min(W, start + window)]
    if len(seg) > 0:
        rel = np.argmin(seg)
        sliding_min.append(start + rel)

# Unique them
sliding_min = sorted(set(sliding_min))

# --- Combine all candidate separators
candidates = set(minima + hough_unique + sliding_min)

# Remove extremes too close to image edges
candidates = sorted([c for c in candidates if 20 < c < W - 20])

# If not many candidates, add fallback midpoints
if len(candidates) < 2:
    candidates += [int(W / 3), int(2 * W / 3)]

# Remove duplicates and sort
candidates = sorted(set(candidates))

# --- Score every pair (s1 < s2) of candidates to create 3 segments
alpha = 0.45  # penalty weight on separators (tuneable)
best_score = -1e12
best_pair = None

for i in range(len(candidates)):
    for j in range(i + 1, len(candidates)):
        s1, s2 = candidates[i], candidates[j]

        # ensure reasonable widths
        w1, w2, w3 = s1, s2 - s1, W - 1 - s2
        if min(w1, w2, w3) < 40:  # too narrow
            continue

        e1 = col_density[:s1].sum()
        e2 = col_density[s1:s2].sum()
        e3 = col_density[s2:].sum()
        penalty = col_density[s1] + col_density[s2]

        score = (e1 + e2 + e3) - alpha * penalty * W  # scale penalty by W

        # small regularizer to prefer evenly sized bins if scores close
        size_balance = -np.std([w1, w2, w3]) * 0.2
        score += size_balance

        if score > best_score:
            best_score = score
            best_pair = (s1, s2)

# --- Fallback to equal thirds if no valid pair
if best_pair is None:
    best_pair = (int(W / 3), int(2 * W / 3))

s1, s2 = best_pair
cuts = [0, s1, s2, W - 1]

# --- Final refinement: contour -> GrabCut -> upward grow
bin_boxes = []
for i in range(3):
    x1, x2 = cuts[i], cuts[i + 1]
    if x2 - x1 < 40:
        continue

    # Patch inside band
    patch = gray[band_y0:band_y1, x1:x2 + 1].copy()
    Hp, Wp = patch.shape

    # --- 1) Quick horizontal crop using Sobel X
    sobelx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    col_proj = np.abs(sobelx).sum(axis=0)
    col_proj = cv2.GaussianBlur(col_proj.reshape(1, -1), (1, 31), 0).ravel()
    thr_h = col_proj.max() * 0.22
    cols = np.where(col_proj > thr_h)[0]

    if len(cols) > 0:
        px1 = max(0, cols[0] - 3)
        px2 = min(Wp - 1, cols[-1] + 3)
    else:
        px1, px2 = 0, Wp - 1

    # --- 2) Initial mask via adaptive thresholding
    sub = patch[:, px1:px2 + 1]
    if sub.size == 0:
        continue

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sub_clahe = clahe.apply(sub)

    th = cv2.adaptiveThreshold(
        sub_clahe, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31, 6
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    # --- Find largest contour in the thresholded image
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbox = None

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 300:
            bx, by, bw, bh = cv2.boundingRect(largest)
            bbox = (bx, by, bw, bh)

    # --- Fallback to Otsu threshold if adaptive failed
    if bbox is None:
        eq = cv2.equalizeHist(sub)
        _, ot = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ot = cv2.morphologyEx(ot, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(ot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 200:
                bx, by, bw, bh = cv2.boundingRect(largest)
                bbox = (bx, by, bw, bh)

    # --- Final fallback: use whole subregion
    if bbox is None:
        bx, by, bw, bh = 0, 0, sub.shape[1], sub.shape[0]
        bbox = (bx, by, bw, bh)

    # --- 3) GrabCut refinement (use expanded rect in patch coordinates)
    grab_expand = int(0.06 * max(Wp, Hp))  # expand rectangle slightly
    rx = max(0, bx - grab_expand)
    ry = max(0, by - grab_expand)
    rw = min(sub.shape[1], bx + bw + grab_expand) - rx
    rh = min(sub.shape[0], by + bh + grab_expand) - ry

    # --- Prepare mask for GrabCut
    gc_mask = np.zeros(sub.shape, dtype=np.uint8)
    rect = (rx, ry, max(2, rw), max(2, rh))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    # Need BGR image for GrabCut; convert single-channel sub to 3-channel
    sub_bgr = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)

    try:
        cv2.grabCut(sub_bgr, gc_mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

        # Extract final mask where probable/definite foreground
        mask2 = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255, 0
        ).astype('uint8')

        # Small morphological cleanup
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel, iterations=1)
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel, iterations=1)

    except Exception:
        # If GrabCut fails for any reason, fallback to previous threshold mask
        mask2 = th

    # --- Get largest connected component in mask2 and its bounding box (tight)
    contours, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_bbox = None

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 100:
            fx, fy, fw, fh = cv2.boundingRect(largest)
            final_bbox = (fx, fy, fw, fh)

    # Fallback if none
    if final_bbox is None:
        fx, fy, fw, fh = bx, by, bw, bh
        final_bbox = (fx, fy, fw, fh)

    # --- Map back to full image coordinates
    FX = x1 + px1 + final_bbox[0]
    FY = band_y0 + final_bbox[1]
    FW = final_bbox[2]
    FH = final_bbox[3]

    # --- 5) Upward grow; check rows above FY (in full image), extend while evidence exists
    grow_max = int(0.12 * H)  # don't grow more than 12% of image height
    grow = 0

    while grow < grow_max and FY > 5:
        test_row = FY - 1

        # Sample a horizontal slice around the center of the box
        cx0 = max(FX + 2, int(FX + 0.25 * FW))
        cx1 = min(FX + FW - 2, int(FX + 0.75 * FW))
        if cx1 <= cx0:
            cx0, cx1 = FX, FX + FW - 1

        row_patch = gray[max(0, test_row - 1):test_row + 2, cx0:cx1]

        # If no patch, stop growing
        if row_patch.size == 0:
            break

        # Evidence: mean gradient in that tiny row patch
        grad = cv2.Sobel(row_patch, cv2.CV_32F, 0, 1, ksize=3)
        grad_mean = np.abs(grad).mean()

        # Intensity difference from background band above image
        bg_sample = gray[max(0, band_y0 - 10):band_y0, cx0:cx1]
        bg_mean = float(bg_sample.mean()) if bg_sample.size > 0 else float(gray.mean())
        row_mean = float(row_patch.mean())

        # If the patch differs strongly from background or has gradient, stop
        if abs(row_mean - bg_mean) < 8 and grad_mean < 2.5:
            break

        FY -= 1
        FH += 1
        grow += 1

    # --- Save the final bounding box (bin region)
    bin_boxes.append((FX, FY, FW, FH))

# small padding to avoid clipping
pad_x = 4
pad_y = 4
FX = max(0, FX - pad_x)
FY = max(0, FY - pad_y)
FW = min(W - FX, FW + 2 * pad_x)
FH = min(H - FY, FH + 2 * pad_y)

# sanity checks
if FW >= 40 and FH >= int(0.12 * H):
    bin_boxes.append((int(FX), int(FY), int(FW), int(FH)))

# Ensure we have 3 boxes; if not, fallback to equal thirds
if len(bin_boxes) != 3:
    thirds = [0, int(W / 3), int(2 * W / 3), W - 1]
    bin_boxes = []
    for i in range(3):
        X = thirds[i]
        Wb = thirds[i + 1] - thirds[i]
        bin_boxes.append((X, band_y0, Wb, band_y1 - band_y0))

# final visualize
vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
for i, (x, y, w, h) in enumerate(bin_boxes, 1):
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(
        vis,
        f"Bin {i}",
        (x + 6, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )

plt.figure(figsize=(14, 6))
plt.imshow(vis)
plt.axis("off")
plt.title("Detected Bin Boxes")
plt.show()

print("Final boxes:")
for i, b in enumerate(bin_boxes, 1):
    print(f"Bin {i}: x={b[0]}, y={b[1]}, w={b[2]}, h={b[3]}")
