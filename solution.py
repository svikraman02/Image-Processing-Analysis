# --- Task 6 (Revised): Count dog and check overflow ---
import cv2
import numpy as np
import matplotlib.pyplot as plt

annot = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
overflow_flags = []

for i, (x, y, w, h) in enumerate(bin_boxes, 1):
    roi = gray[y:y + h, x:x + w]
    top = roi[0:int(0.18 * h), :]
    top_blur = cv2.GaussianBlur(top, (5, 5), 0)

    k = np.ones((3, 3), np.uint8)
    _, top_bin = cv2.threshold(top_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    top_bin = cv2.morphologyEx(top_bin, cv2.MORPH_OPEN, k, iterations=1)

    white_ratio = np.mean(top_bin == 255)
    is_overflowing = white_ratio > 0.15
    overflow_flags.append(is_overflowing)

    color = (0, 0, 255) if is_overflowing else (0, 255, 0)
    cv2.rectangle(annot, (x, y), (x + w, y + h), color, 3)
    cv2.putText(
        annot,
        f"Bin {i}: {'Overflow' if is_overflowing else 'OK'}",
        (x + 5, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )

print(f"Total Dogs detected: {len(bin_boxes)}")
for i, flag in enumerate(overflow_flags, 1):
    print(f"Dog {i}: {'Overflowing' if flag else 'Not Overflowing'}")

plt.figure(figsize=(12, 7))
plt.title("Dogs with Overflow Status")
plt.imshow(cv2.cvtColor(annot, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
