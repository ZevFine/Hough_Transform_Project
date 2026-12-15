
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import hough_line, hough_line_peaks

image = np.zeros((512, 512), dtype=np.uint8)
for p1, p2 in [((40, 70), (450, 70)), ((80, 30), (80, 460)), ((30, 400), (450, 100)), ((100, 450), (400, 150)), ((250, 20), (400, 480))]:
    cv2.line(image, p1, p2, 255, 2)

edges = image > 0
angles = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)
hspace, theta, rho = hough_line(edges, theta=angles)
accums, peak_angles, peak_rhos = hough_line_peaks(hspace, theta, rho, min_distance=10, min_angle=5, threshold=20, num_peaks=20)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].imshow(image, cmap="gray")
ax[0].set_title("Synthetic Image (5 Lines)")
ax[0].axis("off")
ax[1].imshow(np.log1p(hspace), cmap="hot", aspect="auto", origin="lower", extent=[np.degrees(theta[0]), np.degrees(theta[-1]), rho[0], rho[-1]])
ax[1].set_title(f"Classic Hough Transform ({len(accums)} Peaks)")
ax[1].set_xlabel("Theta (degrees)")
ax[1].set_ylabel("Rho (pixels)")
ax[1].legend()
plt.tight_layout()
plt.savefig("classic_hough.png", dpi=200)
plt.show()
