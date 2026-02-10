# /////////////////////////////////////////epipolar lines///////////////////////////

import cv2
import numpy as np
import os
import sys

# ================= CONFIGURATION =================
URL_LEFT  = "http://192.168.0.5:81/stream"  # Use your CORRECT IPs
URL_RIGHT = "http://192.168.0.6:81/stream"

CALIB_FILE  = "stereo4_maps.npz"

# ================= SETUP =================
if not os.path.exists(CALIB_FILE):
    sys.exit("Error: stereo4_maps.npz not found. Please calibrate first.")
# Load Calibration
cv_file = np.load(CALIB_FILE)
mapLx, mapLy = cv_file["stereoMapL_x"], cv_file["stereoMapL_y"]
mapRx, mapRy = cv_file["stereoMapR_x"], cv_file["stereoMapR_y"]

print("Alignment Check Tool Started.")
print("1. GREEN lines are the automatic grid.")
print("2. CLICK anywhere on the LEFT image to draw a RED check-line.")
print("3. Press 'q' to quit.")

# Mouse Callback Variables
click_y = -1

def mouse_click(event, x, y, flags, param):
    global click_y
    if event == cv2.EVENT_LBUTTONDOWN:
        click_y = y  # Store the Y-coordinate of the click

# Initialize Windows
cv2.namedWindow("Epipolar Alignment Check", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Epipolar Alignment Check", mouse_click)

capL = cv2.VideoCapture(URL_LEFT)
capR = cv2.VideoCapture(URL_RIGHT)

# Reduce buffer for lower latency
capL.set(cv2.CAP_PROP_BUFFERSIZE, 1)
capR.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while True:
    if not capL.grab() or not capR.grab(): continue
    _, imgL_raw = capL.retrieve()
    _, imgR_raw = capR.retrieve()
    
    if imgL_raw is None or imgR_raw is None: continue

    # 1. RECTIFY (Crucial Step!)
    # Without this, the lines will never align.
    rectL = cv2.remap(imgL_raw, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(imgR_raw, mapRx, mapRy, cv2.INTER_LINEAR)

    # 2. Combine Images Side-by-Side
    combined = np.hstack((rectL, rectR))
    h, w, _ = combined.shape

    # 3. Draw Green Epipolar Grid (Every 30 pixels)
    for y in range(0, h, 30):
        cv2.line(combined, (0, y), (w, y), (0, 255, 0), 1)

    # 4. Draw User's Red Check-Line (If clicked)
    if click_y >= 0:
        cv2.line(combined, (0, click_y), (w, click_y), (0, 0, 255), 2)
        # Draw small circle where user clicked
        cv2.circle(combined, (w//4, click_y), 5, (0, 0, 255), -1) 
        cv2.putText(combined, "Check Line", (10, click_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 5. Show
    cv2.imshow("Epipolar Alignment Check", combined)

    if cv2.waitKey(1) == ord('q'):
        break

capL.release()
capR.release()
cv2.destroyAllWindows()