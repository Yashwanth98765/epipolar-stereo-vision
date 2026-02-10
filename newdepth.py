import cv2
import numpy as np
import os
import sys

# ================= CONFIGURATION =================
# 1. Camera URLs
URL_LEFT  = "http://192.168.0.6:81/stream"
URL_RIGHT = "http://192.168.0.5:81/stream"

# 2. Files
CALIB_FILE = "stereo1_maps.npz"

# 3. Filtering Settings (Adjust if your face gets cut off)
# Only save points between 30cm (0.3m) and 90cm (0.9m)
MIN_DEPTH_M = 0.3
MAX_DEPTH_M = 0.9

# ================= SETUP =================
# Load Calibration Data
try:
    cv_file = np.load(CALIB_FILE)
    mapLx, mapLy = cv_file["stereoMapL_x"], cv_file["stereoMapL_y"]
    mapRx, mapRy = cv_file["stereoMapR_x"], cv_file["stereoMapR_y"]
    Q = cv_file["Q"]
except IOError:
    sys.exit("Error: stereo1_maps.npz not found.")

# 1. Main Stereo Matcher (SGBM)
left_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16*6, # 96
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# 2. WLS Filter (Makes the skin smooth)
right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
wls_filter.setLambda(8000.0)
wls_filter.setSigmaColor(1.5)

# ================= SAVE FUNCTION (CLEAN VERSION) =================
def save_point_cloud(filename, disparity_map, color_image, Q_matrix):
    print(f"Processing 3D data for {filename}...")
    
    # 1. Reproject Image to 3D Space (X, Y, Z coordinates)
    points_3d = cv2.reprojectImageTo3D(disparity_map, Q_matrix)
    
    # 2. Create Cleaning Masks
    # Filter A: Valid Disparity (Remove infinity)
    mask_disp = disparity_map > disparity_map.min()
    
    # Filter B: DEPTH CUTOFF (The "Noise Killer")
    # Only keep points where Z is between MIN and MAX distance
    mask_depth = (points_3d[:,:,2] > MIN_DEPTH_M) & (points_3d[:,:,2] < MAX_DEPTH_M)
    
    # Filter C: BOX CUTOFF (Remove messy edges on sides)
    # Keep X and Y within 0.5 meters of the center
    mask_box = (np.abs(points_3d[:,:,0]) < 0.5) & (np.abs(points_3d[:,:,1]) < 0.5)
    
    # Combine filters
    full_mask = mask_disp & mask_depth & mask_box
    
    # 3. Apply the mask to keep only good points
    out_points = points_3d[full_mask]
    out_colors = color_image[full_mask]
    
    # 4. Color Correction (OpenCV is BGR, PLY needs RGB)
    out_colors = cv2.cvtColor(out_colors.reshape(-1, 1, 3), cv2.COLOR_BGR2RGB).reshape(-1, 3)

    if len(out_points) == 0:
        print("Error: No points found! You might be too far or too close.")
        return

    print(f"Writing {len(out_points)} cleaned points to file...")

    # 5. Write PLY File
    header = f"""ply
format ascii 1.0
element vertex {len(out_points)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    with open(filename, "w") as f:
        f.write(header)
        for i in range(len(out_points)):
            x, y, z = out_points[i]
            r, g, b = out_colors[i]
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")
            
    print(f"Saved successfully! Open {filename} in MeshLab.")

# ================= MAIN LOOP =================
print("3D Scanner Ready (Clean Mode).")
print(f"Saving range: {MIN_DEPTH_M*100:.0f}cm to {MAX_DEPTH_M*100:.0f}cm")
print("Press 's' to save. Press 'q' to quit.")

capL = cv2.VideoCapture(URL_LEFT)
capR = cv2.VideoCapture(URL_RIGHT)
capL.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Reduce lag

while True:
    if not capL.grab() or not capR.grab(): continue
    _, imgL_raw = capL.retrieve()
    _, imgR_raw = capR.retrieve()
    if imgL_raw is None or imgR_raw is None: continue

    # 1. Rectify (Align images)
    rectL = cv2.remap(imgL_raw, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(imgR_raw, mapRx, mapRy, cv2.INTER_LINEAR)

    # 2. Compute Disparity
    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
    
    dispL = left_matcher.compute(grayL, grayR)
    dispR = right_matcher.compute(grayR, grayL)
    
    # 3. Apply WLS Filter (Smoothing)
    filtered_disp = wls_filter.filter(dispL, grayL, disparity_map_right=dispR)
    
    # 4. Visualization
    disp_vis = cv2.normalize(filtered_disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    cv2.imshow("3D Scanner (Press 's')", np.hstack((rectL, disp_color)))

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Pass the WLS filtered disparity divided by 16 for correct scale
        save_point_cloud("clean2_face_scan2.ply", filtered_disp.astype(np.float32)/16.0, rectL, Q)

capL.release()
capR.release()
cv2.destroyAllWindows()
