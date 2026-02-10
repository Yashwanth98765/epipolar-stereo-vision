# # ==========================================================
# # RYZEN / HP OMEN CRASH FIX
# # ==========================================================
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# import cv2
# import numpy as np
# import time
# import sys

# # ==========================================================
# # 1. CONFIGURATION
# # ==========================================================
# # Files
# NPZ_PATH = 'stereo_calibration.npz'
# YUNET_MODEL = 'face_detection_yunet_2023mar.onnx'  # <--- MAKE SURE THIS FILE EXISTS

# # Cameras
# URL_LEFT = "http://192.168.0.196:81/stream"
# URL_RIGHT = "http://192.168.0.197:81/stream"
# WIDTH, HEIGHT = 640, 480
# SWAP_CAMERAS = True 

# # Stereo Settings
# NUM_DISPARITIES = 16 * 10
# BLOCK_SIZE = 5
# REAL_DEPTH_THRESHOLD = 0.015 

# # ==========================================================
# # 2. SETUP YUNET & CALIBRATION
# # ==========================================================
# print("[SYSTEM] Loading YuNet Face Detector...")
# if not os.path.exists(YUNET_MODEL):
#     print(f"[ERROR] YuNet model file '{YUNET_MODEL}' missing!")
#     print("Download it from: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet")
#     sys.exit()

# # Initialize YuNet
# face_detector = cv2.FaceDetectorYN.create(
#     model=YUNET_MODEL,
#     config="",
#     input_size=(WIDTH, HEIGHT),
#     score_threshold=0.6,
#     nms_threshold=0.3,
#     top_k=1
# )
# print("[SYSTEM] YuNet Initialized.")

# # Load Calibration
# print(f"[SYSTEM] Loading calibration from {NPZ_PATH}...")
# if not os.path.exists(NPZ_PATH):
#     print(f"[ERROR] Calibration file '{NPZ_PATH}' not found!")
#     sys.exit()

# try:
#     data = np.load(NPZ_PATH)
#     K_L, D_L = data['mtx_l'], data['dist_l']
#     K_R, D_R = data['mtx_r'], data['dist_r']
#     R, T = data['R'], data['T']
    
#     f_pixel = (K_L[0, 0] + K_L[1, 1]) / 2.0
#     B_meter = abs(T[0][0])
    
#     # Rectification Maps
#     R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K_L, D_L, K_R, D_R, (WIDTH, HEIGHT), R, T, alpha=0)
#     map1_L, map2_L = cv2.initUndistortRectifyMap(K_L, D_L, R1, P1, (WIDTH, HEIGHT), cv2.CV_16SC2)
#     map1_R, map2_R = cv2.initUndistortRectifyMap(K_R, D_R, R2, P2, (WIDTH, HEIGHT), cv2.CV_16SC2)

# except Exception as e:
#     print(f"[CRITICAL ERROR] {e}")
#     sys.exit()

# stereo = cv2.StereoSGBM_create(
#     minDisparity=0, numDisparities=NUM_DISPARITIES, blockSize=BLOCK_SIZE,
#     P1=8 * 3 * BLOCK_SIZE**2, P2=32 * 3 * BLOCK_SIZE**2,
#     disp12MaxDiff=1, uniquenessRatio=5, speckleWindowSize=50, speckleRange=32
# )

# def get_robust_disparity(disparity_map, x, y, window=5):
#     h, w = disparity_map.shape
#     y_min, y_max = max(0, y - window), min(h, y + window + 1)
#     x_min, x_max = max(0, x - window), min(w, x + window + 1)
#     roi = disparity_map[y_min:y_max, x_min:x_max]
#     valid = roi[roi > 0]
#     return np.median(valid) if len(valid) > 0 else 0.0

# # ==========================================================
# # 3. MAIN LOOP
# # ==========================================================
# print(f"[SYSTEM] Connecting to cameras...")
# capL = cv2.VideoCapture(URL_LEFT)
# capR = cv2.VideoCapture(URL_RIGHT)
# capL.set(cv2.CAP_PROP_BUFFERSIZE, 1)
# capR.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# print("[SYSTEM] Running! Press 'q' to quit.")

# while True:
#     if not capL.grab() or not capR.grab(): continue
#     _, frameL = capL.retrieve()
#     _, frameR = capR.retrieve()

#     if frameL is None or frameR is None: continue
    
#     frameL = cv2.resize(frameL, (WIDTH, HEIGHT))
#     frameR = cv2.resize(frameR, (WIDTH, HEIGHT))
#     if SWAP_CAMERAS: frameL, frameR = frameR, frameL

#     # Rectification
#     rect_L = cv2.remap(frameL, map1_L, map2_L, cv2.INTER_LINEAR)
#     rect_R = cv2.remap(frameR, map1_R, map2_R, cv2.INTER_LINEAR)
    
#     # Disparity
#     grayL = cv2.cvtColor(rect_L, cv2.COLOR_BGR2GRAY)
#     grayR = cv2.cvtColor(rect_R, cv2.COLOR_BGR2GRAY)
#     disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
#     disparity = cv2.medianBlur(disparity, 5)

#     # --- FACE DETECTION (YUNET) ---
#     # YuNet expects BGR, so we can pass rect_L directly (no need for RGB conversion)
#     face_detector.setInputSize((WIDTH, HEIGHT))
#     _, faces = face_detector.detect(rect_L)

#     status_text = "SEARCHING..."
#     color_text = (200, 200, 200)

#     if faces is not None:
#         for face in faces:
#             # YuNet returns: [x, y, w, h, x_re, y_re, x_le, y_le, x_nose, y_nose, ...]
#             # Keypoints: 0-1: Right Eye, 2-3: Left Eye, 4-5: Nose, 6-7: Mouth Right, 8-9: Mouth Left
#             # Note: YuNet landmarks are 5 points, simpler than MediaPipe's 468.
            
#             # Extract Nose
#             # nx, ny = int(face[4]), int(face[5])
            
#             # Extract "Cheeks" (We approximate cheeks using Eye corners or bounding box edges)
#             # Since YuNet doesn't give specific cheek points, we use points slightly left/right of nose
#             # lx, ly = int(face[0]), int(face[5] + 20) # Approx Left cheek (Under Right Eye)
#             # rx, ry = int(face[2]), int(face[5] + 20) # Approx Right cheek (Under Left Eye)
#             # lx, ly = int(face[6]), int(face[7])   # Mouth right
#             # rx, ry = int(face[8]), int(face[9])   # Mouth left
            
#             nx, ny = int(face[8]), int(face[9])

#             lx, ly = int(face[10]), int(face[11])  # mouth right
#             rx, ry = int(face[12]), int(face[13])  # mouth left


#             # Draw Bounds
#             box_x, box_y, box_w, box_h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
#             # cv2.rectangle(rect_L, (box_x, box_y), (box_x+box_w, box_y+box_h), (255, 255, 255), 1)

#             if 0 <= nx < WIDTH and 0 <= ny < HEIGHT:
#                 d_nose = get_robust_disparity(disparity, nx, ny)
#                 # Cheeks might fail if logic is loose, so we add safety checks
#                 d_l = get_robust_disparity(disparity, lx, ly)
#                 d_r = get_robust_disparity(disparity, rx, ry)

#                 if d_nose > 0 and d_l > 0 and d_r > 0:
#                     z_nose = (f_pixel * B_meter) / d_nose
#                     z_l = (f_pixel * B_meter) / d_l
#                     z_r = (f_pixel * B_meter) / d_r
                    
#                     diff = ((z_l + z_r) / 2) - z_nose
                    
#                     if diff > REAL_DEPTH_THRESHOLD:
#                         status_text = f"REAL ({diff*100:.1f}cm)"
#                         color_text = (0, 255, 0)
#                     else:
#                         status_text = f"FAKE/FLAT ({diff*100:.1f}cm)"
#                         color_text = (0, 0, 255)

#                     # Draw dots
#                     cv2.circle(rect_L, (nx, ny), 5, (0, 255, 0), -1)
#                     cv2.circle(rect_L, (lx, ly), 5, (255, 0, 0), -1)
#                     cv2.circle(rect_L, (rx, ry), 5, (255, 0, 0), -1)

#     # Display
#     disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
#     disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    
#     cv2.putText(rect_L, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_text, 2)
#     combined = np.hstack((rect_L, disp_color))
    
#     cv2.imshow("Stereo Liveness (YuNet)", combined)
#     if cv2.waitKey(1) & 0xFF == ord('q'): break

# capL.release()
# capR.release()
# cv2.destroyAllWindows()




# import numpy as np

# # Load the file
# data = np.load('stereo_calibration.npz')

# # Print all values
# for key in data.files:
#     print(f"--- {key} ---")
#     print(data[key])
#     print()

# import sys
# import cv2
# import numpy as np

# print("Python version:", sys.version)
# print("NumPy version:", np.__version__)
# print("OpenCV version:", cv2.__version__)

# # Check if ximgproc is available
# print("ximgproc available:", hasattr(cv2, 'ximgproc'))


import cv2
import numpy as np

print(f"OpenCV Version: {cv2.__version__}")
try:
    # Try to access the WLS Filter
    filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=cv2.StereoBM_create())
    print("✅ SUCCESS: WLS Filter is available! You are ready to run the depth code.")
except AttributeError:
    print("❌ ERROR: ximgproc is missing. Please run the pip commands above.")