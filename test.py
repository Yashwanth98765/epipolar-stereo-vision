import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import sys

# ==========================================================  code for the meterix caluclations only depth and disparity
# CONFIG
# ==========================================================
NPZ_PATH = 'stereo_calibration.npz'
YUNET_MODEL = 'face_detection_yunet_2023mar.onnx'

URL_LEFT = "http://192.168.0.196:81/stream"
URL_RIGHT = "http://192.168.0.197:81/stream"

WIDTH, HEIGHT = 640, 480
SWAP_CAMERAS = True

NUM_DISPARITIES = 16 * 12
BLOCK_SIZE = 7

# ==========================================================
# LOAD MODELS & CALIBRATION
# ==========================================================
if not os.path.exists(YUNET_MODEL):
    sys.exit("YuNet model missing")

face_detector = cv2.FaceDetectorYN.create(
    model=YUNET_MODEL,
    config="",
    input_size=(WIDTH, HEIGHT),
    score_threshold=0.7,
    nms_threshold=0.3,
    top_k=1
)

data = np.load(NPZ_PATH)
K_L, D_L = data['mtx_l'], data['dist_l']
K_R, D_R = data['mtx_r'], data['dist_r']
R, T = data['R'], data['T']

f_pixel = (K_L[0, 0] + K_L[1, 1]) / 2.0
B_meter = abs(T[0][0])

R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    K_L, D_L, K_R, D_R, (WIDTH, HEIGHT), R, T, alpha=0
)

map1_L, map2_L = cv2.initUndistortRectifyMap(
    K_L, D_L, R1, P1, (WIDTH, HEIGHT), cv2.CV_16SC2
)
map1_R, map2_R = cv2.initUndistortRectifyMap(
    K_R, D_R, R2, P2, (WIDTH, HEIGHT), cv2.CV_16SC2
)

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=NUM_DISPARITIES,
    blockSize=BLOCK_SIZE,
    P1=8 * 3 * BLOCK_SIZE**2,
    P2=32 * 3 * BLOCK_SIZE**2,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)

def get_disp(disp, x, y, w=7):
    h, W = disp.shape
    x0, x1 = max(0, x-w), min(W, x+w+1)
    y0, y1 = max(0, y-w), min(h, y+w+1)
    roi = disp[y0:y1, x0:x1]
    roi = roi[roi > 1.0]
    return np.median(roi) if len(roi) else 0.0

# ==========================================================
# MAIN LOOP
# ==========================================================
capL = cv2.VideoCapture(URL_LEFT)
capR = cv2.VideoCapture(URL_RIGHT)

print("[DEBUG] Showing raw disparity & depth values")

while True:
    if not capL.grab() or not capR.grab():
        continue

    _, frameL = capL.retrieve()
    _, frameR = capR.retrieve()
    if frameL is None or frameR is None:
        continue

    frameL = cv2.resize(frameL, (WIDTH, HEIGHT))
    frameR = cv2.resize(frameR, (WIDTH, HEIGHT))
    if SWAP_CAMERAS:
        frameL, frameR = frameR, frameL

    rect_L = cv2.remap(frameL, map1_L, map2_L, cv2.INTER_LINEAR)
    rect_R = cv2.remap(frameR, map1_R, map2_R, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rect_L, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rect_R, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    disparity = cv2.medianBlur(disparity, 5)

    face_detector.setInputSize((WIDTH, HEIGHT))
    _, faces = face_detector.detect(rect_L)

    if faces is not None:
        for face in faces:
            landmarks = [
                ("RE", int(face[4]), int(face[5])),
                ("LE", int(face[6]), int(face[7])),
                ("N ", int(face[8]), int(face[9])),
                ("RM", int(face[10]), int(face[11])),
                ("LM", int(face[12]), int(face[13]))
            ]

            for name, x, y in landmarks:
                d = get_disp(disparity, x, y)
                if d > 0:
                    z = (f_pixel * B_meter) / d
                    text = f"{name}: d={d:.1f}px z={z:.2f}m"
                else:
                    text = f"{name}: invalid"

                print(text)
                cv2.circle(rect_L, (x, y), 4, (0, 255, 0), -1)
                cv2.putText(rect_L, text, (x+5, y-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 255, 255), 1)

            x, y, w, h = map(int, face[:4])
            cv2.rectangle(rect_L, (x, y), (x+w, y+h), (255, 255, 255), 1)

            print("-" * 50)

    disp_vis = cv2.normalize(disparity, None, 0, 255,
                             cv2.NORM_MINMAX, cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    cv2.imshow("DEBUG Depth / Disparity", np.hstack((rect_L, disp_color)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capL.release()
capR.release()
cv2.destroyAllWindows()

# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# import cv2
# import numpy as np
# import sys

# # ========================================================== with frames 
# # CONFIG
# # ==========================================================
# NPZ_PATH = 'stereo_calibration.npz'
# YUNET_MODEL = 'face_detection_yunet_2023mar.onnx'

# URL_LEFT = "http://192.168.0.196:81/stream"
# URL_RIGHT = "http://192.168.0.197:81/stream"

# WIDTH, HEIGHT = 640, 480
# SWAP_CAMERAS = True

# NUM_DISPARITIES = 16 * 12
# BLOCK_SIZE = 7

# # REAL / FAKE THRESHOLDS
# Z_SPREAD_THRESHOLD = 1.0   # meters
# NOSE_Z_THRESHOLD   = 0.5   # meters

# # FRAME CONFIRMATION
# REAL_FRAMES_REQUIRED = 3
# real_frame_counter = 0

# # ==========================================================
# # LOAD MODELS & CALIBRATION
# # ==========================================================
# if not os.path.exists(YUNET_MODEL):
#     sys.exit("YuNet model missing")

# face_detector = cv2.FaceDetectorYN.create(
#     model=YUNET_MODEL,
#     config="",
#     input_size=(WIDTH, HEIGHT),
#     score_threshold=0.7,
#     nms_threshold=0.3,
#     top_k=1
# )

# data = np.load(NPZ_PATH)
# K_L, D_L = data['mtx_l'], data['dist_l']
# K_R, D_R = data['mtx_r'], data['dist_r']
# R, T = data['R'], data['T']

# f_pixel = (K_L[0, 0] + K_L[1, 1]) / 2.0
# B_meter = abs(T[0][0])

# R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
#     K_L, D_L, K_R, D_R, (WIDTH, HEIGHT), R, T, alpha=0
# )

# map1_L, map2_L = cv2.initUndistortRectifyMap(
#     K_L, D_L, R1, P1, (WIDTH, HEIGHT), cv2.CV_16SC2
# )
# map1_R, map2_R = cv2.initUndistortRectifyMap(
#     K_R, D_R, R2, P2, (WIDTH, HEIGHT), cv2.CV_16SC2
# )

# stereo = cv2.StereoSGBM_create(
#     minDisparity=0,
#     numDisparities=NUM_DISPARITIES,
#     blockSize=BLOCK_SIZE,
#     P1=8 * 3 * BLOCK_SIZE**2,
#     P2=32 * 3 * BLOCK_SIZE**2,
#     uniquenessRatio=10,
#     speckleWindowSize=100,
#     speckleRange=32
# )

# def get_disp(disp, x, y, w=7):
#     h, W = disp.shape
#     x0, x1 = max(0, x-w), min(W, x+w+1)
#     y0, y1 = max(0, y-w), min(h, y+w+1)
#     roi = disp[y0:y1, x0:x1]
#     roi = roi[roi > 1.0]
#     return np.median(roi) if len(roi) else 0.0

# # ==========================================================
# # MAIN LOOP
# # ==========================================================
# capL = cv2.VideoCapture(URL_LEFT)
# capR = cv2.VideoCapture(URL_RIGHT)

# print("[INFO] Stereo face liveness detection started")

# while True:
#     if not capL.grab() or not capR.grab():
#         continue

#     _, frameL = capL.retrieve()
#     _, frameR = capR.retrieve()
#     if frameL is None or frameR is None:
#         continue

#     frameL = cv2.resize(frameL, (WIDTH, HEIGHT))
#     frameR = cv2.resize(frameR, (WIDTH, HEIGHT))
#     if SWAP_CAMERAS:
#         frameL, frameR = frameR, frameL

#     rect_L = cv2.remap(frameL, map1_L, map2_L, cv2.INTER_LINEAR)
#     rect_R = cv2.remap(frameR, map1_R, map2_R, cv2.INTER_LINEAR)

#     grayL = cv2.cvtColor(rect_L, cv2.COLOR_BGR2GRAY)
#     grayR = cv2.cvtColor(rect_R, cv2.COLOR_BGR2GRAY)

#     disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
#     disparity = cv2.medianBlur(disparity, 5)

#     face_detector.setInputSize((WIDTH, HEIGHT))
#     _, faces = face_detector.detect(rect_L)

#     frame_is_real = False

#     if faces is not None:
#         for face in faces:
#             depth_values = {}

#             landmarks = [
#                 ("RE", int(face[4]), int(face[5])),
#                 ("LE", int(face[6]), int(face[7])),
#                 ("N ", int(face[8]), int(face[9]))
#             ]

#             for name, x, y in landmarks:
#                 d = get_disp(disparity, x, y)
#                 if d > 0:
#                     z = (f_pixel * B_meter) / d
#                     depth_values[name] = z

#                     text = f"{name}: d={d:.1f}px z={z:.2f}m"
#                 else:
#                     text = f"{name}: invalid"

#                 cv2.circle(rect_L, (x, y), 4, (0, 255, 0), -1)
#                 cv2.putText(rect_L, text, (x+5, y-5),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.4,
#                             (0, 255, 255), 1)

#             if all(k in depth_values for k in ("RE", "LE", "N ")):
#                 z_vals = list(depth_values.values())
#                 z_spread = max(z_vals) - min(z_vals)
#                 nose_z = depth_values["N "]

#                 if z_spread > Z_SPREAD_THRESHOLD and nose_z > NOSE_Z_THRESHOLD:
#                     frame_is_real = True

#             x, y, w, h = map(int, face[:4])

#     # ===============================
#     # FRAME CONFIRMATION LOGIC
#     # ===============================
#     if frame_is_real:
#         real_frame_counter += 1
#     else:
#         real_frame_counter = 0

#     if real_frame_counter >= REAL_FRAMES_REQUIRED:
#         status = "REAL FACE"
#         color = (0, 255, 0)
#     else:
#         status = "CHECKING..."
#         color = (0, 0, 255)

#     if faces is not None:
#         cv2.rectangle(rect_L, (x, y), (x+w, y+h), color, 2)
#         cv2.putText(rect_L, status,
#                     (x, y-10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

#     # ===============================
#     # 🚀 ARDUINO / PI TRIGGER POINT
#     # ===============================
#     # if real_frame_counter == REAL_FRAMES_REQUIRED:
#     #     unlock_door()

#     disp_vis = cv2.normalize(disparity, None, 0, 255,
#                              cv2.NORM_MINMAX, cv2.CV_8U)
#     disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

#     cv2.imshow("Stereo Liveness Detection", np.hstack((rect_L, disp_color)))

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# capL.release()
# capR.release()
# cv2.destroyAllWindows()