# stereo_math.py
import cv2
import numpy as np
import config

def load_calibration():
    """
    Loads .npz file and calculates Rectification Maps & Focal Lengths.
    """
    print(f"Loading calibration from {config.CALIB_FILE}...")
    try:
        data = np.load(config.CALIB_FILE)
        K_L, D_L = data['mtx_l'], data['dist_l']
        K_R, D_R = data['mtx_r'], data['dist_r']
        R, T = data['R'], data['T']
        
        # 1. Calculate Focal Length (f) and Baseline (B)
        f_pixel = (K_L[0, 0] + K_L[1, 1]) / 2.0
        B_meter = abs(T[0][0])
        
        print(f"Focal Length: {f_pixel:.2f} px")
        print(f"Baseline:     {B_meter:.4f} m")

        # 2. Generate Rectification Maps
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K_L, D_L, K_R, D_R, (config.WIDTH, config.HEIGHT), R, T, alpha=0
        )
        map1_L, map2_L = cv2.initUndistortRectifyMap(
            K_L, D_L, R1, P1, (config.WIDTH, config.HEIGHT), cv2.CV_16SC2
        )
        map1_R, map2_R = cv2.initUndistortRectifyMap(
            K_R, D_R, R2, P2, (config.WIDTH, config.HEIGHT), cv2.CV_16SC2
        )
        
        return map1_L, map2_L, map1_R, map2_R, f_pixel, B_meter

    except Exception as e:
        print(f"CRITICAL ERROR loading calibration: {e}")
        return None, None, None, None, None, None

def get_robust_disparity(disparity_map, x, y, window=5):
    """
    Returns the median disparity value around a pixel (x,y) to filter noise.
    """
    h, w = disparity_map.shape
    
    y_min = max(0, y - window)
    y_max = min(h, y + window + 1)
    x_min = max(0, x - window)
    x_max = min(w, x + window + 1)
    
    roi = disparity_map[y_min:y_max, x_min:x_max]
    valid_pixels = roi[roi > 0]
    
    if len(valid_pixels) > 0:
        return np.median(valid_pixels)
    else:
        return 0.0

def calculate_depth(f, B, disparity_val):
    """
    Converts Disparity (pixels) to Depth (meters).
    Formula: Z = (f * B) / d
    """
    if disparity_val > 0:
        return (f * B) / disparity_val
    return 0.0