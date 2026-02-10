#this code calibrates a stereo camera setup using checkerboard images and saves the calibration parameters.
import cv2
import numpy as np
import glob
import os
from tqdm import tqdm # pip install tqdm (optional, for progress bar)

# =============================================================
# CONFIGURATION (YOU MUST CHANGE THESE TO MATCH YOUR BOARD)
# =============================================================

# 1. Checkerboard Dimensions (Number of INTERNAL corners, not squares!)
# If your board has 10 squares wide and 7 squares high, this is (9, 6)
CHECKERBOARD = (8, 5) 

# 2. Size of one square side in real-world units (e.g., meters or mm)
# This determines the units of your resulting Translation Vector (T).
# 0.025 = 25mm
SQUARE_SIZE = 0.022 

# 3. Paths to your image folders
LEFT_IMG_DIR = 'Calibration/calibration_images/left/*.png'  # Change extension if needed (.jpg)
RIGHT_IMG_DIR = 'Calibration/calibration_images/right/*.png'
SAVE_FILE = 'stereo2_calibration.npz'

# =============================================================
# MAIN CALIBRATION SCRIPT
# =============================================================

def calibrate_stereo_cameras():
    # Define the object points (3D coordinates of real-world corners)
    # (0,0,0), (1,0,0), (2,0,0) ...., (6,5,0)
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE

    # Arrays to store object points and image points from all the images.
    objpoints = []   # 3d point in real world space
    imgpoints_L = [] # 2d points in image plane (Left)
    imgpoints_R = [] # 2d points in image plane (Right)

    # Get images
    images_left = sorted(glob.glob(LEFT_IMG_DIR))
    images_right = sorted(glob.glob(RIGHT_IMG_DIR))

    if len(images_left) != len(images_right):
        print("Error: Number of left and right images must be equal.")
        return

    print(f"Found {len(images_left)} pairs of images. Starting corner detection...")

    valid_pairs = 0
    img_shape = None

    # Loop through images
    for imgL_path, imgR_path in zip(images_left, images_right):
        imgL = cv2.imread(imgL_path)
        imgR = cv2.imread(imgR_path)
        
        if img_shape is None:
            img_shape = imgL.shape[:2][::-1] # (width, height)

        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        # Find the chess board corners
        retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
        retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

        # If found in BOTH images, add to list
        if retL and retR:
            objpoints.append(objp)

            # Refine corner locations (sub-pixel accuracy)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            
            cornersL_sub = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
            imgpoints_L.append(cornersL_sub)

            cornersR_sub = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
            imgpoints_R.append(cornersR_sub)
            
            valid_pairs += 1
            # Optional: Draw corners to verify
            # cv2.drawChessboardCorners(imgL, CHECKERBOARD, cornersL_sub, retL)
            # cv2.imshow('Calibration', imgL)
            # cv2.waitKey(100)

    cv2.destroyAllWindows()
    print(f"Corner detection complete. Used {valid_pairs} valid pairs out of {len(images_left)}.")

    if valid_pairs < 10:
        print("Warning: Fewer than 10 valid image pairs. Calibration may be inaccurate.")

    # ---------------------------------------------------------
    # Step 1: Calibrate Single Cameras First
    # ---------------------------------------------------------
    # This provides a good initial guess for the stereo optimizer.
    print("Calibrating Left Camera...")
    retL, mtxL, distL, rvecsL, tvecsL = cv2.calibrateCamera(objpoints, imgpoints_L, img_shape, None, None)
    
    print("Calibrating Right Camera...")
    retR, mtxR, distR, rvecsR, tvecsR = cv2.calibrateCamera(objpoints, imgpoints_R, img_shape, None, None)

    # ---------------------------------------------------------
    # Step 2: Stereo Calibration
    # ---------------------------------------------------------
    print("Running Stereo Calibration (this may take a moment)...")
    
    # Fix intrinsics allows us to use the single-camera calibration results 
    # as a fixed starting point, which is often more stable.
    flags = cv2.CALIB_FIX_INTRINSIC
    
    criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    retStereo, new_mtxL, distL, new_mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_L, imgpoints_R,
        mtxL, distL,
        mtxR, distR,
        img_shape,
        criteria=criteria_stereo,
        flags=flags
    )

    print(f"Stereo Calibration RMS Error: {retStereo:.4f}")
    print(f"Baseline (T[0]): {T[0][0]:.4f} units")

    # ---------------------------------------------------------
    # Step 3: Save Results
    # ---------------------------------------------------------
    print(f"Saving calibration data to {SAVE_FILE}...")
    np.savez(
        SAVE_FILE,
        mtx_l=new_mtxL, dist_l=distL,
        mtx_r=new_mtxR, dist_r=distR,
        R=R, T=T,
        E=E, F=F,
        image_shape=img_shape
    )
    print("Done!")

if __name__ == "__main__":
    calibrate_stereo_cameras()