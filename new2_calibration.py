
import cv2
import numpy as np
import glob

# ================= CONFIGURATION =================
CHECKERBOARD = (8, 5) 
SQUARE_SIZE = 0.022
LEFT_PATH = 'calibration_images/left/*.png'
RIGHT_PATH = 'calibration_images/right/*.png'
OUTPUT_FILE = "stereo1_maps.npz" # We will save as NPZ

# ================= MAIN SCRIPT =================
def calibrate_and_save():
    # Setup object points
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE

    objpoints = [] 
    imgpointsL = [] 
    imgpointsR = [] 

    images_left = sorted(glob.glob(LEFT_PATH))
    images_right = sorted(glob.glob(RIGHT_PATH))

    print(f"Found {len(images_left)} pairs. Detecting corners...")
    
    img_shape = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for imgL_path, imgR_path in zip(images_left, images_right):
        imgL = cv2.imread(imgL_path)
        imgR = cv2.imread(imgR_path)

        if img_shape is None:
            img_shape = imgL.shape[:2][::-1]

        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
        retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

        if retL and retR:
            cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
            cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpointsL.append(cornersL)
            imgpointsR.append(cornersR)

    print(f"Calibration starting with {len(objpoints)} valid pairs...")

    # 1. Individual Calibration
    retL, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgpointsL, img_shape, None, None)
    retR, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgpointsR, img_shape, None, None)

    # 2. Stereo Calibration
    flags = cv2.CALIB_FIX_INTRINSIC
    criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    
    retStereo, newMtxL, distL, newMtxR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpointsL, imgpointsR, mtxL, distL, mtxR, distR, img_shape,
        criteria=criteria_stereo, flags=flags)

    print(f"Stereo Reprojection Error: {retStereo:.4f}")

    # 3. Rectification
    # alpha=0: Crop the image (remove black borders), zoom in slightly
    # alpha=1: Keep all pixels (black borders visible), safer for debugging
    rectify_scale = 1 
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        newMtxL, distL, newMtxR, distR, img_shape, R, T, alpha=rectify_scale)

    # 4. Compute Maps (The most important part!)
    stereoMapL = cv2.initUndistortRectifyMap(newMtxL, distL, R1, P1, img_shape, cv2.CV_16SC2)
    stereoMapR = cv2.initUndistortRectifyMap(newMtxR, distR, R2, P2, img_shape, cv2.CV_16SC2)

    # 5. Visual Check
    # 
    # This check is crucial. If the lines in the saved image aren't straight, don't proceed.
    imgL = cv2.imread(images_left[0])
    imgR = cv2.imread(images_right[0])
    rectL = cv2.remap(imgL, stereoMapL[0], stereoMapL[1], cv2.INTER_LINEAR)
    rectR = cv2.remap(imgR, stereoMapR[0], stereoMapR[1], cv2.INTER_LINEAR)
    
    combined = np.hstack((rectL, rectR))
    for i in range(0, combined.shape[0], 30):
        cv2.line(combined, (0, i), (combined.shape[1], i), (0, 255, 0), 1)
        
    cv2.imwrite("rectified2_check4.jpg", combined)
    print("Check 'rectified2_check4.jpg' - Lines must be horizontal across both images!")

    # 6. Save as NPZ (Much better than XML for maps)
    print("Saving parameters to stereo4_maps.npz...")
    np.savez(OUTPUT_FILE, 
             stereoMapL_x=stereoMapL[0], stereoMapL_y=stereoMapL[1],
             stereoMapR_x=stereoMapR[0], stereoMapR_y=stereoMapR[1],
             Q=Q) # We save Q so you can calculate distance!
    print("Done.")

if __name__ == "__main__":
    calibrate_and_save()