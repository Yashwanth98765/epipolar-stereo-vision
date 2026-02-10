#this code captures stereo images from two IP cameras at regular intervals for camera calibration purposes.
import cv2
import os
import time
from threading import Thread

# --- CONFIG ---capture.py
URL_LEFT  = "http://192.168.0.6:81/stream"
URL_RIGHT = "http://192.168.0.5:81/stream"


# Auto-Capture Settings
MAX_IMAGES = 30      # Stop after this many images
INTERVAL = 3         # Seconds between captures

# Setup Folders
if not os.path.exists("calibration_images"):
    os.makedirs("calibration_images/left")
    os.makedirs("calibration_images/right")

# Threaded Stream Class
class VideoStream:
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)
        if self.stream.isOpened():
            (self.grabbed, self.frame) = self.stream.read()
        else:
            self.grabbed = False
        self.stopped = False

    def start(self):
        Thread(target=self.update, args=()).start()
        return self

    def update(self):
        while True:
            if self.stopped: return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# Start Streams
print("Connecting to cameras...")
cam_left = VideoStream(URL_LEFT).start()
cam_right = VideoStream(URL_RIGHT).start()
time.sleep(2.0) # Warmup

count = 1
last_capture_time = time.time()

print(f"Auto-capturing {MAX_IMAGES} images every {INTERVAL} seconds.")
print("Press 'q' to quit early.")

while True:
    frame_l = cam_left.read()
    frame_r = cam_right.read()

    if frame_l is not None and frame_r is not None:
        # --- LOGIC FOR AUTO CAPTURE ---
        
        # Calculate time remaining
        current_time = time.time()
        elapsed = current_time - last_capture_time
        remaining = INTERVAL - elapsed

        # 1. Draw status text on the screen (so you know when to move)
        # Create copies for display so we don't draw text on the saved file
        display_l = frame_l.copy()
        
        # 1. Draw status text on the DISPLAY COPY
        if count <= MAX_IMAGES:
            display_text = f"Img {count}/{MAX_IMAGES} in: {int(remaining)+1}s"
            color = (0, 255, 0) # Green
            
            if remaining < 1.0:
                color = (0, 0, 255) 
                
            cv2.putText(display_l, display_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            cv2.putText(display_l, "DONE! Press Q", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # 2. Check if time is up
        if remaining <= 0 and count <= MAX_IMAGES:
            # Save the ORIGINAL frames (Clean, no text)
            # Make sure to create the subfolders if they don't exist, though your top code handles that.
            cv2.imwrite(f"calibration_images/left/L{count}.png", frame_l)
            cv2.imwrite(f"calibration_images/right/R{count}.png", frame_r)
            print(f"Saved pair {count}/{MAX_IMAGES}")
            
            count += 1
            last_capture_time = time.time()

        # Display the labeled versions
        cv2.imshow("Left", display_l)
        cv2.imshow("Right", frame_r)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

cam_left.stop()
cam_right.stop()
cv2.destroyAllWindows()