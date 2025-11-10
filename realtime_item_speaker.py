"""
realtime_item_speaker.py

Usage:
    1) Put your dataset in a folder, e.g.:
         dataset/
           apple/
             img1.jpg
             img2.jpg
           keys/
             k1.jpg
             k2.jpg
    2) Install dependencies:
         pip install opencv-python numpy pyttsx3
    3) Run:
         python realtime_item_speaker.py --dataset ./dataset

Notes:
 - Uses ORB feature matching + homography to localize dataset images in live webcam frames.
 - Speaks detected class names with pyttsx3. Keeps a cooldown to avoid repeated speech.
 - Works best for textured/rigid objects; for people or deformable objects results vary by dataset images.
"""

import cv2
import numpy as np
import os
import time
import argparse
import pyttsx3
from collections import defaultdict

# ---------- Parameters ----------
MIN_MATCH_COUNT = 12        # minimum number of good matches to accept detection
SPEAK_COOLDOWN = 4.0       # seconds before speaking same class again
DRAW_THICKNESS = 3
# -------------------------------

def load_dataset_images(dataset_dir):
    """
    Returns a list of (class_name, image_path).
    """
    items = []
    for class_name in sorted(os.listdir(dataset_dir)):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                items.append((class_name, os.path.join(class_path, fname)))
    return items

def compute_kp_desc(img_path, orb):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read {img_path}")
    kp, des = orb.detectAndCompute(img, None)
    h, w = img.shape[:2]
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    return {'img_path': img_path, 'kp': kp, 'des': des, 'shape': (h,w), 'corners': corners, 'img_gray': img}

def speak_text(engine, text):
    engine.say(text)
    engine.runAndWait()

def main(dataset_dir, camera_id=0, matcher_crosscheck=True):
    # Initialize ORB and BFMatcher
    orb = cv2.ORB_create(nfeatures=1500)
    # Use Hamming since ORB binary descriptors
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    print("Loading dataset images and extracting features...")
    items = load_dataset_images(dataset_dir)
    if not items:
        print("No images found in dataset. Ensure dataset/<class_name>/*.jpg")
        return

    # precompute keypoints and descriptors for every dataset image
    dataset_entries = []
    for class_name, img_path in items:
        try:
            entry = compute_kp_desc(img_path, orb)
            entry['class_name'] = class_name
            dataset_entries.append(entry)
        except Exception as e:
            print(f"Skipped {img_path}: {e}")

    print(f"Loaded {len(dataset_entries)} dataset images for {len(set([e['class_name'] for e in dataset_entries]))} classes.")

    # init text-to-speech engine
    tts = pyttsx3.init()
    # optional: adjust voice rate or volume:
    rate = tts.getProperty('rate')
    tts.setProperty('rate', max(130, rate-20))

    # Keep cooldown timestamps per class to avoid repeating speech
    last_spoken = defaultdict(lambda: 0.0)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Could not open webcam. Exiting.")
        return

    print("Starting webcam. Press 'q' to quit.")
    last_frame_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed reading frame from camera.")
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # detect keypoints & descriptors in frame
        kp_frame, des_frame = orb.detectAndCompute(frame_gray, None)
        display_frame = frame.copy()
        best_detection = None  # store best match info

        if des_frame is None or len(kp_frame) < 10:
            # not enough features in frame: just show frame
            cv2.putText(display_frame, "No features detected in frame", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        else:
            # For each dataset image, try matching to frame
            for entry in dataset_entries:
                des = entry['des']
                if des is None:
                    continue
                # knnMatch
                matches = bf.knnMatch(des, des_frame, k=2)
                # ratio test (Lowe's)
                good = []
                for m_n in matches:
                    if len(m_n) != 2:
                        continue
                    m, n = m_n
                    if m.distance < 0.75 * n.distance:
                        good.append(m)
                if len(good) >= MIN_MATCH_COUNT:
                    # prepare points for homography
                    src_pts = np.float32([entry['kp'][m.queryIdx].pt for m in good]).reshape(-1,1,2)
                    dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)
                    # compute homography
                    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    if H is not None:
                        matches_mask = mask.ravel().tolist()
                        inliers = int(np.sum(matches_mask))
                        # score by number of inliers normalized by dataset image area
                        score = inliers
                        # If good, transform corners to frame to get polygon
                        if score >= MIN_MATCH_COUNT:
                            corners_trans = cv2.perspectiveTransform(entry['corners'], H)
                            # compute bounding rect area to filter spurious tiny matches
                            xs = corners_trans[:,0,0]
                            ys = corners_trans[:,0,1]
                            minx, maxx = xs.min(), xs.max()
                            miny, maxy = ys.min(), ys.max()
                            w = maxx - minx
                            h = maxy - miny
                            area = w*h
                            frame_area = frame.shape[0]*frame.shape[1]
                            # ignore extremely tiny detections
                            if area < 0.0005 * frame_area:
                                continue
                            # Keep best detection per highest score
                            if (best_detection is None) or (score > best_detection['score']):
                                best_detection = {
                                    'class_name': entry['class_name'],
                                    'img_path': entry['img_path'],
                                    'score': score,
                                    'corners': corners_trans,
                                    'inliers': inliers
                                }

            # if best detection found, draw polygon and label and speak
            if best_detection is not None:
                corners = np.int32(best_detection['corners'])
                cv2.polylines(display_frame, [corners], isClosed=True, color=(0,255,0), thickness=DRAW_THICKNESS)
                # label at top-left corner
                x0, y0 = corners[0,0]
                label = f"{best_detection['class_name']} ({best_detection['score']})"
                cv2.putText(display_frame, label, (x0, max(20, y0-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

                # speak if cooldown passed
                now = time.time()
                cls = best_detection['class_name']
                if now - last_spoken[cls] > SPEAK_COOLDOWN:
                    # speak asynchronously by launching a small thread? pyttsx3 blocks runAndWait,
                    # but okay to block briefly; to avoid frame freezes, we launch a background thread.
                    import threading
                    threading.Thread(target=speak_text, args=(tts, cls), daemon=True).start()
                    last_spoken[cls] = now

            else:
                cv2.putText(display_frame, "No known item detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        # show the frame
        cv2.imshow("Item Detector (press q to quit)", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time item detector + speaker (dataset-driven).")
    parser.add_argument("--dataset", "-d", type=str, required=True, help="Path to dataset folder containing subfolders per class.")
    parser.add_argument("--camera", "-c", type=int, default=0, help="Camera device id (default 0).")
    args = parser.parse_args()
    main(args.dataset, camera_id=args.camera)
