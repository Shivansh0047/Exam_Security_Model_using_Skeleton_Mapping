import cv2
import math
import numpy as np
import pandas as pd
import xgboost as xgb
from ultralytics import YOLO

def calculate_angle(a, b, c): 
    ba = [a[0] - b[0], a[1] - b[1]]
    bc = [c[0] - b[0], c[1] - b[1]]
    angle_a = math.atan2(ba[1], ba[0])
    angle_c = math.atan2(bc[1], bc[0])
    angle_deg = math.degrees(angle_c - angle_a)
    angle_deg = abs(angle_deg)
    if angle_deg > 180:
        angle_deg = 360 - angle_deg
    return angle_deg

print("Loading Models...")
yolo_model = YOLO('yolo11n-pose.pt')
xgb_model = xgb.XGBClassifier()
xgb_model.load_model("xgboost_cheating_model.json")

# Path to your MP4 test video here
VIDEO_PATH = r"C:\Users\imshi\Downloads\video.mp4" 

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error: Could not open video file at {VIDEO_PATH}")
    exit()

consecutive_cheating_frames = 0
FRAMES_TO_TRIGGER = 5

while True:
    ret, img = cap.read()
    
    if not ret: 
        print("Video playback finished.")
        break
        
    img_h, img_w = img.shape[:2]

    results = yolo_model(img, conf=0.6, iou=0.4, verbose=False)

    for result in results:
        if result.boxes is None or len(result.boxes) == 0:
            consecutive_cheating_frames = 0
            continue

        for i in range(len(result.boxes)):
            pose_box = result.boxes.xyxy[i].cpu().numpy()
            px1, py1, px2, py2 = map(int, pose_box)
            
            pw, ph = px2 - px1, py2 - py1
            if pw == 0 or ph == 0: continue
            cx, cy = px1 + (pw / 2), py1 + (ph / 2)

            kpts = result.keypoints.data[i].cpu().numpy()
            row = {}
            
            MIN_KPT_CONF = 0.5 
            
            # Range(17) to range(11) to drop lower body
            for j in range(11):
                kx, ky, kconf = kpts[j]
                if kconf > MIN_KPT_CONF:
                    norm_x = (kx - cx) / pw
                    norm_y = (ky - cy) / ph
                else:
                    norm_x, norm_y = np.nan, np.nan

                row[f"x_{j}"] = norm_x
                row[f"y_{j}"] = norm_y
                row[f"conf_{j}"] = kconf
                
            if row.get("conf_3", 0) > MIN_KPT_CONF and row.get("conf_0", 0) > MIN_KPT_CONF and row.get("conf_4", 0) > MIN_KPT_CONF:
                row["angle_head_yaw"] = calculate_angle((row["x_3"], row["y_3"]), (row["x_0"], row["y_0"]), (row["x_4"], row["y_4"]))
            else: row["angle_head_yaw"] = np.nan
                
            if row.get("conf_5", 0) > MIN_KPT_CONF and row.get("conf_7", 0) > MIN_KPT_CONF and row.get("conf_9", 0) > MIN_KPT_CONF:
                row["angle_left_arm"] = calculate_angle((row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]), (row["x_9"], row["y_9"]))
            else: row["angle_left_arm"] = np.nan
                
            if row.get("conf_6", 0) > MIN_KPT_CONF and row.get("conf_8", 0) > MIN_KPT_CONF and row.get("conf_10", 0) > MIN_KPT_CONF:
                row["angle_right_arm"] = calculate_angle((row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]), (row["x_10"], row["y_10"]))
            else: row["angle_right_arm"] = np.nan

            if row.get("conf_0", 0) > MIN_KPT_CONF and row.get("conf_5", 0) > MIN_KPT_CONF and row.get("conf_7", 0) > MIN_KPT_CONF:
                row["angle_left_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]))
            else:
                row["angle_left_shoulder_drop"] = np.nan

            if row.get("conf_0", 0) > MIN_KPT_CONF and row.get("conf_6", 0) > MIN_KPT_CONF and row.get("conf_8", 0) > MIN_KPT_CONF:
                row["angle_right_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]))
            else:
                row["angle_right_shoulder_drop"] = np.nan


            df_features = pd.DataFrame([row]) 
            cheating_prob = xgb_model.predict_proba(df_features)[0][1] 
            
            if cheating_prob > 0.60:
                consecutive_cheating_frames += 1
            else:
                consecutive_cheating_frames = 0
                
            if consecutive_cheating_frames >= FRAMES_TO_TRIGGER:
                box_color = (255, 0, 0) # BLUE
                label_text = f"CHEATING ({cheating_prob*100:.0f}%)"
            else:
                box_color = (0, 255, 255) # yellow
                label_text = f"Normal ({cheating_prob*100:.0f}%)"

            # Draw Output
            cv2.rectangle(img, (px1, py1), (px2, py2), box_color, 2)
            (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (px1, py1 - text_h - 10), (px1 + text_w + 10, py1), box_color, -1)
            cv2.putText(img, label_text, (px1 + 5, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            for j in range(11):
                kx, ky, kconf = kpts[j]
                if kconf > MIN_KPT_CONF:
                    cv2.circle(img, (int(kx), int(ky)), 4, (0, 255, 255), -1)

    max_height = 800
    if img_h > max_height:
        scale = max_height / img_h
        img = cv2.resize(img, (int(img_w * scale), int(img_h * scale)))

    cv2.imshow("Exam Security - Video Feed", img)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()