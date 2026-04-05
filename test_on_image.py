# This code tests the model on a single image

import cv2
import math
import numpy as np
import pandas as pd
import xgboost as xgb
from ultralytics import YOLO

def calculate_angle(a, b, c): # Helper function to find angles
    """Calculates angle between points A, B(vertex), and C."""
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

# Test image path
image = r"C:\Users\imshi\Downloads\download (1).jpg" 

print(f"Running Inference on: {image}")

img = cv2.imread(image)
img_h , img_w = img.shape[:2]

results = yolo_model(img, conf=0.5, verbose=False)

for result in results:
    if result.boxes is None or len(result.boxes) == 0:
        print("No Students detected")
        continue

    # Processing every loop
    for i in range(len(result.boxes)):
        pose_box = result.boxes.xyxy[i].cpu().numpy()
        px1, py1, px2, py2 = map(int, pose_box)
        
        pw = px2 - px1
        ph = py2 - py1
        if pw == 0 or ph == 0: continue
        cx = px1 + (pw / 2)
        cy = py1 + (ph / 2)

        kpts = result.keypoints.data[i].cpu().numpy()
        row = {}
        
        # range(17) to range(11) to drop lower body keypoints
        for j in range(11):
            kx, ky, kconf = kpts[j]
            if kconf > 0.3:
                norm_x = (kx - cx) / pw
                norm_y = (ky - cy) / ph
            else:
                norm_x, norm_y = np.nan, np.nan

            row[f"x_{j}"] = norm_x
            row[f"y_{j}"] = norm_y
            row[f"conf_{j}"] = kconf
            
        # Head Yaw
        if row.get("conf_3", 0) > 0.3 and row.get("conf_0", 0) > 0.3 and row.get("conf_4", 0) > 0.3:
            row["angle_head_yaw"] = calculate_angle((row["x_3"], row["y_3"]), (row["x_0"], row["y_0"]), (row["x_4"], row["y_4"]))
        else:
            row["angle_head_yaw"] = np.nan
            
        # Left Arm
        if row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3 and row.get("conf_9", 0) > 0.3:
            row["angle_left_arm"] = calculate_angle((row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]), (row["x_9"], row["y_9"]))
        else:
            row["angle_left_arm"] = np.nan
            
        # Right Arm
        if row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3 and row.get("conf_10", 0) > 0.3:
            row["angle_right_arm"] = calculate_angle((row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]), (row["x_10"], row["y_10"]))
        else:
            row["angle_right_arm"] = np.nan

        # Left Shoulder Drop Angle
        if row.get("conf_0", 0) > 0.3 and row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3:
            row["angle_left_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]))
        else:
            row["angle_left_shoulder_drop"] = np.nan

        # Right Shoulder Drop Angle
        if row.get("conf_0", 0) > 0.3 and row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3:
            row["angle_right_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]))
        else:
            row["angle_right_shoulder_drop"] = np.nan

        # Run XGBoost
        df_features = pd.DataFrame([row]) #Convert to pandas dataframe
        
        cheating_probability = xgb_model.predict_proba(df_features)[0][1]

        # Set Threshold
        if cheating_probability >= 0.70:
            prediction = 1
        else:
            prediction = 0
            
        if prediction == 1:
            box_color = (0, 0, 255) # RED for Cheating
            label_text = f"CHEATING ({cheating_probability*100:.0f}%)"
        else:
            box_color = (0, 255, 0) # GREEN for Normal
            label_text = f"Normal ({cheating_probability*100:.0f}%)"

        cv2.rectangle(img, (px1, py1), (px2, py2), box_color, 2)
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (px1, py1 - text_h - 10), (px1 + text_w + 10, py1), box_color, -1)
        cv2.putText(img, label_text, (px1 + 5, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # UPDATE: Only draw upper body keypoints
        for j in range(11):
            kx, ky, kconf = kpts[j]
            if kconf > 0.3:
                cv2.circle(img, (int(kx), int(ky)), 4, (0, 255, 255), -1)

max_height = 800
if img_h > max_height:
    scale = max_height / img_h
    img = cv2.resize(img, (int(img_w * scale), int(img_h * scale)))

cv2.imshow("Exam Security - Output", img)
print("Press any key on the image window to close it.")
cv2.waitKey(0)
cv2.destroyAllWindows()