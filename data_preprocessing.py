"""
# This Script converts data of nodes and their angles form images to a csv file
# Dataset 1 [https://universe.roboflow.com/kattal/exam-cheating/dataset/2](https://universe.roboflow.com/kattal/exam-cheating/dataset/2)

import os
import cv2
import math
import numpy as np
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm

print("Loading YOLOv11 Pose Model...")
model = YOLO('yolo11n-pose.pt')

# Paths
IMAGES_DIR = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating detector.v3i.yolov11\train\images" 
LABELS_DIR = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating detector.v3i.yolov11\train\labels"
OUTPUT_CSV = "final_cheating_dataset_1.csv"

def calculate_overlap_percentage(pose_box, gt_box): #Finds overlap berteen ground truth bounding box and bounding boxes founded by model
    xA = max(pose_box[0], gt_box[0])
    yA = max(pose_box[1], gt_box[1])
    xB = min(pose_box[2], gt_box[2])
    yB = min(pose_box[3], gt_box[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    gtArea = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])

    if gtArea == 0: return 0.0
    return interArea / float(gtArea)

def calculate_angle(a, b, c):   # Finds Angles
    ba = [a[0] - b[0], a[1] - b[1]]
    bc = [c[0] - b[0], c[1] - b[1]]
    angle_a = math.atan2(ba[1], ba[0])
    angle_c = math.atan2(bc[1], bc[0])
    angle_deg = math.degrees(angle_c - angle_a)
    angle_deg = abs(angle_deg)
    if angle_deg > 180:
        angle_deg = 360 - angle_deg
    return angle_deg

dataset_rows = []
all_images = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.jpg')]

if not all_images:
    print(f"Error: No .jpg images found in {IMAGES_DIR}")
    exit()

print(f"Starting bulk extraction on {len(all_images)} images...")

for img_idx, filename in enumerate(tqdm(all_images, desc="Processing images")):
        
    img_path = os.path.join(IMAGES_DIR, filename)
    label_path = os.path.join(LABELS_DIR, filename.replace('.jpg', '.txt'))
    
    img = cv2.imread(img_path)
    if img is None:
        continue
    img_h, img_w = img.shape[:2]
    
    # Read Ground Truth
    gt_boxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            class_id = int(parts[0])
            
            # Ignore class 0 (Handphone)
            if class_id == 0:  
                continue
                
            # Map Binary Labels (1/2 -> Cheating=1, 3 -> Normal=0)
            if class_id in [1, 2]: binary_label = 1
            elif class_id == 3: binary_label = 0
            else: continue
                
            x_center, y_center, w_norm, h_norm = map(float, parts[1:5])
            box_w = int(w_norm * img_w)
            box_h = int(h_norm * img_h)
            box_x1 = int((x_center - w_norm/2) * img_w)
            box_y1 = int((y_center - h_norm/2) * img_h)
            box_x2 = box_x1 + box_w
            box_y2 = box_y1 + box_h
            
            gt_boxes.append({
                "coords": [box_x1, box_y1, box_x2, box_y2],
                "class_id": class_id,
                "binary_label": binary_label
            })
            
    if not gt_boxes:
        continue # Skip image if no valid labels exist
        
    # 2. YOLOv11-Pose Inference
    results = model(img, conf=0.5, verbose=False)

    for result in results:
        if result.boxes is None: continue
            
        for i in range(len(result.boxes)):
            pose_box = result.boxes.xyxy[i].cpu().numpy()
            px1, py1, px2, py2 = map(int, pose_box)
            
            # Calculate overlap
            best_overlap = 0.0
            matched_gt = None
            
            for gt in gt_boxes:
                overlap = calculate_overlap_percentage([px1, py1, px2, py2], gt["coords"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    matched_gt = gt 
                    
            if best_overlap > 0.35 and matched_gt is not None:
                
                row = {
                    "image_name": filename,
                    "original_class": matched_gt["class_id"],
                    "binary_label": matched_gt["binary_label"],
                    "overlap_score": round(best_overlap, 3)
                }
                
                pw = px2 - px1
                ph = py2 - py1
                cx = px1 + (pw / 2)
                cy = py1 + (ph / 2)
                
                kpts = result.keypoints.data[i].cpu().numpy()
                
                # Indices 0-10 cover Face, Shoulders, Elbows, and Wrists. 11-16 (Hips, Knees, Ankles) are ignored.
                for j in range(11): 
                    kx, ky, kconf = kpts[j]
                    if kconf > 0.3:
                        norm_x = (kx - cx) / pw
                        norm_y = (ky - cy) / ph
                    else:
                        norm_x, norm_y = np.nan, np.nan # Use Nan for missing values
                        
                    row[f"x_{j}"] = norm_x
                    row[f"y_{j}"] = norm_y
                    row[f"conf_{j}"] = kconf
                    
                # Left Ear[3] -> Nose[0] -> Right Ear[4]
                if row.get("conf_3", 0) > 0.3 and row.get("conf_0", 0) > 0.3 and row.get("conf_4", 0) > 0.3:
                    row["angle_head_yaw"] = calculate_angle((row["x_3"], row["y_3"]), (row["x_0"], row["y_0"]), (row["x_4"], row["y_4"]))
                else:
                    row["angle_head_yaw"] = np.nan
                    
                # L_Shoulder[5] -> L_Elbow[7] -> L_Wrist[9]
                if row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3 and row.get("conf_9", 0) > 0.3:
                    row["angle_left_arm"] = calculate_angle((row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]), (row["x_9"], row["y_9"]))
                else:
                    row["angle_left_arm"] = np.nan
                    
                # R_Shoulder[6] -> R_Elbow[8] -> R_Wrist[10]
                if row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3 and row.get("conf_10", 0) > 0.3:
                    row["angle_right_arm"] = calculate_angle((row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]), (row["x_10"], row["y_10"]))
                else:
                    row["angle_right_arm"] = np.nan

                # Nose[0] -> L_Shoulder[5] -> L_Elbow[7] (Detects leaning left)
                if row.get("conf_0", 0) > 0.3 and row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3:
                    row["angle_left_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]))
                else:
                    row["angle_left_shoulder_drop"] = np.nan

                # Nose[0] -> R_Shoulder[6] -> R_Elbow[8] (Detects leaning right)
                if row.get("conf_0", 0) > 0.3 and row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3:
                    row["angle_right_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]))
                else:
                    row["angle_right_shoulder_drop"] = np.nan
                    
                dataset_rows.append(row)

print("\nFormatting data and saving to CSV...")
df = pd.DataFrame(dataset_rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nExtraction Complete!")
print(f"Saved {len(df)} correctly matched skeleton records to '{OUTPUT_CSV}'.")
print("\nClass Distribution (Binary):")
print(df['binary_label'].value_counts())
print("\nClass Distribution (Original Multiclass):")
print(df['original_class'].value_counts())
"""
#"""
# This Script converts data of nodes and their angles form images to a csv file
# Dataset 2 [https://universe.roboflow.com/kattal/exam-cheating/dataset/2]

import os
import cv2
import math
import numpy as np
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm

print("Loading YOLOv11 Pose Model...")
model = YOLO('yolo11n-pose.pt')

BASE_DIR = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating.v2-examdatasetv2.yolov11"  #Dataset 2


SPLITS = ["train", "valid", "test"] # Taking images form all 3

OUTPUT_CSV = "final_cheating_dataset_2.csv"

def calculate_overlap_percentage(pose_box, gt_box): #Finds overlap berteen ground truth bounding box and bounding boxes founded by model
    xA = max(pose_box[0], gt_box[0])
    yA = max(pose_box[1], gt_box[1])
    xB = min(pose_box[2], gt_box[2])
    yB = min(pose_box[3], gt_box[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    gtArea = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])

    if gtArea == 0: return 0.0
    return interArea / float(gtArea)

def calculate_angle(a, b, c):   # Finds Angles
    ba = [a[0] - b[0], a[1] - b[1]]
    bc = [c[0] - b[0], c[1] - b[1]]
    angle_a = math.atan2(ba[1], ba[0])
    angle_c = math.atan2(bc[1], bc[0])
    angle_deg = math.degrees(angle_c - angle_a)
    angle_deg = abs(angle_deg)
    if angle_deg > 180:
        angle_deg = 360 - angle_deg
    return angle_deg

dataset_rows = []

for split_name in SPLITS:
    images_dir = os.path.join(BASE_DIR, split_name, "images")
    labels_dir = os.path.join(BASE_DIR, split_name, "labels")

    all_images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not all_images:
        continue
        
    print(f"\nStarting extraction on {len(all_images)} images in the {split_name} set...")

    for img_idx, filename in enumerate(tqdm(all_images, desc=f"Processing {split_name}")):
            
        img_path = os.path.join(images_dir, filename)
        label_filename = os.path.splitext(filename)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_filename)
        
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        
        # Read Ground Truth
        gt_boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                class_id = int(parts[0])
                
                # Ignore class 0 ('person')
                if class_id == 0:  
                    continue
                    
                # Map Binary Labels 
                if class_id == 1: 
                    binary_label = 1 # 'students_cheating'
                elif class_id == 2: 
                    binary_label = 0 # 'students_not_cheating'
                else: 
                    continue
                    
                x_center, y_center, w_norm, h_norm = map(float, parts[1:5])
                box_w = int(w_norm * img_w)
                box_h = int(h_norm * img_h)
                box_x1 = int((x_center - w_norm/2) * img_w)
                box_y1 = int((y_center - h_norm/2) * img_h)
                box_x2 = box_x1 + box_w
                box_y2 = box_y1 + box_h
                
                gt_boxes.append({
                    "coords": [box_x1, box_y1, box_x2, box_y2],
                    "class_id": class_id,
                    "binary_label": binary_label
                })
                
        if not gt_boxes:
            continue # Skip image if no valid labels exist
            
        # 2. YOLOv11-Pose Inference
        results = model(img, conf=0.5, verbose=False)

        for result in results:
            if result.boxes is None: continue
                
            for i in range(len(result.boxes)):
                pose_box = result.boxes.xyxy[i].cpu().numpy()
                px1, py1, px2, py2 = map(int, pose_box)
                
                # Calculate overlap
                best_overlap = 0.0
                matched_gt = None
                
                for gt in gt_boxes:
                    overlap = calculate_overlap_percentage([px1, py1, px2, py2], gt["coords"])
                    if overlap > best_overlap:
                        best_overlap = overlap
                        matched_gt = gt 
                        
                if best_overlap > 0.35 and matched_gt is not None:
                    
                    row = {
                        "image_name": filename,
                        "original_class": matched_gt["class_id"],
                        "binary_label": matched_gt["binary_label"],
                        "overlap_score": round(best_overlap, 3),
                    }
                    
                    pw = px2 - px1
                    ph = py2 - py1
                    
                    # Prevent division by zero error
                    if pw == 0 or ph == 0:
                        continue
                        
                    cx = px1 + (pw / 2)
                    cy = py1 + (ph / 2)
                    
                    kpts = result.keypoints.data[i].cpu().numpy()

                    # Indices 0-10 cover Face, Shoulders, Elbows, and Wrists. 11-16 (Hips, Knees, Ankles) are ignored.
                    for j in range(11): 
                        kx, ky, kconf = kpts[j]
                        if kconf > 0.3:
                            norm_x = (kx - cx) / pw
                            norm_y = (ky - cy) / ph
                        else:
                            norm_x, norm_y = np.nan, np.nan # Use Nan for missing values
                            
                        row[f"x_{j}"] = norm_x
                        row[f"y_{j}"] = norm_y
                        row[f"conf_{j}"] = kconf
                        
                    # Left Ear[3] -> Nose[0] -> Right Ear[4]
                    if row.get("conf_3", 0) > 0.3 and row.get("conf_0", 0) > 0.3 and row.get("conf_4", 0) > 0.3:
                        row["angle_head_yaw"] = calculate_angle((row["x_3"], row["y_3"]), (row["x_0"], row["y_0"]), (row["x_4"], row["y_4"]))
                    else:
                        row["angle_head_yaw"] = np.nan
                        
                    # L_Shoulder[5] -> L_Elbow[7] -> L_Wrist[9]
                    if row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3 and row.get("conf_9", 0) > 0.3:
                        row["angle_left_arm"] = calculate_angle((row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]), (row["x_9"], row["y_9"]))
                    else:
                        row["angle_left_arm"] = np.nan
                        
                    # R_Shoulder[6] -> R_Elbow[8] -> R_Wrist[10]
                    if row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3 and row.get("conf_10", 0) > 0.3:
                        row["angle_right_arm"] = calculate_angle((row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]), (row["x_10"], row["y_10"]))
                    else:
                        row["angle_right_arm"] = np.nan

                    # Nose[0] -> L_Shoulder[5] -> L_Elbow[7] (Detects leaning left)
                    if row.get("conf_0", 0) > 0.3 and row.get("conf_5", 0) > 0.3 and row.get("conf_7", 0) > 0.3:
                        row["angle_left_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_5"], row["y_5"]), (row["x_7"], row["y_7"]))
                    else:
                        row["angle_left_shoulder_drop"] = np.nan

                    # Nose[0] -> R_Shoulder[6] -> R_Elbow[8] (Detects leaning right)
                    if row.get("conf_0", 0) > 0.3 and row.get("conf_6", 0) > 0.3 and row.get("conf_8", 0) > 0.3:
                        row["angle_right_shoulder_drop"] = calculate_angle((row["x_0"], row["y_0"]), (row["x_6"], row["y_6"]), (row["x_8"], row["y_8"]))
                    else:
                        row["angle_right_shoulder_drop"] = np.nan
                        
                    dataset_rows.append(row)

print("\nFormatting data and saving to CSV...")
df = pd.DataFrame(dataset_rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nExtraction Complete!")
print(f"Saved {len(df)} correctly matched skeleton records to '{OUTPUT_CSV}'.")
print("\nClass Distribution (Binary):")
print(df['binary_label'].value_counts())
print("\nClass Distribution (Original Multiclass):")
print(df['original_class'].value_counts())
#"""
"""
# Concatate scripts 1&2
import pandas as pd

# Load both datasets
df1 = pd.read_csv("final_cheating_dataset_1.csv")
df2 = pd.read_csv("final_cheating_dataset_2.csv")

# Combine them on top of each other
combined_df = pd.concat([df1, df2], ignore_index=True)

# Save the master dataset!
combined_df.to_csv("final_cheating_dataset_1&2.csv", index=False)
"""