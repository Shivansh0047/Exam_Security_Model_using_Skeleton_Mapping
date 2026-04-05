"""
#Dry run yolov11 posture detection model

import cv2
from ultralytics import YOLO
import time

model = YOLO('yolo11n-pose.pt') # Load model

cap = cv2.VideoCapture(0) # 0 means devide camera
print("Webcam opened. Press 'q' to quit.")
prev_time = 0

while True:
    success, frame = cap.read() # Read imput
    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    results = model(frame, verbose=False) # Run model
    annotated_frame = results[0].plot() # PLoting
    cv2.putText(
        img=annotated_frame, 
        text=f"FPS: {int(fps)}", 
        org=(20, 50), 
        fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
        fontScale=1, 
        color=(0, 255, 0), 
        thickness=2
    )

    cv2.imshow("YOLOv11 Pose Estimation Dry Run", annotated_frame) # Display live video
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""


"""
# Check how model works on dataset images
import cv2
from ultralytics import YOLO
model = YOLO('yolo11n-pose.pt')

test_image_path = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating detector.v3i.yolov11\train\images\IMG_6431_jpg.rf.73e42a18671ae3d79a7fa35b845ed498.jpg" # Image path

results = model(test_image_path, conf=0.5) #infrence

for result in results:
    if result.keypoints is None or result.boxes is None:
        print("No people or keypoints found in this image.")
        continue
        
    print(f"Found {len(result.boxes)} person(s) in the image.\n")
    for i in range(len(result.boxes)):
        print(f"--- Person {i+1} ---")
        
        
        kpts = result.keypoints.data[i].cpu().numpy() # 17 keypoints [x, y, confidence]
        
        for j, (x, y, conf) in enumerate(kpts):
            # If the node is hidden or low confidence, we mark it as 0
            if conf > 0.3:
                print(f"Node {j:02d}: x={x:.1f}, y={y:.1f} | Conf={conf:.2f} (Visible)")
            else:
                print(f"Node {j:02d}: x=0.0, y=0.0 | Conf={conf:.2f} (Hidden/Not Visible)")

    annotated_img = result.plot() # Display the Visual Output

    height, width = annotated_img.shape[:2]
    max_height = 800
    if height > max_height:
        scale = max_height / height
        annotated_img = cv2.resize(annotated_img, (int(width * scale), int(height * scale)))
    
    cv2.imshow(f"YOLOv11 Pose Test - {test_image_path.split(chr(92))[-1]}", annotated_img)

cv2.waitKey(0) # Wait for you to press any key before closing the image window
cv2.destroyAllWindows()
"""

#"""
# Check if our bounding box separation technique works or not (checking is vibe coaded)
import os
import cv2
import random
import numpy as np
from ultralytics import YOLO


model = YOLO('yolo11n-pose.pt')

#Paths
IMAGES_DIR = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating detector.v3i.yolov11\train\images" 
LABELS_DIR = r"D:\Coding\AL_ML\Exam_security_system\datasets\exam cheating detector.v3i.yolov11\train\labels"

CLASS_NAMES = {
    1: "Cheating (Giving)",
    2: "Cheating (Looking)",
    3: "Normal"
}

# --- Helper Function ---
def calculate_overlap_percentage(pose_box, gt_box):
    """Calculates what percentage of the GT box is inside the Pose box."""
    xA = max(pose_box[0], gt_box[0])
    yA = max(pose_box[1], gt_box[1])
    xB = min(pose_box[2], gt_box[2])
    yB = min(pose_box[3], gt_box[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    gtArea = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])

    if gtArea == 0: return 0.0
    return interArea / float(gtArea)

# --- Random Image Selection ---
all_images = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.jpg')]

if not all_images:
    print(f"Error: No .jpg images found in {IMAGES_DIR}")
    exit()

random_filename = random.choice(all_images)
test_image_path = os.path.join(IMAGES_DIR, random_filename) #Put the direct path for checking specific image
test_label_path = os.path.join(LABELS_DIR, random_filename.replace('.jpg', '.txt'))

print(f"Testing random image: {random_filename}")

img = cv2.imread(test_image_path)
if img is None:
    print("Error: Could not load image.")
    exit()

img_h, img_w = img.shape[:2]

# 1. Read Ground Truth Labels
gt_boxes = []
if os.path.exists(test_label_path):
    with open(test_label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5: continue
        
        class_id = int(parts[0])
        
        # Ignore class 0 (Handphone)
        if class_id == 0:  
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
            "class_id": class_id
        })
        
        # GT Boxes
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 0), 2)
        class_name = CLASS_NAMES.get(class_id, f"ID {class_id}")
        cv2.putText(img, f"GT: {class_name}", (box_x1, box_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# YOLOv11-Pose Inference
results = model(img, conf=0.5, verbose=False)

for result in results:
    if result.boxes is None: continue
    print(result)
    for i in range(len(result.boxes)):
        pose_box = result.boxes.xyxy[i].cpu().numpy()
        px1, py1, px2, py2 = map(int, pose_box)
        
        # Calculate overlap against all GT boxes
        best_overlap = 0.0
        matched_class_id = -1
        
        for gt in gt_boxes:
            overlap = calculate_overlap_percentage([px1, py1, px2, py2], gt["coords"])
            if overlap > best_overlap:
                best_overlap = overlap
                matched_class_id = gt["class_id"] # Capture the class ID of the matched box
                
        if best_overlap > 0.35:
            # Pose Box
            cv2.rectangle(img, (px1, py1), (px2, py2), (255, 0, 0), 2)
            
            # Print the Class Name and Overlap % on the Skeleton Box
            matched_class_name = CLASS_NAMES.get(matched_class_id, f"ID {matched_class_id}")
            label_text = f"Matched: {matched_class_name} ({best_overlap*100:.0f}%)"
            
            # Print this text slightly lower so it doesn't overlap the GT text
            cv2.putText(img, label_text, (px1, py2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Draw the Skeleton for the matched student
            kpts = result.keypoints.data[i].cpu().numpy()
            for j, (kx, ky, kconf) in enumerate(kpts):
                if kconf > 0.3:
                    cv2.circle(img, (int(kx), int(ky)), 4, (0, 255, 255), -1)
        else:
            # UNMATCHED: Draw Pose Box in RED
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)
            
            # Print why it was ignored (overlap too low)
            label_text = f"Ignored (Overlap: {best_overlap*100:.0f}%)"
            cv2.putText(img, label_text, (px1, py2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


# 4. Display the result
max_height = 800
if img_h > max_height:
    scale = max_height / img_h
    img = cv2.resize(img, (int(img_w * scale), int(img_h * scale)))

cv2.imshow(f"GT Overlap Test - {random_filename}", img)
print("Press any key on the image window to close it.")
cv2.waitKey(0)
cv2.destroyAllWindows()
#"""