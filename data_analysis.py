import pandas as pd

df = pd.read_csv("final_cheating_dataset_1&2.csv")

print(f"Total dataset size: {len(df)} rows.")

# 1. Check the Class Imbalance
print("\n--- CLASS DISTRIBUTION ---")
class_counts = df['binary_label'].value_counts()
print(class_counts)

total_rows = len(df)
cheating_pct = (class_counts.get(1, 0) / total_rows) * 100
normal_pct = (class_counts.get(0, 0) / total_rows) * 100

print(f"\nCheating (1): {cheating_pct:.1f}%")
print(f"Normal (0): {normal_pct:.1f}%")

if cheating_pct < 25.0:
    print("\nWARNING: SEVERE CLASS IMBALANCE DETECTED!")
    scale_weight = class_counts.get(0, 0) / class_counts.get(1, 1)
    print(f"You MUST use this parameter during XGBoost training: scale_pos_weight={scale_weight:.2f}")
elif cheating_pct > 75.0:
    print("\nWARNING: DATASET IS HEAVILY SKEWED TOWARDS CHEATING!")
else:
    print("\nDataset is relatively balanced. You are good to train!")
    
# Check how sparse the data actually is
print("\n--- MISSING DATA ANALYSIS ---")
missing_angles = df['angle_left_arm'].isna().sum()
print(f"Rows missing Left Arm Angle: {missing_angles} ({(missing_angles/total_rows)*100:.1f}%)")

missing_head = df['angle_head_yaw'].isna().sum()
print(f"Rows missing Head Angle: {missing_head} ({(missing_head/total_rows)*100:.1f}%)")