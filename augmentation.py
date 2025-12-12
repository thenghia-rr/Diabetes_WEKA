import pandas as pd
import numpy as np

# Kỹ thuật Noise Injection (thêm nhiễu)
INPUT_FILE = 'data/diabetes.csv'
OUTPUT_FILE = 'data/diabetes_1M_augmented.csv'
TARGET_ROWS = 1000000  # Mục tiêu 1 triệu dòng

print(f"Đang đọc dữ liệu từ {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
original_count = len(df)
print(f"Dữ liệu gốc: {original_count} dòng.")

# Tính toán số lần cần nhân bản
n_copies = int(np.ceil(TARGET_ROWS / original_count))

augmented_dfs = [df] # Giữ lại bản gốc

print(f"Bắt đầu sinh dữ liệu giả lập (nhân bản {n_copies} lần và thêm nhiễu)...")

for i in range(n_copies):
    # Tạo bản sao
    new_df = df.copy()
    
    # --- KỸ THUẬT: NOISE INJECTION (THÊM NHIỄU) ---
    # Chỉ thêm nhiễu vào các cột số thực/liên tục để dữ liệu hợp lý
    
    # 1. BMI: Thêm nhiễu Gaussian (trung bình 0, độ lệch 0.5)
    # Ví dụ: BMI 30.0 -> 30.4 hoặc 29.6
    noise_bmi = np.random.normal(0, 0.5, size=len(new_df))
    new_df['BMI'] = new_df['BMI'] + noise_bmi
    
    # 2. MentHlth & PhysHlth (Số ngày 0-30): Thêm nhiễu nhỏ và làm tròn
    noise_days = np.random.normal(0, 1.0, size=len(new_df))
    new_df['MentHlth'] = (new_df['MentHlth'] + noise_days).clip(0, 30).round()
    new_df['PhysHlth'] = (new_df['PhysHlth'] + noise_days).clip(0, 30).round()
    
    # 3. Các cột phân loại (Sex, HighBP, Age, Income...): 
    # Giữ nguyên hoặc Resample (đảo vị trí ngẫu nhiên nếu cần)
    # Ở đây ta giữ nguyên logic phân loại để tránh tạo ra người "Income=100" (vô lý)
    
    augmented_dfs.append(new_df)

# Gộp tất cả lại
df_final = pd.concat(augmented_dfs, ignore_index=True)

# Cắt đúng số lượng mong muốn (ví dụ đúng 1 triệu dòng)
df_final = df_final.iloc[:TARGET_ROWS]

# Lưu file
print(f"Đang lưu file {OUTPUT_FILE}...")
df_final.to_csv(OUTPUT_FILE, index=False)

print(f"--- HOÀN TẤT ---")
print(f"File mới: {OUTPUT_FILE}")
print(f"Kích thước mới: {len(df_final)} dòng.")
print("Lưu ý: Hãy dùng file này chạy lại Bước 2 (Pre-process) để làm sạch và SMOTE tiếp.")