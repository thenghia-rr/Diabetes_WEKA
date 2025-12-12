import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import arff 

# df = pd.read_csv('data/diabetes.csv')
df = pd.read_csv('data/diabetes_1M_augmented.csv')

# --- BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU ---
print("\n--- BƯỚC 2: TIỀN XỬ LÝ ---")

# 1. Chuyển đổi biến mục tiêu thành nhị phân (Binary)
# 0 = Không bệnh
# 1 = Tiền tiểu đường HOẶC Có bệnh (gộp lớp 1 và 2)
print("\nChuyển đổi 'Diabetes_012' thành nhị phân 'Diabetes_Target' (0 vs 1)")
df['Diabetes_Target'] = df['Diabetes_012'].apply(lambda x: 1 if x > 0 else 0)

# Xóa cột cũ
df = df.drop('Diabetes_012', axis=1)

# Kiểm tra lại sự mất cân bằng SAU KHI gộp lớp
print(df['Diabetes_Target'].value_counts(normalize=True) * 100)
# Vẫn mất cân bằng (khoảng 84% lớp 0 và 16% lớp 1), nhưng đã tốt hơn.

# 2. Tách Biến (Features vs Target)
X = df.drop('Diabetes_Target', axis=1) # Tất cả các cột đặc trưng
y = df['Diabetes_Target']               # Cột mục tiêu mới

# 3. Chuẩn hóa các biến số (Feature Scaling)
# Các thuật toán (như Logistic) hoạt động tốt hơn khi dữ liệu được chuẩn hóa.
# Chúng ta chỉ chuẩn hóa các biến số, KHÔNG chuẩn hóa các biến 0/1.
# Dựa trên EDA, các biến số là:
cols_to_scale = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']

print(f"\nChuẩn hóa các cột: {cols_to_scale}")
scaler = StandardScaler()
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

print("Dữ liệu sau khi chuẩn hóa (xem 5 dòng đầu):")
print(X.head())

# 4. Xử lý mất cân bằng dữ liệu (SMOTE)
# SMOTE = Synthetic Minority Over-sampling Technique
# Kỹ thuật này sẽ "tạo" thêm các mẫu dữ liệu giả lập cho lớp thiểu số (lớp 1)
# để tập dữ liệu trở nên cân bằng 50/50.
print("\nÁp dụng SMOTE để cân bằng dữ liệu...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("Hoàn thành SMOTE!")
print(f"Kích thước dữ liệu gốc: {X.shape[0]} dòng")
print(f"Kích thước dữ liệu mới sau SMOTE: {X_resampled.shape[0]} dòng")
print("Phân phối lớp mới (đã cân bằng):")
print(y_resampled.value_counts(normalize=True) * 100)
# Kết quả bây giờ sẽ là 50% lớp 0 và 50% lớp 1

# 5. Gộp lại thành 1 DataFrame hoàn chỉnh
# Đây là DataFrame cuối cùng chúng ta sẽ xuất ra
df_processed = X_resampled.copy()
df_processed['Diabetes_Target'] = y_resampled

print("\nĐã tạo DataFrame cuối cùng đã qua xử lý.")



# ===========================
# --- BƯỚC 3: CHUYỂN SANG ARFF ---
print("\n--- BƯỚC 3: CHUẨN BỊ XUẤT ARFF ---")

# 1. Định nghĩa cấu trúc dữ liệu cho ARFF
# Chúng ta cần nói cho WEKA biết kiểu dữ liệu của mỗi cột.

cols_to_scale = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']

# Lấy danh sách tên các cột (bao gồm cả cột target)
all_columns = list(df_processed.columns)
attributes_list = []

for col_name in all_columns:
    if col_name in cols_to_scale:
        # Các cột đã chuẩn hóa là số thực
        attributes_list.append((col_name, 'NUMERIC'))
    else:
        # Các cột còn lại (HighBP, Smoker, Stroke, v.v.)
        # và cột 'Diabetes_Target' là các lớp 0 và 1 (phân loại)
        attributes_list.append((col_name, ['0', '1'])) # Định nghĩa là nominal

# 2. Tạo đối tượng ARFF
arff_data = {
    'relation': 'diabetes_prediction_weka',
    'attributes': attributes_list,
    'data': df_processed.values,
}

# 3. Ghi ra tệp .arff
output_filename = 'diabetes_processed_v2.arff'
try:
    with open(output_filename, 'w', encoding='utf-8') as f:
        # Chúng ta cần chuyển đổi giá trị (vốn là số 0.0, 1.0) thành chuỗi '0', '1'
        # cho các cột nominal khi ghi file
        
        # Chuyển đổi data sang kiểu list[list[str]] để ghi cho đúng
        final_data_to_write = []
        
        # Lấy chỉ số (index) của các cột nominal
        nominal_indices = [i for i, (name, type) in enumerate(attributes_list) if isinstance(type, list)]

        for row in arff_data['data']:
            new_row = []
            for i, value in enumerate(row):
                if i in nominal_indices:
                    # Chuyển số 0.0 -> chuỗi '0', số 1.0 -> chuỗi '1'
                    new_row.append(str(int(value))) 
                else:
                    # Giữ nguyên giá trị số (numeric)
                    new_row.append(value) 
            final_data_to_write.append(new_row)
        
        # Cập nhật lại data
        arff_data['data'] = final_data_to_write
        
        # Ghi tệp
        arff.dump(arff_data, f)

    print(f"\n--- HOÀN TẤT! ---")
    print(f"Đã xuất thành công tệp '{output_filename}'.")
    print("Bây giờ bạn có thể mở tệp này trong WEKA Explorer để bắt đầu Huấn luyện (Bước 4).")
    print("Khi mở trong WEKA, hãy kiểm tra tab 'Preprocess', bạn sẽ thấy:")
    print(" - Dữ liệu đã được cân bằng (50/50).")
    print(" - Các cột như 'HighBP', 'Smoker', 'Diabetes_Target' có kiểu 'nominal'.")
    print(" - Các cột như 'BMI', 'Age' có kiểu 'numeric'.")

except Exception as e:
    print(f"\nLỗi khi ghi tệp ARFF: {e}")
    print("--- HƯỚNG DẪN DỰ PHÒNG (CSV) ---")
    print("Do có lỗi, hãy thử cách dự phòng:")
    df_processed.to_csv('diabetes_processed.csv', index=False)
    print("Đã xuất tệp 'diabetes_processed.csv'.")
    print("Vui lòng mở WEKA, chọn 'Explorer' -> 'Open file...' -> chọn 'CSV'.")
    print("Sau khi tải lên, chọn 'Save...' -> chọn 'ARFF' để lưu lại.")
    print("LƯU Ý QUAN TRỌNG: Bạn phải dùng filter 'NumericToNominal' trong WEKA")
    print("để chuyển các cột 0/1 (như HighBP, Smoker) sang kiểu 'nominal'.")