import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import arff # Thư viện liac-arff
import numpy as np

# Load dataset
# df = pd.read_csv('data/diabetes.csv')
df = pd.read_csv('data/diabetes_1M_augmented.csv')

# --- BƯỚC 1: PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) ---

print("\n--- BƯỚC 1: EDA ---")

# 1. Kiểm tra thông tin chung và kiểu dữ liệu
print("\nThông tin chung về dữ liệu:")
df.info()
# Tất cả 22 cột đều là số (float64 hoặc int64).

# 2. Phân tích biến mục tiêu (Target Variable): Diabetes_012
print("\nPhân tích biến mục tiêu 'Diabetes_012':")
target_distribution = df['Diabetes_012'].value_counts(normalize=True) * 100
print(target_distribution)

# Trực quan hóa biến mục tiêu
plt.figure(figsize=(8, 6))
sns.countplot(x='Diabetes_012', data=df)
plt.title('Phân phối của biến mục tiêu (0=Không, 1=Tiền, 2=Bệnh)')
plt.xlabel('Lớp Tiểu đường')
plt.ylabel('Số lượng')
plt.show()

# === PHÁT HIỆN QUAN TRỌNG TỪ EDA ===
# Có một vấn đề LỚN: Dữ liệu cực kỳ MẤT CÂN BẰNG (Imbalanced).
# Lớp 0 (Không bệnh) chiếm đa số (khoảng 84%).
# Lớp 1 và 2 (Tiền tiểu đường và Bệnh) chiếm thiểu số.
# => Vấn đề: Mô hình sẽ học thiên vị, dự đoán "0" rất giỏi
#    nhưng dự đoán "1" và "2" (quan trọng nhất) rất tệ.
# => Quyết định: Sẽ giải quyết vấn đề này ở Bước 2.

# 3. Phân tích các biến số (Numeric Features)
# Các biến như BMI, GenHlth, MentHlth, PhysHlth, Age
numeric_cols = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age']
print(f"\nThống kê mô tả cho các biến số:\n {df[numeric_cols].describe()}")

# Vẽ histogram để xem phân phối
plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[col], kde=True)
    plt.title(f'Phân phối của {col}')
plt.tight_layout()
plt.show()

# 4. Phân tích mối tương quan (Correlation Matrix)
# Xem các biến liên quan với nhau và với biến mục tiêu ntn
plt.figure(figsize=(20, 15))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 8})
plt.title('Ma trận tương quan')
plt.show()
# => Phát hiện: Nhìn vào hàng 'Diabetes_012', sẽ thấy
#    các biến như 'GenHlth', 'HighBP', 'BMI', 'Age', 'DiffWalk'
#    có độ tương quan dương cao nhất. Đây là các yếu tố quan trọng.