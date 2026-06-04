import pandas as pd  # thư viện để xử lý dữ liệu dạng bảng
import matplotlib.pyplot as plt  # thư viện để vẽ biểu đồ

from sklearn.datasets import load_iris  # thư viện để tải dataset Iris có sẵn
from sklearn.model_selection import train_test_split  # thư viện để chia dữ liệu thành train/test
from sklearn.tree import DecisionTreeClassifier  # thư viện để xây dựng mô hình Decision Tree
from sklearn.tree import plot_tree  # thư viện để vẽ cây quyết định
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # thư viện để đánh giá mô hình


# 1. Tải dữ liệu Iris
iris = load_iris()  # tải bộ dữ liệu Iris có sẵn trong sklearn

X = iris.data  # lấy dữ liệu đặc trưng, gồm 4 cột: chiều dài/rộng đài hoa và cánh hoa
y = iris.target  # lấy nhãn thật của từng mẫu hoa

df = pd.DataFrame(X, columns=iris.feature_names)  # chuyển dữ liệu X thành DataFrame để dễ quan sát
df["Label"] = y  # thêm cột nhãn thật vào DataFrame

print("5 dòng đầu của dữ liệu:")
print(df.head())  # in 5 dòng đầu tiên của dataset

print("\nTên các lớp hoa:")
print(iris.target_names)  # in tên các loài hoa trong dataset


# 2. Chia dữ liệu thành tập train và tập test
X_train, X_test, y_train, y_test = train_test_split(
    X,                  # dữ liệu đặc trưng
    y,                  # nhãn thật
    test_size=0.2,      # 20% dữ liệu dùng để test, 80% dùng để train
    random_state=42,    # giúp kết quả chia dữ liệu cố định mỗi lần chạy
    stratify=y          # giữ tỉ lệ các lớp trong train/test giống dữ liệu ban đầu
)

print("\nKích thước tập train:", X_train.shape)
print("Kích thước tập test:", X_test.shape)


# 3. Tạo mô hình Decision Tree
dt_model = DecisionTreeClassifier(
    criterion="gini",        # tiêu chí dùng để chia nhánh; có thể dùng "gini" hoặc "entropy"
    max_depth=3,             # giới hạn độ sâu của cây để giảm overfitting
    min_samples_split=2,     # số mẫu tối thiểu cần có để một nút được chia tiếp
    min_samples_leaf=1,      # số mẫu tối thiểu ở mỗi nút lá
    random_state=42          # giúp kết quả ổn định mỗi lần chạy
)

# Lưu ý:
# Decision Tree không bắt buộc phải chuẩn hóa dữ liệu như KNN hoặc SVM
# Vì Decision Tree chia dữ liệu bằng các điều kiện dạng Feature <= giá trị nào đó


# 4. Huấn luyện mô hình Decision Tree
dt_model.fit(X_train, y_train)
# Mô hình sẽ học cách đặt các câu hỏi điều kiện để phân loại hoa
# Ví dụ: petal length <= 2.45 hay không?


# 5. Dự đoán trên tập test
y_pred = dt_model.predict(X_test)
# dùng cây quyết định đã học để dự đoán nhãn cho tập test


# 6. Đánh giá mô hình
accuracy = accuracy_score(y_test, y_pred)
# so sánh nhãn dự đoán y_pred với nhãn thật y_test để tính độ chính xác

print("\nAccuracy của mô hình Decision Tree:")
print(accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# ma trận nhầm lẫn cho biết mô hình dự đoán đúng/sai ở từng lớp

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))
# báo cáo gồm precision, recall, f1-score cho từng lớp hoa


# 7. Vẽ cây quyết định
plt.figure(figsize=(14, 8))

plot_tree(
    dt_model,
    feature_names=iris.feature_names,     # tên các đặc trưng
    class_names=iris.target_names,        # tên các lớp hoa
    filled=True,                          # tô màu các nút để dễ nhìn
    rounded=True                          # bo góc các ô trong cây
)

plt.title("Decision Tree trên bộ dữ liệu Iris")
plt.show()


# 8. Dự đoán một mẫu mới
new_sample = [[5.1, 3.5, 1.4, 0.2]]
# tạo một mẫu hoa mới gồm 4 đặc trưng:
# sepal length, sepal width, petal length, petal width

prediction = dt_model.predict(new_sample)
# dự đoán lớp của mẫu hoa mới

print("\nMẫu mới được dự đoán là:")
print(iris.target_names[prediction[0]])
# prediction[0] là nhãn dạng số
# iris.target_names[prediction[0]] chuyển nhãn số thành tên loài hoa