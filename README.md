# Software Engineering - AI Collaboration Breakdown Predictor 💻🤖

* **Tác giả:** Võ Thị Thu Thảo
* **Chuyên ngành:** Khoa học dữ liệu trong kinh doanh
* **Môn học:** Trực quan hóa dữ liệu

---

Dự án nghiên cứu và phát triển công cụ trực quan hóa tương tác dự đoán **"Điểm đứt gãy hợp tác" (Collaboration Breakdown Point)** giữa Kỹ sư phần mềm (Software Engineers/Computer Programmers) và AI Agents (như Devin, Cursor, GitHub Copilot). 

Dự án được xây dựng dựa trên lý thuyết thang đo tự trị **Human Agency Scale (HAS)** từ nghiên cứu **WORKBank** của Đại học Stanford (arXiv:2506.06576) nhằm định lượng và tối ưu hóa ranh giới cộng tác hiệu quả giữa con người và trí tuệ nhân tạo.

---

## 🗺️ Các Tính Năng Chính
1. **So sánh mô hình phân loại (Classification Comparison):** Đánh giá hiệu năng của thuật toán **Random Forest** (phi tuyến) và **Logistic Regression** (tuyến tính) trong việc phát hiện nguy cơ đứt gãy hợp tác.
2. **Bản đồ Đường biên Quyết định Động (Plotly Decision Boundary Map):** Trực quan hóa đường biên phân chia vùng an toàn (xanh) và nguy hiểm (đỏ) dưới dạng lưới contour 2D tương tác. Cho phép **di trỏ chuột (hover)** vào các điểm chấm tròn để xem thông tin chi tiết của từng tác vụ phần mềm thực tế.
3. **Công cụ Khuyến nghị AI Agent Tương tác (Interactive Recommendation Tool):** Cho phép người dùng chọn các tác vụ mẫu hoặc kéo thanh trượt điều chỉnh 5 đặc tính tác vụ để nhận dự báo xác suất đứt gãy cộng tác tức thì cùng mô hình kiến trúc AI Agent phù hợp nhất.

---

## 📊 Phương Pháp Định Nghĩa "Điểm Đứt Gãy Hợp Tác" (Y)
Sự đứt gãy hợp tác ($Y = 1$) được xây dựng bằng kỹ thuật Label Engineering dựa trên dữ liệu khảo sát cá nhân (Worker) và chuyên gia (Expert) thuộc 3 tiêu chí:
* **Kháng cự công nghệ (Adoption Resistance):** AI Agent có năng lực kỹ thuật rất cao nhưng lập trình viên từ chối tự động hóa hoặc muốn tự kiểm soát.
* **Dễ xảy ra lỗi do quá phụ thuộc (Failure Prone):** Năng lực AI còn rất yếu nhưng lập trình viên lại muốn giao phó hoàn toàn cho AI tự động hóa.
* **Lệch pha kỳ vọng tự trị (Agency Gap Mismatch):** Khoảng cách tuyệt đối về mức độ kiểm soát giữa lập trình viên và đề xuất chuyên gia quá lớn ($|HAS_W - HAS_E| \ge 2$).

---

## 📁 Cấu Trúc Thư Mục Dự Án
```text
├── domain_worker_desires.csv              # Bộ dữ liệu mong muốn tự động hóa của lập trình viên
├── domain_worker_metadata.csv             # Siêu dữ liệu về lập trình viên tham gia khảo sát
├── expert_rated_technological_capability.csv # Đánh giá của chuyên gia về năng lực AI đối với tác vụ
├── task_statement_with_metadata.csv       # Chi tiết nội dung các tác vụ nghiệp vụ
├── train_model.py                         # File huấn luyện mô hình và xuất artifact model_artifacts.joblib
├── app.py                                 # Ứng dụng Streamlit hiển thị Dashboard trực quan tương tác
├── .gitignore                             # Tệp cấu hình loại bỏ báo cáo và file sinh báo cáo trước khi lên Github
└── README.md                              # Giới thiệu dự án (Tệp này)
```

---

## 🛠️ Hướng Dẫn Cài Đặt & Chạy Ứng Dụng

### 1. Cài đặt các thư viện cần thiết
Đảm bảo bạn đã cài đặt Python (phiên bản 3.9 trở lên). Chạy lệnh sau để cài đặt các thư viện phụ thuộc:
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn plotly
```

### 2. Chạy ứng dụng Streamlit
Khởi chạy giao diện Dashboard tương tác trực tiếp bằng lệnh:
```bash
streamlit run app.py
```
Ứng dụng sẽ tự động mở trên trình duyệt của bạn (thường tại địa chỉ `http://localhost:8501`).

---

## 📈 Kết Quả Mô Hình Hóa tiêu biểu
* **Các đặc tính quyết định đứt gãy:** 2 đặc trưng quan trọng nhất dẫn đến đứt gãy hợp tác được mô hình Random Forest tìm ra là **Năng lực AI thực tế (Expert Capacity)** chiếm **32.5%** và **Yêu cầu chuyên môn nghiệp vụ (Domain Expertise)** chiếm **22%**.
* **Đường biên phân tách:** Khi năng lực AI thực tế tăng cao vượt ngưỡng mong muốn của con người, xác suất xảy ra hiện tượng kháng cự công nghệ và đứt gãy tăng vọt (lên tới 76%).
