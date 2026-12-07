# Số liệu khóa — KHÔNG SỬA

Khóa ngày 08/12/2026 trên commit `7a5adf9901a7f71e118272bd422938daefb95928`.
Dữ liệu: splits tự sinh từ Kaggle bằng `src/data/preprocess.py` + `split.py` (config/default.yaml),
2.919.144 tương tác; khớp số valid của B tới chữ số cuối.

| File | Nội dung | Tập |
|---|---|---|
| table_main_test.csv | Bảng 3 mô hình — **bảng chính của báo cáo** | kiểm thử |
| table_main_valid.csv | Bảng 3 mô hình | kiểm định |
| rq1_runs.csv, rq1_best.json | Quét RQ1, 24 cấu hình | kiểm định |
| runs_data_that.csv | Mọi lần chạy trên dữ liệu thật | cả hai |
| figures/fig1..4, table_rq3*.csv, table_breadth.csv | Hình và bảng phân tích | kiểm thử (fig1: kiểm định) |
| figures/*_valid.csv | Bảng RQ3 và độ rộng trên kiểm định, để đối chiếu | kiểm định |
| phan_tich/ | Thiên lệch phổ biến, đọc thử 5 người dùng | kiểm thử |

Cấu hình: ItemKNN k_nn=200; WMF capped α=10, d=64, λ=0,05, 20 vòng; seed 42.
Kiểm thử: học lại trên huấn luyện + kiểm định.

**Chưa có:** dòng content-based trong RQ3 (chờ A); đối chiếu `rq1 --stage test` của B.
