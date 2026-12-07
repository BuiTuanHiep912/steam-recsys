# Chương 1. Giới thiệu

> Người viết: C. Bản nháp ngày 08/12/2026.

## 1.1. Bối cảnh

Steam có hàng chục nghìn trò chơi, và mỗi người chơi chỉ chạm tới một phần rất nhỏ
trong số đó. Hệ gợi ý giúp thu hẹp khoảng cách này: từ dấu vết hành vi của người
chơi, dự đoán trò chơi nào họ sẽ thích tiếp theo.

Đồ án dùng bộ dữ liệu *Game Recommendations on Steam* (Kozyriev, 2023): khoảng 41
triệu đánh giá của 14 triệu người dùng trên 50 nghìn trò chơi. Mỗi đánh giá chỉ cho
biết người dùng **có giới thiệu** trò chơi hay không, kèm **số giờ đã chơi** tại thời
điểm viết đánh giá. Dữ liệu không có thang điểm 1–5.

## 1.2. Bài toán

Vì không có điểm số tường minh, bài toán không phải là dự đoán điểm (hồi quy rating)
mà là **xếp hạng top-N từ phản hồi ngầm**: với mỗi người dùng, xếp hạng toàn bộ
catalog và trả về N trò chơi họ chưa tương tác có khả năng được họ thích cao nhất.
Chất lượng được đo bằng việc các trò chơi người dùng thực sự đánh giá tích cực ở
**tương lai** có nằm ở đầu danh sách hay không.

Hệ quả trực tiếp là RMSE không áp dụng được: không có giá trị điểm để so sai số. Độ
đo phải là độ đo xếp hạng (mục 4.2).

## 1.3. Câu hỏi xuyên suốt

Phản hồi ngầm buộc người thiết kế hệ thống phải **tự định nghĩa tín hiệu học**: một
đánh giá tích cực sau 2 giờ chơi và một đánh giá sau 600 giờ chơi có đáng tin như
nhau không? Câu hỏi xuyên suốt của đồ án là:

> **Cách định nghĩa tín hiệu học từ log hành vi ảnh hưởng thế nào đến chất lượng gợi ý?**

Trọng tâm không phải đạt điểm số cao nhất, mà là **giải thích được vì sao mô hình gợi
ý ra thứ nó gợi ý** — kể cả khi câu trả lời là "nó chỉ gợi ý thứ phổ biến".

## 1.4. Câu hỏi nghiên cứu

| Mã | Câu hỏi | Mô hình chính |
|---|---|---|
| **RQ1** | Dùng giờ chơi làm trọng số tin cậy có tốt hơn tín hiệu nhị phân không, và hàm biến đổi nào tốt nhất? | WMF/ALS |
| **RQ3** | Với trò chơi mới phát hành, gợi ý dựa trên nội dung có thắng lọc cộng tác không? | Content-based so với WMF, ItemKNN |

Bên cạnh hai câu hỏi chính, đồ án thực hiện ba phân tích để trả lời câu hỏi *mô hình
đang làm gì*: thiên lệch phổ biến, đọc thử gợi ý của từng người dùng, và chất lượng
gợi ý theo độ rộng sở thích.

(RQ2 — chuẩn hóa giờ chơi theo từng trò chơi — được lên kế hoạch như câu hỏi tùy chọn
và không thực hiện; xem mục hướng phát triển.)

## 1.5. Phạm vi và lựa chọn mô hình

Bốn mô hình được chọn để trải đủ bốn họ phương pháp trong chương trình môn học:

| Họ | Mô hình | Vai trò |
|---|---|---|
| Không cá nhân hóa | MostPopular | Ngưỡng sàn: mọi mô hình phải vượt |
| Láng giềng | ItemKNN (cosine) | Đối chứng đơn giản: mô hình phức tạp có đáng không? |
| Nhân tố ẩn | WMF/ALS | Mô hình duy nhất dùng được trọng số tin cậy → mô hình của RQ1 |
| Dựa trên nội dung | TF-IDF trên thẻ và mô tả | Mô hình của RQ3 |

Đồ án chủ động **không** đưa vào BPR, LightGCN hay mô hình lai ghép: với bốn tuần, nhóm
chọn đi sâu vào một câu hỏi về thiết kế tín hiệu thay vì liệt kê nhiều mô hình chạy
hời hợt.

## 1.6. Đóng góp

1. Một quy trình đánh giá tái lập được: chia theo thời gian, xếp hạng toàn catalog,
   chọn cấu hình trên tập kiểm định và báo cáo tập kiểm thử đúng một lần.
2. Câu trả lời cho RQ1 trên dữ liệu thật, kèm đo nhiễu theo seed.
3. Câu trả lời cho RQ3, cùng một phát hiện về phương pháp: định nghĩa "trò chơi mới"
   theo ngày phát hành gộp chung trò chơi Early Access (đã có dữ liệu) với trò chơi
   cold-start thật, làm sai lệch kết luận nếu không tách ra.
4. Ba phân tích cho thấy độ chính xác cao không đồng nghĩa với gợi ý có giá trị.

## 1.7. Cấu trúc báo cáo

Chương 2 trình bày dữ liệu, tiền xử lý và thiết kế tín hiệu. Chương 3 trình bày bốn
mô hình và thiết lập thí nghiệm. Chương 4 trình bày giao thức đánh giá và kết quả.
Chương 5 mô tả demo. Chương 6 kết luận, nêu hạn chế và hướng phát triển.
