# Quy ước biên tập báo cáo

> C giữ vai trò biên tập cuối. A và B viết chương theo quy ước này để ghép không phải sửa.

## Cấu trúc chương

| Chương | File | Người viết |
|---|---|---|
| 1. Giới thiệu | `01_gioi_thieu.md` | C |
| 2. Dữ liệu, tiền xử lý, tín hiệu, biểu diễn nội dung | `02_du_lieu.md` | A |
| 3. Mô hình và thiết lập thí nghiệm | `03_mo_hinh.md` | B |
| 4. Giao thức đánh giá và kết quả | `04_danh_gia_ket_qua.md` | C |
| 5. Demo | `05_demo.md` | A |
| 6. Kết luận, hạn chế, hướng phát triển | `06_ket_luan.md` | cả ba, C biên tập |

Mỗi người chỉ sửa file của mình. Muốn sửa file người khác: ghi chú `> [C]: ...` ngay
trong đoạn, không tự sửa.

## Ký hiệu toán (dùng thống nhất ở mọi chương)

| Ký hiệu | Nghĩa |
|---|---|
| $U$, $I$ | tập người dùng, tập trò chơi; $\lvert U\rvert = 161\,457$, $\lvert I\rvert = 13\,984$ |
| $u$, $i$, $j$ | một người dùng, một trò chơi |
| $I_u$ | tập trò chơi $u$ đã tương tác trong tập học |
| $h_{ui}$ | giờ chơi của $u$ với $i$ tại thời điểm đánh giá |
| $p_{ui} \in \{0,1\}$ | sở thích nhị phân (1 nếu có tương tác dương) |
| $c_{ui}$ | độ tin cậy; $c_{ui} = 1 + \alpha\, f(h_{ui})$ |
| $\alpha$ | hệ số tin cậy — biến duy nhất được quét trong RQ1 |
| $x_u$, $y_i \in \mathbb{R}^{d}$ | vector ẩn người dùng, trò chơi; $d = 64$ |
| $\lambda$ | hệ số điều chuẩn; $\lambda = 0{,}05$ |
| $T_u$ | tập trò chơi đúng của $u$ trong tập được chấm |
| $K$ | độ dài danh sách gợi ý; tách biệt với $k$ láng giềng của ItemKNN (ghi $k_{\text{nn}}$) |

Bốn hàm $f$: binary $f=1$; log $f=\ln(1+h)$; linear $f=h$; capped $f=\ln(1+\min(h,100))$.

## Số và đơn vị

- Dấu thập phân là **dấu phẩy**: 0,0468. Phân cách nghìn bằng **dấu chấm**: 2.919.144.
- nDCG, Recall, MRR, coverage: 4 chữ số thập phân. Novelty: 2 chữ số. Phần trăm: 1 chữ số.
- **Mọi con số lấy từ `reports/final/`**. Không chép số từ log hay từ trí nhớ.
- Ghi rõ tập nào: "(tập kiểm định)" hoặc "(tập kiểm thử)" ở tiêu đề mọi bảng và hình.

## Bảng và hình

- Đánh số theo chương: Bảng 4.1, Hình 4.2.
- Tiêu đề bảng đặt **trên** bảng; chú thích hình đặt **dưới** hình.
- Mỗi bảng và hình phải được nhắc tới trong văn bản **trước** khi xuất hiện.
- Hình lấy từ `reports/final/figures/`; không chụp màn hình.

## Giọng văn

- Ngôi "nhóm" hoặc câu không chủ ngữ; không dùng "em", "chúng em".
- Thuật ngữ tiếng Anh lần đầu xuất hiện: tiếng Việt (tiếng Anh). Ví dụ: độ tin cậy
  (confidence), tập kiểm định (validation set). Sau đó dùng tiếng Việt.
- Tên mô hình giữ nguyên: MostPopular, ItemKNN, WMF, ALS, content-based.
- Kết quả âm tính viết thẳng, không né: "giờ chơi không cải thiện", không phải "giờ
  chơi cải thiện chưa đáng kể".
- Những gì đã cắt khỏi phạm vi viết như **lựa chọn có lý do**, không như việc làm dở.
