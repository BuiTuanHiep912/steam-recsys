# demo — Người A

Một trang Streamlit chạy trên máy. **Không** triển khai lên mạng.

## Trang chủ

Chạy bằng `streamlit run demo/app.py`. Trang chủ đọc danh mục game từ
`data/interim/items.parquet` (nếu chưa có thì dùng
`data_fake/interim/items.parquet`), hiển thị 10 game mỗi trang và mặc định sắp
xếp game mới phát hành trước. Có thể tìm theo tên, đổi sang thứ tự dataset và
dùng nút chuyển trang. Bộ lọc tag cho phép chọn nhiều tag (game khớp bất kỳ tag
đã chọn sẽ được giữ lại) và giới hạn khoảng giá bằng USD. Mỗi thẻ hiển thị ngày
phát hành, giá, nền tảng và một vài tag. Danh mục được cache để không phải đọc
parquet lại sau mỗi lần tương tác.
Nút **Xem chi tiết** mở hộp thoại chứa đầy đủ mô tả và tag, giá, ngày phát hành,
nền tảng và lượt đề xuất tích cực từ dữ liệu đã xử lý. Bộ đếm đọc
`interactions.parquet`, hoặc cộng ba split train/valid/test nếu dùng data giả.
Mỗi phiên mới mở khảo sát tag yêu thích trước trang chủ; lựa chọn được lưu vào
`data/user_preferences.json` (hoặc `data_fake/user_preferences.json` khi chạy
trên dữ liệu giả) để dùng cho gợi ý trong tương lai.

Thời lượng: ngày 11–13 dựng khung, ngày 18–19 bản đầy đủ. Tổng khoảng hai ngày công.
Quá trần thì cắt tính năng, không kéo dài.

## Phạm vi tối thiểu

| Thành phần | Mô tả |
| --- | --- |
| Ô chọn game | Người dùng gõ tên, chọn 3–5 game mình thích |
| Danh sách gợi ý | Top-10 kèm tên, giá, nền tảng, ngày phát hành |
| Bộ lọc | Thanh trượt giá và chọn nền tảng — lọc hậu kỳ kiểu tri thức |
| Dòng "vì sao" | Với mỗi gợi ý, hiện game trong lựa chọn có độ tương đồng cao nhất |

## Điểm kỹ thuật quan trọng

Người xem demo **không có trong tập huấn luyện**, nên không có vector `x_u`. Phải
dùng một trong hai đường:

1. **ItemKNN** — cộng độ tương đồng từ các game vừa chọn. Khuyến nghị dùng làm
   đường chính vì nó cấp luôn dòng *vì sao*.
2. **Fold-in của ALS** — `model.recommend(..., recalculate_user=True)`.

Đây là lý do nên dựng khung demo từ ngày 11 trên ma trận tương đồng ItemKNN mà B
đã xuất từ ngày 5: demo không phụ thuộc việc B có lưu mô hình WMF đúng hạn hay không.

Với **game mới phát hành**, dùng `ContentBased.recommend_for_new_user` của chính bạn.

## Vì sao demo đáng làm hơn là một gánh nặng

Nó buộc nhóm triển khai đường xử lý người dùng mới — và đó là một mục có nội dung
để viết trong báo cáo, không phải công sức bỏ đi.

## Không làm

Đăng nhập, cơ sở dữ liệu, lưu lịch sử, triển khai lên máy chủ, giao diện đẹp.

## Tùy chọn nếu xong sớm

Thanh trượt *khám phá* dùng tái xếp hạng MMR:

    score(i) = lambda * s(u,i) - (1 - lambda) * max_{j đã chọn} sim(i,j)

Khoảng 15 dòng, nhìn rất thuyết phục khi trình bày. Chỉ làm sau ngày 19.
