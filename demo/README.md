# demo — Người A

Một trang Streamlit chạy trên máy. **Không** triển khai lên mạng.

## Trang chủ

Chạy bằng `streamlit run demo/app.py`. Trang chủ đọc danh mục game từ
`data/interim/items.parquet` (nếu chưa có thì dùng
`data_fake/interim/items.parquet`) và dùng profile tương tác cố định trong
`demo/user_interactions.json` để xếp hạng bằng ItemKNN. Có thể tìm trong danh sách, lọc theo tag
(game khớp bất kỳ tag đã chọn sẽ được giữ lại) và giới hạn khoảng giá bằng USD.
Mỗi thẻ hiển thị ngày
phát hành, giá, nền tảng và một vài tag. Danh mục được cache để không phải đọc
parquet lại sau mỗi lần tương tác.
Nút **Xem chi tiết** mở hộp thoại chứa đầy đủ mô tả và tag, giá, ngày phát hành,
nền tảng và lượt đề xuất tích cực từ dữ liệu đã xử lý. Bộ đếm đọc
`interactions.parquet`, hoặc cộng ba split train/valid/test nếu dùng data giả.
Khảo sát tag yêu thích chạy trước khi vào trang chủ; các lựa chọn vẫn được lưu
vào `data/user_preferences.json` (hoặc `data_fake/user_preferences.json` khi chạy
trên dữ liệu giả). Nếu file preference chưa tồn tại, demo khởi tạo nó từ các tag
của game mà user train đầu tiên đã tương tác; file có sẵn không bị ghi đè. Tag
khảo sát được lưu riêng, không thay đổi đầu vào profile ItemKNN.
Profile ItemKNN lưu Steam App ID cho catalog thật và giả, được ánh xạ sang
`i_idx` lúc chạy. Game profile nằm sau các game khác; game thiếu mô tả nằm cuối.

ContentBased là mô hình riêng, không thay thế ItemKNN trong demo. Có thể chạy
thử với tag đã lưu bằng:

```bash
python -m src.content.content_based --data data --preferences data/user_preferences.json
```

Thời lượng: ngày 11–13 dựng khung, ngày 18–19 bản đầy đủ. Tổng khoảng hai ngày công.
Quá trần thì cắt tính năng, không kéo dài.

## Phạm vi tối thiểu

| Thành phần | Mô tả |
| --- | --- |
| Profile ItemKNN | Lịch sử tương tác cố định của user train đầu tiên |
| Danh sách gợi ý | Toàn bộ game xếp theo điểm ItemKNN, kèm tên, giá, nền tảng, ngày phát hành |
| Bộ lọc | Tìm tên, lọc tag và giới hạn giá |

## Điểm kỹ thuật quan trọng

Demo dùng một profile ItemKNN cố định để tái lập kết quả. ContentBased được thử
riêng cho người dùng mới bằng cách ánh xạ tag trong `user_preferences.json` sang
game nguồn, rồi tính cosine từ TF-IDF của `tags` và `description`.

## Vì sao demo đáng làm hơn là một gánh nặng

Nó buộc nhóm triển khai đường xử lý người dùng mới — và đó là một mục có nội dung
để viết trong báo cáo, không phải công sức bỏ đi.

## Không làm

Đăng nhập, cơ sở dữ liệu, lưu lịch sử, triển khai lên máy chủ, giao diện đẹp.

## Tùy chọn nếu xong sớm

Thanh trượt *khám phá* dùng tái xếp hạng MMR:

    score(i) = lambda * s(u,i) - (1 - lambda) * max_{j đã chọn} sim(i,j)

Khoảng 15 dòng, nhìn rất thuyết phục khi trình bày. Chỉ làm sau ngày 19.
