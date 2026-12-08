# demo — Người A

Một trang Streamlit chạy trên máy. **Không** triển khai lên mạng.

## Trang chủ

Chạy bằng `streamlit run demo/app.py`. Phải đăng nhập trước khi vào trang chủ
(xem *Đăng nhập và tài khoản* bên dưới). Trang chủ đọc danh mục game từ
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

## Đăng nhập và tài khoản

Trang đầu tiên của demo là **đăng nhập**. Có hai loại tài khoản, ứng với hai đường
xử lý của hệ gợi ý:

| Loại | Cách có tài khoản | Gợi ý bằng |
| --- | --- | --- |
| **Người dùng cũ** | Đăng nhập bằng tài khoản có sẵn bên dưới | ItemKNN từ lịch sử chơi thật (toàn catalog), hoặc ContentBased cho game mới phát hành |
| **Người dùng mới** | Bấm *Tạo tài khoản mới*, đăng nhập, chọn chủ đề yêu thích (có thể bỏ qua) | ContentBased theo các game khớp chủ đề; bỏ trống chủ đề thì gợi ý ngẫu nhiên trong nhóm game phổ biến |

Đây là đăng nhập **giả lập** để trình diễn hai vai trò, không phải hệ thống xác thực
thật: không có cơ sở dữ liệu, mật khẩu demo ghi công khai ở đây.

### Tài khoản người dùng cũ (dữ liệu thật — `data/`)

Mỗi tài khoản là một người chơi thật trong tập huấn luyện (chọn cố định bằng seed 42,
lịch sử 8–30 game). Sau khi đăng nhập, mục *Lịch sử chơi* cho xem các game người đó
đã chơi để so với gợi ý.

| Tên đăng nhập | Mật khẩu | Người chơi (u_idx) | Số game đã chơi | Tag chính |
| --- | --- | --- | --- | --- |
| `nguoichoi01` | `steam01` | 14215 | 15 | Singleplayer, 2D, Adventure |
| `nguoichoi02` | `steam02` | 71008 | 10 | Action, Multiplayer, 3D |
| `nguoichoi03` | `steam03` | 71939 | 17 | Action, Singleplayer, Indie |
| `nguoichoi04` | `steam04` | 106315 | 9 | Action, Adventure, First-Person |
| `nguoichoi05` | `steam05` | 125267 | 29 | Singleplayer, Action, Adventure |
| `nguoichoi06` | `steam06` | 138926 | 11 | Action, First-Person, Free to Play |

### Tài khoản người dùng cũ (dữ liệu giả — `data_fake/`)

Dùng khi chưa có `data/`. Tên và mật khẩu giống bảng trên, nhưng là người chơi khác.

| Tên đăng nhập | Mật khẩu | Người chơi (u_idx) | Số game đã chơi | Tag chính |
| --- | --- | --- | --- | --- |
| `nguoichoi01` | `steam01` | 54 | 19 | Cozy, Crafting, Farming Sim |
| `nguoichoi02` | `steam02` | 232 | 19 | Multiplayer, Team-Based, Competitive |
| `nguoichoi03` | `steam03` | 235 | 14 | Action, Difficult, Indie |
| `nguoichoi04` | `steam04` | 337 | 10 | Multiplayer, Team-Based, Competitive |
| `nguoichoi05` | `steam05` | 385 | 13 | Pixel Graphics, Action, Difficult |
| `nguoichoi06` | `steam06` | 425 | 13 | Difficult, Indie, Pixel Graphics |

### Tài khoản người dùng mới

1. Bấm **Chưa có tài khoản? Tạo tài khoản mới**, nhập tên (≥ 3 ký tự, không khoảng
   trắng), mật khẩu (≥ 4 ký tự) và nhập lại mật khẩu.
2. Tạo thành công thì quay về trang đăng nhập; đăng nhập bằng tài khoản vừa tạo.
3. **Lần đầu đăng nhập**, hộp *Chọn chủ đề yêu thích* hiện ra. Lựa chọn được lưu vào
   tài khoản, lần sau không hỏi lại; đổi bằng nút **Đổi chủ đề yêu thích**.
   - **Có chọn chủ đề:** ContentBased gợi ý theo nội dung các game khớp chủ đề
     (toàn catalog, hoặc chỉ game mới phát hành).
   - **Bỏ trống:** không có gì để cá nhân hóa, nên 100 game phổ biến nhất (đếm từ tập
     huấn luyện) được xếp **ngẫu nhiên có trọng số theo độ phổ biến** — game càng
     nhiều người chơi càng dễ đứng đầu, mỗi lần đăng nhập một thứ tự khác; sau đó là
     các game còn lại theo độ phổ biến.
4. Tài khoản mới chỉ lưu **trong bộ nhớ của server** (mật khẩu được băm PBKDF2):
   còn dùng được ở mọi tab khi server còn chạy, **mất khi tắt server**.

### Sinh lại danh sách tài khoản

`u_idx` phụ thuộc dữ liệu đã xử lý. Nếu chạy lại `preprocess.py`, sinh lại file
`demo/demo_accounts.json` và cập nhật hai bảng trên:

```bash
python -m demo.make_demo_accounts
```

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
