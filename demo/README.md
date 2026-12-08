# demo — Người A

Một trang Streamlit chạy trên máy. **Không** triển khai lên mạng.

## Hướng dẫn chạy

### 1. Cài môi trường (một lần)

Từ thư mục gốc của repo (Python 3.14):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu

Demo cần các file sau trong `data/` (dữ liệu thật) — nếu không có `data/` thì tự
dùng `data_fake/`:

| File | Dùng để |
| --- | --- |
| `interim/items.parquet` | Danh mục game (tên, mô tả, tag, giá, nền tảng) |
| `interim/interactions.parquet` | Đếm lượt đề xuất trong hộp *Xem chi tiết* |
| `interim/maps.json` | Mốc cắt huấn luyện, để biết game nào là *mới phát hành* |
| `splits/train.parquet` | Huấn luyện ItemKNN, lịch sử người dùng cũ, độ phổ biến |

**Dữ liệu thật:** tải bốn file từ Kaggle vào `data/raw/` (xem README gốc và
`src/data/README.md`), rồi chạy:

```bash
python -m src.data.preprocess --config config/default.yaml
python -m src.data.split --config config/default.yaml
python -m demo.make_demo_accounts    # chỉ cần nếu vừa xử lý lại dữ liệu
```

**Dữ liệu giả** (chạy thử nhanh, không cần tải gì): `python make_fake.py --out data_fake`.

### 3. Chạy demo

```bash
streamlit run demo/app.py
```

Mở trình duyệt tại **http://localhost:8501**.

- Lần đầu chạy, Streamlit có thể hỏi email trong terminal: bấm **Enter** để bỏ qua.
  Hoặc chạy `streamlit run demo/app.py --server.headless true` để không bị hỏi
  (khi đó tự mở `http://localhost:8501` trên trình duyệt).
- Lần đầu chọn một chế độ gợi ý, demo phải đọc dữ liệu và dựng mô hình (ItemKNN,
  ContentBased) nên mất một lúc; các lần sau dùng lại bản đã cache.
- Cổng 8501 đang bận thì thêm `--server.port 8502`.

### 4. Dừng demo

Bấm **Ctrl + C** trong terminal đang chạy Streamlit. Mọi tài khoản người dùng mới
tạo trong lúc chạy sẽ bị xóa.

### 5. Chạy test

```bash
python -m unittest demo.test_app
```

## Hướng dẫn sử dụng web

### Màn hình đăng nhập

- **Người dùng cũ:** nhập một tài khoản có sẵn (ví dụ `nguoichoi01` / `steam01`,
  xem bảng ở mục *Đăng nhập và tài khoản*) rồi bấm **Đăng nhập**.
- **Người dùng mới:** bấm **Chưa có tài khoản? Tạo tài khoản mới**.
- Sai tên hoặc mật khẩu thì hiện thông báo lỗi, không vào được trang chủ.

### Màn hình tạo tài khoản

1. Nhập **Tên đăng nhập** (≥ 3 ký tự, không khoảng trắng, không trùng tài khoản có
   sẵn), **Mật khẩu** (≥ 4 ký tự) và **Nhập lại mật khẩu**.
2. Bấm **Tạo tài khoản**. Thành công thì tự quay về màn hình đăng nhập kèm thông báo
   xanh; đăng nhập bằng tài khoản vừa tạo.
3. Bấm **← Quay lại đăng nhập** nếu không muốn tạo nữa.

### Chọn chủ đề yêu thích (chỉ người dùng mới)

Lần đầu đăng nhập, hộp **Chọn chủ đề yêu thích** hiện ra:

- Chọn một hoặc nhiều tag (gõ để tìm, ví dụ `Roguelike`, `Pixel Graphics`) rồi bấm
  **Lưu và tiếp tục** → gợi ý theo nội dung (ContentBased).
- Hoặc **để trống** rồi bấm **Lưu và tiếp tục** → gợi ý ngẫu nhiên trong 100 game
  phổ biến nhất.

Lựa chọn được nhớ đến khi tắt server. Muốn chọn lại, bấm **Đổi chủ đề yêu thích**
trên thanh tài khoản.

### Trang chủ

| Thành phần | Cách dùng |
| --- | --- |
| Thanh tài khoản | Cho biết đang đăng nhập ai, vai trò gì. Nút **Đăng xuất** quay về màn hình đăng nhập |
| **Chế độ gợi ý** | Người dùng cũ: *ItemKNN · toàn bộ game* hoặc *ContentBased · game mới phát hành*. Người dùng mới có chủ đề: *ContentBased · toàn bộ game* hoặc *· game mới phát hành*. Người dùng mới bỏ trống chủ đề: *Phổ biến · ngẫu nhiên* |
| **Lịch sử chơi** (người dùng cũ) | Mở mục này để xem các game người chơi đã chơi trong tập huấn luyện (giờ chơi, tag) và so với gợi ý. Game đã chơi không xuất hiện lại trong gợi ý ItemKNN |
| **Tìm trong các gợi ý** | Gõ một phần tên game để lọc danh sách |
| **Tag** | Giữ lại game có **ít nhất một** tag đã chọn |
| **Khoảng giá (USD)** | Kéo hai đầu thanh trượt để giới hạn giá |
| Thẻ game | Tên, giá, vài tag, ngày phát hành, nền tảng. Thứ tự thẻ là thứ hạng gợi ý |
| **Xem chi tiết** | Mở hộp thoại với mô tả đầy đủ, toàn bộ tag và lượt đề xuất tích cực |
| **← Trang trước / Trang sau →** | 10 game mỗi trang; giữa hai nút ghi số trang và tổng số game |

Bộ lọc chỉ lọc trên danh sách đã xếp hạng, không đổi thứ hạng.

### Kịch bản trình diễn gợi ý (khoảng 5 phút)

1. Đăng nhập `nguoichoi01` / `steam01`. Mở **Lịch sử chơi**: người này chơi nhiều game
   Singleplayer, 2D, Adventure. Gợi ý ItemKNN đầu danh sách (ví dụ *Ori and the Will
   of the Wisps*, *Death's Door*) cùng kiểu → lọc cộng tác dùng được khi có lịch sử.
2. Đổi chế độ sang **ContentBased · game mới phát hành**: game ra sau mốc huấn luyện
   chưa có tương tác nên ItemKNN không xếp được, nội dung game thì vẫn dùng được
   (đúng kết luận RQ3).
3. **Đăng xuất**, tạo tài khoản mới, đăng nhập, **bỏ trống** chủ đề: chưa có lịch sử,
   chưa có sở thích → chỉ còn độ phổ biến.
4. Bấm **Đổi chủ đề yêu thích**, chọn vài tag (ví dụ `Roguelike`, `Pixel Graphics`):
   danh sách đổi ngay sang game khớp nội dung → cách xử lý người dùng mới (cold-start).

## Trang chủ

Chạy bằng `streamlit run demo/app.py`. Phải đăng nhập trước khi vào trang chủ
(xem *Đăng nhập và tài khoản* bên dưới). Trang chủ đọc danh mục game từ
`data/interim/items.parquet` (nếu chưa có thì dùng
`data_fake/interim/items.parquet`). Người dùng cũ được xếp hạng bằng ItemKNN từ
lịch sử thật trong `splits/train.parquet`; người dùng mới dùng ContentBased theo chủ
đề yêu thích, hoặc độ phổ biến nếu bỏ trống. Có thể tìm trong danh sách, lọc theo tag
(game khớp bất kỳ tag đã chọn sẽ được giữ lại) và giới hạn khoảng giá bằng USD.
Mỗi thẻ hiển thị ngày
phát hành, giá, nền tảng và một vài tag. Danh mục được cache để không phải đọc
parquet lại sau mỗi lần tương tác.
Nút **Xem chi tiết** mở hộp thoại chứa đầy đủ mô tả và tag, giá, ngày phát hành,
nền tảng và lượt đề xuất tích cực từ dữ liệu đã xử lý. Bộ đếm đọc
`interactions.parquet`, hoặc cộng ba split train/valid/test nếu dùng data giả.
*(Cũ — không còn được gọi từ khi có đăng nhập; chủ đề yêu thích nay lưu theo tài
khoản trong bộ nhớ server.)* Khảo sát tag yêu thích từng chạy trước khi vào trang chủ;
các lựa chọn được lưu vào `data/user_preferences.json` (hoặc `data_fake/user_preferences.json` khi chạy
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
