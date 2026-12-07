ddd# Hướng dẫn người C — Phần còn lại trên DỮ LIỆU THẬT

> Nối tiếp `HUONG_DAN_NGAY_4-28.md` và `HUONG_DAN_NGAY_11-14.md`. Mọi code của C
> (`metrics`, `evaluate`, `analyze`, `run_main`, `run_basic_analysis`, `run_analysis`,
> `read_rq1`) đã xong và chạy được trên `data_fake`. Việc còn lại là **chạy lại trên
> `data/` thật, khóa số liệu, rồi viết**.

## 0. Hiện trạng (kiểm tra ngày 08/12)

| Việc của C | Code | Trên dữ liệu thật |
|---|---|---|
| 1. Bộ độ đo | ✅ test tay OK | — |
| 2. Khung đánh giá | ✅ test OK | — |
| 3. Bảng 3 mô hình | ✅ `run_main.py` | ❌ chưa chạy trên máy C |
| 4. Hai phân tích cơ bản | ✅ `run_basic_analysis.py` | ❌ mới có bản `data_fake` trong `reports/phan_tich_11-14/` |
| 5. RQ3 | ✅ `run_analysis.py` (WMF + ItemKNN) | ❌ — content-based của A **vẫn là khung TODO** |
| 6. Độ rộng sở thích | ✅ `run_analysis.py` | ❌ |
| 7. Biểu đồ | ✅ `make_all_figures` | ❌ hình hiện tại là của `data_fake` |
| 8. Viết + biên tập | — | ❌ |

Những gì của người khác ảnh hưởng tới bạn:

- **B** (theo `src/models/PLANB.md`): ItemKNN chọn **K = 200**; quét RQ1 trên splits
  tạm cho đỉnh capped α=10 ≈ binary α=10 ≈ log α=10 (không phân biệt được qua 4 seed),
  linear kém hơn rõ. Dải alpha đã mở rộng thêm `0.1, 0.3` → có **24 dòng**, không phải 16.
  B **chưa chạy `--stage test`**, đang chờ bản splits chung.
- **A**: `src/data/signals.py` vẫn `NotImplementedError` → `run_main` tự dùng
  `confidence_stub.py` của B (cùng công thức, không sao). `content_based.py` chưa có.

---

## BƯỚC 1 — Đặt dữ liệu vào đúng chỗ và kiểm tra (30 phút)

Tải bộ dữ liệu A đã chia sẻ, đặt đúng cấu trúc (thư mục `data/` không commit):

```
data/splits/train.parquet
data/splits/valid.parquet
data/splits/test.parquet
data/interim/items.parquet
data/interim/maps.json
```

Rồi chạy kiểm tra nhanh (từ gốc repo, đã `source .venv/bin/activate`):

```bash
python - <<'EOF'
import json, pandas as pd
m = json.load(open("data/interim/maps.json", encoding="utf-8"))
print({k: m[k] for k in ["n_users", "n_items", "cutoff_train", "cutoff_valid", "seed"]})
for s in ["train", "valid", "test"]:
    d = pd.read_parquet(f"data/splits/{s}.parquet")
    print(s, len(d), d.dtypes.to_dict(), "ts:", d.ts.min(), "->", d.ts.max())
it = pd.read_parquet("data/interim/items.parquet")
print("items", len(it), "date_release:", it.date_release.min(), "->", it.date_release.max())
tr = pd.read_parquet("data/splits/train.parquet"); te = pd.read_parquet("data/splits/test.parquet")
print("test sớm hơn cutoff_valid:", (te.ts < m["cutoff_valid"]).sum(), "(phải = 0)")
EOF
```

**Phải thấy:**

| Kiểm tra | Giá trị đúng |
|---|---|
| Tổng số dòng 3 split | ≈ 2 919 144 (khớp `reports/preprocess_stats.csv`) |
| `n_users`, `n_items` | ≈ 161 457 và 13 984 |
| `ts` | khoảng **1,6e9 → 1,7e9** (giây, năm 2021–2023) |
| `cutoff_train`, `cutoff_valid` | cùng thang với `ts` |
| `date_release` | cùng thang giây (game cũ có thể < 1e9 — năm trước 2001, bình thường) |
| test sớm hơn cutoff | 0 |

⚠ **Lỗi đã biết:** B phát hiện `ts`/`date_release` có thể ra đơn vị **nghìn giây**
(≈ 1,6e6) khi preprocess chạy bằng pandas 3 (`preprocess.py` dòng 172, 275 vẫn
`astype("int64") // 1_000_000_000`). Nếu bạn thấy `ts` ≈ 1,6e6 → **dừng, báo A**.
RQ3 so `date_release` với `cutoff`, nên hai cột lệch thang là kết quả RQ3 sai hoàn toàn.

**Rồi xác nhận với B một câu:** "B đang dùng đúng bản splits này chứ?" Cả nhóm phải
cùng một bản, nếu không bảng của bạn và bảng RQ1 của B không so được.

---

## BƯỚC 2 — Bảng ba mô hình trên VALID (việc 3, ~5 phút chạy)

```bash
python -m src.eval.run_main --data data --split valid --models pop,knn,wmf \
       --knn-k 200 --scheme log --alpha 40
```

Ra `results/table_main_valid.csv`. Đối chiếu với số B đo trên splits tạm:
MostPopular ≈ 0,016 · ItemKNN(200) ≈ 0,046 · WMF(log, 40) ≈ 0,040. Lệch nhiều
(> 10%) → hỏi B trước khi đi tiếp.

Đây chưa phải bảng vào báo cáo — bảng báo cáo là bản **test** ở bước 5, với WMF dùng
cấu hình thắng RQ1.

---

## BƯỚC 3 — Đọc RQ1 cùng B (buổi chốt ngày 14, đang trễ)

Lượt quét RQ1 do **B chạy** (`python -m src.experiments.rq1 --data data --stage sweep ...`).
Nó ghi vào `results/runs.csv` **trên máy B**. Hai cách để bạn có số:

1. **Nhờ B gửi `results/runs.csv`** (khuyên dùng — không chạy lại 17 phút), chép đè
   hoặc nối vào `results/runs.csv` của bạn.
2. Hoặc tự chạy lệnh quét của B trên máy bạn, cùng splits, cùng seed 42.

Rồi:

```bash
python -m src.eval.read_rq1 --data data
```

Hai chỗ cần sửa nhỏ trong code của bạn vì dải alpha đã mở rộng:

- `src/eval/read_rq1.py`: dòng `"(phải là 16)"` → `"(16 + số alpha mở rộng × 4)"`.
- `src/eval/analyze.py`, `fig_rq1`: `ax.set_xticks([1, 10, 40, 100], ...)` đang cố định
  → đổi thành `ticks = sorted(r["alpha"].unique()); ax.set_xticks(ticks, [f"{t:g}" for t in ticks])`
  để 0.1 và 0.3 hiện trên trục.

**Quyết định bạn phải chốt cùng nhóm** (vai trò "C quyết định con số nào vào báo cáo"):
B đề xuất giữ quy tắc đã định trước — chọn theo seed 42 (capped α=10) — và báo cáo kèm
bảng 4 seed, ghi rõ ba cấu hình đầu **không phân biệt được**. Mình khuyên đồng ý: đổi
quy tắc sau khi thấy kết quả là chọn hậu nghiệm, hội đồng sẽ bắt bẻ.

Câu kết luận RQ1 (điền lại bằng số trên splits chung):

> Trên tập kiểm định, ba cách dùng giờ chơi (log, capped) và tín hiệu nhị phân cho
> nDCG@10 chênh nhau dưới hai độ lệch chuẩn theo seed — tức là **giờ chơi không cải
> thiện** so với nhị phân; riêng hàm tuyến tính kém hơn rõ (~10 độ lệch chuẩn). Tăng α
> làm coverage tăng đều nhưng nDCG đạt đỉnh ở α=10 rồi giảm: đánh đổi chính xác/đa dạng.

---

## BƯỚC 4 — Chạy thử phân tích trên VALID (việc 4, 5, 6)

```bash
# Hai phân tích cơ bản (thiên lệch phổ biến + đọc thử 5 user)
python -m src.eval.run_basic_analysis --data data --split valid \
       --knn-k 200 --scheme capped --alpha 10

# RQ3 + độ rộng sở thích + 4 hình (vào reports/figures/valid/)
python -m src.eval.run_analysis --data data --split valid \
       --knn-k 200 --scheme capped --alpha 10
```

(Đổi `capped/10` nếu buổi chốt ra cấu hình khác.)

Đọc kết quả theo thứ tự này:

1. **Đọc thử 5 user** trước mọi con số. Soi: gợi ý có giống hệt nhau giữa các user
   không (→ lỗi), có toàn DLC/soundtrack của game vừa chơi không, tên game có khớp
   `app_id` không (→ lỗi ánh xạ của A).
2. **Thiên lệch phổ biến:** B đã đo WMF dồn 99,9% gợi ý vào nhóm phổ biến. So ba mô
   hình với cột "tỷ lệ trong train". Đây là câu trả lời cho câu hỏi hội đồng dễ hỏi
   nhất: *"mô hình tốt nhất có chỉ gợi ý game phổ biến không?"*
3. **RQ3:** in ra số game mới trong test. Nếu nhóm "game mới" có rất ít game/tương tác
   (vài chục) → ghi số lượng vào bảng, kết luận phải dè dặt. Với WMF/ItemKNN, game
   phát hành sau mốc cắt gần như không có tương tác trong train → điểm ≈ 0. **Đó là
   kết quả đúng**, chính là lý do RQ3 tồn tại.
4. **Độ rộng sở thích:** kiểm tra giả thuyết "nhóm hẹp nDCG cao, novelty thấp".

### RQ3 khi content-based của A chưa xong

Theo bảng rủi ro của tài liệu: *"C chấm RQ3 chỉ với WMF và ItemKNN; kết luận hẹp lại
nhưng vẫn có"*. `run_analysis.py` đang làm đúng điều đó. Nhắn A hỏi hạn chót; khi A
xong `ContentBased` (đúng giao diện `fit`/`recommend`), chỉ cần thêm vào
`run_analysis.py`:

```python
from src.content.content_based import ContentBased
cb = ContentBased(items); cb.fit(fit_df, confidence=None)
rq3 = rq3_table({"WMF": wmf, "ItemKNN": knn, "ContentBased": cb}, fit_df, target, items, cutoff_ts)
```

Thử trên `data_fake` trước (39 game mới) — nếu content-based không thắng rõ ở nhóm
game mới trên dữ liệu giả thì lỗi nằm ở code của A.

---

## BƯỚC 5 — Khóa số liệu: chạy TEST đúng một lần (ngày 21)

Chỉ làm **sau khi** B đã chạy `--stage test` cho RQ1 và nhóm đồng ý không chạy thêm gì.

```bash
python -m src.eval.run_main --data data --split test --models pop,knn,wmf \
       --knn-k 200 --scheme capped --alpha 10
python -m src.eval.run_analysis --data data --split test \
       --knn-k 200 --scheme capped --alpha 10
```

`--split test` tự học lại trên **train+valid** và dùng `cutoff_valid` cho RQ3 (quyết
định đã chốt trong `fit_and_target`).

Đóng băng:

```bash
mkdir -p reports/final
cp results/table_main_test.csv results/runs.csv reports/final/
cp -r reports/figures/test reports/final/figures
git rev-parse HEAD > reports/final/COMMIT.txt
```

Từ đây **mọi bảng trong báo cáo và slide chỉ lấy từ `reports/final/`**. Ai muốn chạy
thêm phải hỏi bạn.

Lưu ý `.gitignore` đang chặn `reports/figures/*` và `results/*`. `reports/final/` thì
commit được — nên commit nó để báo cáo và slide có một nguồn số duy nhất.

---

## BƯỚC 6 — Viết và biên tập (ngày 22–28)

Phần bạn viết (theo `reports/README.md`):

| Chương | Nội dung chính | Lấy số từ |
|---|---|---|
| Giới thiệu | bài toán top-N (không có rating 1–5), câu hỏi xuyên suốt, RQ1/RQ3 | — |
| Giao thức đánh giá | chia theo thời gian 80/10/10; xếp hạng **toàn catalog**, không lấy mẫu negative; loại game đã có; 5 độ đo với định nghĩa trong `src/eval/README.md`; chọn trên valid, test một lần, học lại train+valid | `maps.json` |
| Kết quả | bảng 3 mô hình; RQ1 (hình 1 + bảng 4 seed của B); RQ3 (bảng 2×2 hoặc 2×3); 3 phân tích | `reports/final/` |
| Kết luận + hạn chế | 4 hạn chế trong `reports/README.md`; hướng phát triển: BPR, lai ghép, đồ thị, tín hiệu âm | — |

Sau đó biên tập toàn bộ: thống nhất ký hiệu (`c_ui`, `x_u`, `y_i`, α), đánh số
bảng/hình, giọng văn; ghép slide (B làm phần mô hình, bạn phần kết quả).

**Năm câu hội đồng sẽ hỏi phần của bạn** — chuẩn bị câu trả lời có số:

1. Vì sao không RMSE? → không có rating; bài toán là xếp hạng.
2. Vì sao chia theo thời gian? → chia ngẫu nhiên rò rỉ tương lai vào train.
3. k-core có làm đẹp kết quả không? → có, loại user thưa nhất; đã ghi ở hạn chế; nêu
   số user/game trước–sau lọc.
4. Mô hình tốt nhất có chỉ gợi ý game phổ biến? → trả lời bằng bảng thiên lệch phổ
   biến + coverage + novelty.
5. Vì sao chỉ 3 mô hình CF? → đi sâu một câu hỏi về tín hiệu thay vì nhiều mô hình hời hợt.

---

## Thứ tự ưu tiên nếu thiếu thời gian

Hôm nay ≈ ngày 20 của lịch (bắt đầu 19/11), tức đang trễ khoảng một tuần ở phần dữ
liệu thật. Nếu phải cắt:

1. **Không được cắt:** bước 1 (kiểm tra dữ liệu), bảng 3 mô hình test, RQ1, RQ3 (dù
   chỉ WMF + ItemKNN), thiên lệch phổ biến.
2. **Cắt được:** độ rộng sở thích (chuyển thành 1 đoạn ngắn), đọc thử 5 user (đưa
   vào phụ lục).
3. **Không làm thêm:** RQ2, MMR — để ở hướng phát triển.
