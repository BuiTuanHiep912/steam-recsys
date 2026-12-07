# Chương 4. Giao thức đánh giá và kết quả

> Người viết: C. Mọi con số lấy từ `reports/final/` (khóa ngày 08/12/2026).

## 4.1. Chia dữ liệu theo thời gian

Sau tiền xử lý (chương 2), dữ liệu còn 2.919.144 tương tác dương của 161.457 người dùng
trên 13.984 trò chơi, trong khoảng 01/01/2021 – 30/12/2022. Dữ liệu được chia bằng
**hai mốc thời gian** sao cho tỷ lệ tương tác xấp xỉ 80/10/10 (Bảng 4.1).

**Bảng 4.1.** Ba tập dữ liệu.

| Tập | Khoảng thời gian | Tương tác | Người dùng | Trò chơi |
|---|---|---|---|---|
| Huấn luyện | 01/01/2021 – 07/08/2022 | 2.334.700 (80,0%) | 159.489 | 13.085 |
| Kiểm định | 08/08/2022 – 26/10/2022 | 291.434 (10,0%) | 95.089 | 11.551 |
| Kiểm thử | 27/10/2022 – 30/12/2022 | 293.010 (10,0%) | 99.637 | 11.361 |

Chia theo thời gian thay vì ngẫu nhiên vì hai lý do. Thứ nhất, chia ngẫu nhiên đưa
tương tác **tương lai** vào tập học: mô hình được học "trò chơi X đang lên" từ chính
những người sẽ được chấm, nên điểm số lạc quan hơn thực tế. Thứ hai, chia theo thời
gian mô phỏng đúng cách hệ thống được dùng — học từ quá khứ, gợi ý cho tương lai — và
là điều kiện để RQ3 có nghĩa: "trò chơi mới" chỉ định nghĩa được khi có một mốc cắt.

Hệ quả của cách chia: một phần người dùng trong tập được chấm không có trong tập học
(4,2% tương tác kiểm định, 3,6% tương tác kiểm thử). Những người này **vẫn được chấm**;
mọi mô hình trả về danh sách phổ biến cho họ (cơ chế dự phòng chung trong lớp cơ sở,
chương 3), nên điều kiện so sánh là như nhau.

## 4.2. Độ đo

Với mỗi người dùng $u$ có ít nhất một tương tác trong tập được chấm, gọi $T_u$ là tập
trò chơi đúng và $L_u^K$ là danh sách $K$ gợi ý. Năm độ đo được chốt từ ngày đầu và dùng
chung cho mọi mô hình (Bảng 4.2).

**Bảng 4.2.** Định nghĩa độ đo.

| Độ đo | Định nghĩa | Đo cái gì |
|---|---|---|
| nDCG@K | $\mathrm{DCG}/\mathrm{IDCG}$, $\mathrm{DCG}=\sum_{r=1}^{K} \frac{\mathbb{1}[L_u^K(r)\in T_u]}{\log_2(r+1)}$; IDCG xếp $\min(\lvert T_u\rvert,K)$ trò chơi đúng lên đầu | độ chính xác có tính vị trí — **độ đo chính** |
| Recall@K | $\lvert L_u^K \cap T_u\rvert / \min(\lvert T_u\rvert, K)$ | tỷ lệ trò chơi đúng được tìm thấy |
| MRR | $1/\text{hạng}$ của trò chơi đúng đầu tiên trong top-20; không trúng thì 0 | người dùng phải cuộn bao xa |
| Coverage@10 | số trò chơi khác nhau xuất hiện trong top-10 của **mọi** người dùng / $\lvert I\rvert$ | hệ thống dùng bao nhiêu phần catalog |
| Novelty@10 | trung bình $-\log_2\frac{\mathrm{pop}_i + 1}{\lvert U_{\text{train}}\rvert + 1}$ trên các gợi ý | gợi ý có ít người biết đến không |

nDCG, Recall và MRR lấy trung bình theo người dùng. Coverage tính trên toàn tập, không
lấy trung bình. Độ phổ biến $\mathrm{pop}_i$ đếm từ **tập học**, không dùng cột
`user_reviews` của Steam (là ảnh chụp năm 2023, dùng sẽ rò rỉ tương lai).

Hai độ đo cuối có mặt vì câu hỏi hội đồng dễ đặt ra nhất: *mô hình tốt nhất có phải
chỉ đang gợi ý trò chơi phổ biến không?* Ba độ đo đầu không trả lời được câu này.

Bộ độ đo được kiểm thử bằng một ví dụ tính tay trên giấy (`src/eval/test_metrics.py`)
trước khi dùng cho bất kỳ mô hình nào.

## 4.3. Quy tắc đánh giá

Bốn quy tắc áp dụng cho mọi con số trong chương này:

1. **Xếp hạng toàn catalog.** Không lấy mẫu 100 trò chơi âm như nhiều bài báo; lấy mẫu
   làm điểm số cao giả tạo và có thể đảo thứ hạng giữa các mô hình.
2. **Loại trò chơi đã tương tác** trong tập học khỏi danh sách gợi ý.
3. **Một cổng đánh giá duy nhất.** Mọi mô hình đi qua cùng hàm `run_eval`, cùng tập
   người dùng, cùng cách dựng $T_u$. Không mô hình nào tự tính nDCG.
4. **Chọn trên kiểm định, báo cáo kiểm thử một lần.** Mọi lựa chọn (số láng giềng của
   ItemKNN, hàm tin cậy và $\alpha$ của WMF) được đưa ra trên tập kiểm định. Sau đó mô
   hình được **học lại trên huấn luyện + kiểm định** và chấm tập kiểm thử đúng một lần.
   Mọi lần chạy được ghi vào `results/runs.csv` kèm siêu tham số và seed (42).

## 4.4. Kết quả chính: ba mô hình lọc cộng tác

Bảng 4.3 là bảng chính của báo cáo. Cấu hình của mỗi mô hình được chọn trên tập kiểm
định: ItemKNN dùng $k_{\text{nn}} = 200$ láng giềng (chương 3), WMF dùng cấu hình thắng
của RQ1 (mục 4.5).

**Bảng 4.3.** Kết quả trên tập kiểm thử (học trên huấn luyện + kiểm định).

| Mô hình | nDCG@10 | Recall@10 | nDCG@20 | Recall@20 | MRR | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|---|
| MostPopular | 0,0162 | 0,0266 | 0,0260 | 0,0581 | 0,0260 | 0,0017 | 4,09 |
| ItemKNN | **0,0480** | **0,0730** | **0,0615** | **0,1157** | **0,0692** | **0,5834** | **5,85** |
| WMF (capped, α = 10) | 0,0462 | 0,0717 | 0,0597 | 0,1145 | 0,0658 | 0,1158 | 5,75 |

Ba điểm đáng chú ý:

1. **Cả hai mô hình cá nhân hóa vượt MostPopular gần ba lần** trên mọi độ đo chính xác.
   Đây là điều kiện tối thiểu để tin vào pipeline: mô hình không vượt được ngưỡng sàn
   thì lỗi nằm ở code.
2. **ItemKNN và WMF chính xác ngang nhau.** Trên tập kiểm thử ItemKNN nhỉnh hơn
   (nDCG@10 0,0480 so với 0,0462), nhưng trên tập kiểm định thứ hạng ngược lại (WMF
   capped α = 10 đạt 0,0468, ItemKNN 0,0457). Chênh lệch nhỏ và đổi chiều giữa hai tập
   nên không thể khẳng định mô hình nào chính xác hơn.
3. **Khác biệt lớn nhất nằm ở coverage**: ItemKNN dùng tới 58,3% catalog trong top-10
   của mọi người dùng, WMF chỉ 11,6%. Hai mô hình chính xác gần như nhau nhưng gợi ý
   theo hai cách rất khác nhau — mục 4.7 phân tích điều này.

Với dữ liệu này, mô hình nhân tố ẩn **không** cho độ chính xác vượt trội so với một mô
hình láng giềng được chọn $k_{\text{nn}}$ cẩn thận, trong khi kém xa về coverage. Đó là
kết quả âm tính, và được báo cáo như vậy.

## 4.5. RQ1: giờ chơi có nên làm trọng số tin cậy?

WMF được chạy với bốn hàm biến đổi giờ chơi $f$ (chương 3) và sáu giá trị
$\alpha \in \{0{,}1;\ 0{,}3;\ 1;\ 10;\ 40;\ 100\}$, tổng 24 cấu hình. Dải ban đầu
$\{1, 10, 40, 100\}$ được mở rộng xuống dưới vì hàm linear đạt đỉnh ở biên $\alpha = 1$;
quy tắc "đỉnh ở biên thì mở rộng" được đặt **trước** khi quét. Mọi siêu tham số khác cố
định ($d = 64$, $\lambda = 0{,}05$, 20 vòng lặp).

**Bảng 4.4.** nDCG@10 của WMF theo hàm tin cậy và $\alpha$ (tập kiểm định, seed 42).
In đậm: đỉnh của mỗi hàm.

| Hàm $f$ | α = 0,1 | 0,3 | 1 | 10 | 40 | 100 |
|---|---|---|---|---|---|---|
| binary | 0,0366 | 0,0377 | 0,0399 | **0,0466** | 0,0461 | 0,0423 |
| log | 0,0379 | 0,0402 | 0,0441 | **0,0466** | 0,0401 | 0,0337 |
| linear | 0,0438 | **0,0451** | 0,0432 | 0,0324 | 0,0249 | 0,0195 |
| capped | 0,0378 | 0,0401 | 0,0440 | **0,0468** | 0,0406 | 0,0339 |

Hình 4.1 biểu diễn cùng số liệu.

![Hình 4.1](../final/figures/fig1_rq1_ndcg_alpha.png)

**Hình 4.1.** nDCG@10 theo α cho bốn hàm tin cậy (tập kiểm định).

Cấu hình thắng theo quy tắc đã định trước là **capped, α = 10**. Nhưng con số thắng cần
được đặt cạnh độ nhiễu. Chạy lại đỉnh của mỗi hàm với bốn seed (1, 2, 3, 42) cho:

**Bảng 4.5.** nDCG@10 tại đỉnh mỗi hàm, trung bình ± độ lệch chuẩn qua 4 seed (tập kiểm định).

| Hàm | nDCG@10 |
|---|---|
| binary (α = 10) | 0,04679 ± 0,00016 |
| capped (α = 10) | 0,04659 ± 0,00017 |
| log (α = 10) | 0,04641 ± 0,00018 |
| linear (α = 0,3) | 0,04489 ± 0,00016 |

**Trả lời RQ1.** Ba hàm đứng đầu — binary, capped, log — cách nhau dưới hai độ lệch
chuẩn và đổi thứ hạng khi đổi seed: **dùng giờ chơi làm trọng số tin cậy không mang lại
cải thiện đo được so với tín hiệu nhị phân.** Hàm linear kém hơn rõ rệt (khoảng mười
độ lệch chuẩn).

Ba quan sát giải thích kết quả này:

- **Thứ quyết định là α, không phải $f$.** Ngay cả binary — không dùng giờ chơi — tăng
  từ 0,0366 lên 0,0466 khi α đi từ 0,1 lên 10. Điều có ích là tăng trọng số của tương
  tác dương so với ô chưa quan sát; phân biệt giữa các tương tác dương thì không.
- **Linear hại vì giờ chơi lệch rất mạnh.** Trung vị là 15 giờ nhưng phân vị 99 là 586
  giờ. Với $f = h$, một vài trò chơi "cày" nhiều trăm giờ lấn át toàn bộ hồ sơ người
  dùng. Hàm log và capped nén đuôi này, và mất lợi thế khi α lớn vì khi đó cũng bắt đầu
  lấn át.
- **Log và capped gần như trùng nhau** ở mọi α: chỉ 11,6% tương tác vượt 100 giờ, và hàm
  ln đã nén phần đuôi đó, nên đặt trần gần như không thay đổi gì.

Một hệ quả phụ: ở cả bốn hàm, **coverage@10 tăng đơn điệu theo α** (binary: 0,028 →
0,193), trong khi nDCG đạt đỉnh ở α = 10 rồi giảm. α điều khiển một đánh đổi giữa chính
xác và đa dạng. Dự đoán này được ghi lại trước khi quét (chương 3).

Trên tập kiểm thử, WMF capped α = 10 đạt nDCG@10 = 0,0462 (Bảng 4.3).

## 4.6. RQ3: trò chơi mới phát hành

### Định nghĩa "trò chơi mới" cần tách làm hai

Kế hoạch ban đầu chia trò chơi thành *cũ* và *mới* theo ngày phát hành so với mốc cắt.
Khi chạy trên dữ liệu thật, định nghĩa này bộc lộ một vấn đề: nhiều trò chơi phát hành
sau mốc cắt **đã có đánh giá trong tập học**, vì Steam cho phép đánh giá trong giai đoạn
Early Access trước ngày phát hành chính thức (ví dụ *Vampire Survivors* có 4114 tương
tác huấn luyện dù phát hành sau mốc cắt). Với những trò chơi này, lọc cộng tác có dữ
liệu như bình thường.

Vì vậy trò chơi mới được tách thành hai nhóm (Bảng 4.6): **mới, có dữ liệu học** và
**mới, cold-start thật** (không có tương tác nào trong tập học). Chỉ nhóm sau mới là
đối tượng thật sự của RQ3.

**Bảng 4.6.** Cỡ các nhóm trò chơi (tập kiểm thử, mốc cắt 27/10/2022).

| | Cũ | Mới, có dữ liệu học | Mới, cold-start thật |
|---|---|---|---|
| Số trò chơi | 13.538 | 147 | 299 |
| Tương tác được chấm | 257.645 | 5.406 | 29.959 (10,2%) |
| Số người dùng | 91.975 | 5.074 | 21.957 |

### Hai mốc so sánh

Mỗi nhóm được chấm bằng cách xếp hạng **chỉ trong các trò chơi của nhóm đó**. Vì cỡ
nhóm khác nhau rất xa (13.538 so với 299), nDCG giữa các cột **không so được với nhau**:
một bảng xếp hạng ngẫu nhiên đạt 0,0004 ở nhóm cũ nhưng 0,0167 ở nhóm cold. Chỉ so các
mô hình **trong cùng một cột**.

Hai mốc được thêm vào mỗi cột:

- **Ngẫu nhiên**: điểm của một bảng xếp hạng vô nghĩa.
- **Thứ tự cố định theo chỉ số trò chơi**: mọi người dùng nhận cùng một danh sách sắp
  theo $i$. Mốc này cần vì trò chơi không có dữ liệu học được WMF và ItemKNN cho cùng
  điểm 0; khi hòa điểm, thứ tự rơi về chỉ số. Mô hình nào chỉ đạt bằng mốc này thì điểm
  của nó đến từ cách phá hòa, không phải từ mô hình.

### Kết quả

**Bảng 4.7.** nDCG@10 theo nhóm trò chơi (tập kiểm thử). Chỉ so trong cùng một cột.

| | Cũ | Mới, có dữ liệu học | Mới, cold-start thật |
|---|---|---|---|
| WMF | 0,0520 | **0,3051** | 0,0196 |
| ItemKNN | **0,0543** | 0,2424 | 0,0206 |
| Content-based | ⟨chờ A⟩ | ⟨chờ A⟩ | ⟨chờ A⟩ |
| *Ngẫu nhiên* | *0,0004* | *0,0319* | *0,0167* |
| *Thứ tự theo chỉ số* | *0,0039* | *0,0387* | *0,0206* |

![Hình 4.2](../final/figures/fig3_rq3.png)

**Hình 4.2.** nDCG@10 theo nhóm trò chơi, mỗi nhóm một trục riêng (tập kiểm thử).

Ở trò chơi cũ và trò chơi mới có dữ liệu học, lọc cộng tác vượt cả hai mốc từ khoảng 6 đến
hơn 100 lần. Ở **trò chơi cold-start thật, ItemKNN đạt đúng bằng mốc thứ tự cố định
(0,0206) và WMF còn thấp hơn mốc này (0,0196)**: lọc cộng tác không có bất kỳ tín hiệu
nào cho trò chơi chưa có tương tác. Điều này đúng như lý thuyết dự đoán, và kết quả
giống hệt trên tập kiểm định (ItemKNN 0,0168 = mốc thứ tự 0,0168).

**Trả lời RQ3.** ⟨Hoàn thiện khi có content-based: content-based có vượt rõ mốc 0,0206
ở cột cold-start thật không?⟩ Không phụ thuộc vào kết quả đó, nhóm cold-start thật
chiếm 10,2% tương tác kiểm thử — một phần không nhỏ nhu cầu mà lọc cộng tác hoàn toàn
không phục vụ được.

## 4.7. Phân tích 1: thiên lệch phổ biến

Catalog được chia thành ba nhóm, mỗi nhóm chiếm một phần ba số tương tác huấn luyện.
Vì phân bố rất lệch, nhóm *phổ biến* chỉ gồm 189 trò chơi (1,4% catalog), còn nhóm
*đuôi dài* gồm 13.033 trò chơi (93,2%). Bảng 4.8 cho biết gợi ý top-10 rơi vào đâu.

**Bảng 4.8.** Tỷ lệ gợi ý top-10 theo nhóm độ phổ biến (tập kiểm thử). Mốc so sánh:
mỗi nhóm chiếm 33,3% tương tác huấn luyện.

| Mô hình | Phổ biến (189 trò chơi) | Giữa (762) | Đuôi dài (13.033) |
|---|---|---|---|
| MostPopular | 100% | 0% | 0% |
| ItemKNN | 74,5% | 11,2% | **14,3%** |
| WMF | 60,5% | **37,1%** | 2,4% |

![Hình 4.3](../final/phan_tich/popularity_bias.png)

**Hình 4.3.** Gợi ý rơi vào nhóm trò chơi nào (tập kiểm thử).

> **Kết luận.** Cả hai mô hình cá nhân hóa đều dồn gợi ý vào 189 trò chơi phổ biến
> (60–75%, so với mốc 33%), nhưng lệch theo hai kiểu khác nhau. WMF kéo gợi ý về nhóm
> giữa và gần như bỏ qua đuôi dài (2,4%); ItemKNN chạm tới đuôi dài nhiều gấp sáu lần.

Cơ chế ở WMF đã được kiểm chứng (chương 3): điều chuẩn λ co ngắn vector của trò chơi ít
dữ liệu, nên chúng hiếm khi đạt điểm cao. Đây là câu trả lời có số liệu cho câu hỏi
*"mô hình tốt nhất có phải chỉ đang gợi ý trò chơi phổ biến không?"*: phần lớn là có,
và mức độ phụ thuộc vào họ mô hình nhiều hơn vào độ chính xác.

## 4.8. Phân tích 2: đọc thử gợi ý

Năm người dùng có lịch sử 5–30 trò chơi được chọn ngẫu nhiên (seed 42); lịch sử và
top-10 của ItemKNN và WMF được in cạnh nhau (`reports/final/phan_tich/sample_recommendations.txt`).
Phân tích này bắt lỗi nhanh hơn mọi độ đo: danh sách giống hệt nhau giữa người dùng,
tên trò chơi sai do lỗi ánh xạ chỉ số, hoặc toàn bộ là phần mở rộng của trò chơi vừa chơi.

Không phát hiện lỗi nào trong ba loại trên. Gợi ý nhìn chung hợp lý theo thể loại: người
chơi *Sekiro* và *God of War* nhận *Dark Souls III*, *Resident Evil Village*; người chơi
*RimWorld* và *Hotline Miami 2* nhận *Hotline Miami*, *Project Zomboid*. Hai quan sát
đáng ghi lại:

- Nhiều gợi ý là "kinh điển" phổ biến xuất hiện bất kể lịch sử (*Portal 2*,
  *Team Fortress 2*, *Half-Life 2*) — cùng hiện tượng với mục 4.7, nhìn ở mức từng người.
- Catalog chứa cả **phần mềm không phải trò chơi** (*Wallpaper Engine* được gợi ý cho
  một người chơi hành động). Lọc cộng tác không phân biệt được loại sản phẩm; bộ lọc hậu
  kỳ theo thẻ là hướng xử lý đơn giản.

## 4.9. Phân tích 3: độ rộng sở thích

Độ rộng sở thích của người dùng $u$ được đo bằng entropy của phân bố thẻ trong lịch sử
huấn luyện: $H(u) = -\sum_t \pi_t \ln \pi_t$, với $\pi_t$ là tỷ lệ thẻ $t$. Người dùng
được chia ba nhóm đều nhau theo $H(u)$.

**Bảng 4.9.** WMF theo nhóm độ rộng sở thích (tập kiểm thử).

| Nhóm | Số người dùng | Entropy TB | nDCG@10 | Novelty@10 |
|---|---|---|---|---|
| Hẹp | 32.361 | 3,60 | **0,0598** | 5,66 |
| Vừa | 32.360 | 4,10 | 0,0442 | 5,77 |
| Rộng | 32.360 | 4,44 | 0,0322 | **5,87** |

![Hình 4.4](../final/figures/fig4_breadth.png)

**Hình 4.4.** nDCG@10 và novelty@10 theo độ rộng sở thích (tập kiểm thử; trục phải
không bắt đầu từ 0).

> **Kết luận.** Mô hình phục vụ người chơi chuyên một dòng tốt hơn gần gấp đôi theo
> nDCG (0,0598 so với 0,0322), nhưng gợi ý cho họ cũng ít mới mẻ nhất. Mô hình đúng
> một cách tầm thường: đoán trúng thứ người dùng đằng nào cũng tìm thấy. **nDCG cao
> không đồng nghĩa với gợi ý có giá trị.** Kết quả giống trên tập kiểm định.

Cơ chế được dự đoán từ trước: với người dùng có lịch sử tập trung, vector $x_u$ bị kéo
về một vùng hẹp của không gian ẩn, điểm gợi ý trở thành độ giống với vài trò chơi đó, và
mô hình thoái hóa thành đo độ giống trò chơi.

Hai giới hạn khi đọc bảng này:

- Entropy tương quan với độ dài lịch sử (Spearman 0,68 trên tập kiểm định): người dùng
  "rộng" thường cũng là người có nhiều trò chơi hơn. Một phần khác biệt có thể đến từ độ
  dài lịch sử chứ không chỉ từ độ rộng sở thích.
- 41% tương tác huấn luyện rơi vào trò chơi **không có thẻ** trong dữ liệu gốc (gồm 150
  trong 200 trò chơi phổ biến nhất, ví dụ *Apex Legends*, *Cuphead*). Entropy chỉ tính
  được trên phần lịch sử có thẻ.

## 4.10. Tóm tắt chương

| Câu hỏi | Trả lời |
|---|---|
| Mô hình nào chính xác nhất? | ItemKNN và WMF ngang nhau (kiểm thử 0,0480 / 0,0462, kiểm định đảo chiều); cả hai ≈ 3× MostPopular. ItemKNN coverage gấp 5 lần |
| RQ1: giờ chơi có giúp? | Không. Binary, log, capped không phân biệt được; linear hại. α mới là yếu tố quyết định |
| RQ3: trò chơi mới? | Lọc cộng tác không có tín hiệu với 299 trò chơi cold-start thật (= mốc thứ tự cố định). ⟨Content-based: chờ A⟩ |
| Chỉ gợi ý trò chơi phổ biến? | 60–75% gợi ý rơi vào 1,4% catalog. WMF gần như bỏ qua đuôi dài; ItemKNN đa dạng hơn nhiều |
| Phục vụ ai tốt nhất? | Người chơi chuyên một dòng — nhưng bằng những gợi ý ít mới mẻ nhất |
