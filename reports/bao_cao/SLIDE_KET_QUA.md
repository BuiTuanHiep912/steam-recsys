# Dàn ý slide — phần kết quả (C dựng)

> Mỗi slide một thông điệp, ghi ở dòng tiêu đề. Số lấy từ `reports/final/`. Khoảng 8 slide,
> ~6 phút trình bày.

---

### Slide 1 — Đánh giá thế nào để con số đáng tin

- Chia theo thời gian 80/10/10 (01/2021 → 12/2022), không chia ngẫu nhiên
- Xếp hạng **toàn bộ 13.984 trò chơi**, không lấy mẫu
- Chọn cấu hình trên kiểm định → học lại → chấm kiểm thử **một lần**
- 5 độ đo: nDCG, Recall, MRR **+ coverage, novelty** (để trả lời "có chỉ gợi ý game hot?")

*Nói:* "Mọi con số sau đây đi qua cùng một cổng đánh giá."

---

### Slide 2 — Mô hình đơn giản chính xác ngang mô hình phức tạp

Bảng 4.3 rút gọn (kiểm thử): nDCG@10 · Coverage@10

| | nDCG@10 | Coverage@10 |
|---|---|---|
| MostPopular | 0,016 | 0,2% |
| ItemKNN | 0,048 | **58%** |
| WMF | 0,046 | 12% |

*Nói:* "Cả hai gấp 3 lần ngưỡng sàn. Chính xác ngang nhau — nhưng ItemKNN dùng catalog gấp 5 lần."

---

### Slide 3 — RQ1: giờ chơi không giúp

Hình 4.1 (nDCG@10 theo α, 4 đường).

- Binary ≈ log ≈ capped (cách nhau < 2 độ lệch chuẩn qua 4 seed)
- Linear kém rõ — giờ chơi lệch: trung vị 15h, phân vị 99 là 586h
- **α mới là thứ quyết định**, không phải hàm của giờ chơi

---

### Slide 4 — RQ1: α là núm chỉnh chính xác ↔ đa dạng

Hai đường: nDCG@10 và coverage@10 theo α (binary).
- Coverage tăng đều: 2,8% → 19%; nDCG đỉnh ở α = 10 rồi giảm
- Dự đoán được ghi **trước** khi quét — và đúng

---

### Slide 5 — RQ3: "game mới" không phải lúc nào cũng mới

- Game phát hành sau mốc cắt nhưng **đã có review Early Access** (Vampire Survivors: 4.114 tương tác)
- Tách: 147 game mới có dữ liệu · **299 game cold-start thật** (10% tương tác kiểm thử)

---

### Slide 6 — RQ3: lọc cộng tác mù với game cold-start

Hình 4.2 (ba ô). Nhấn vào ô thứ ba:
- ItemKNN 0,0206 = xếp hạng cố định theo chỉ số 0,0206
- WMF 0,0196 — còn thấp hơn
- ⟨Content-based: chờ A⟩

*Nói:* "Chỉ so trong cùng một ô — cỡ catalog mỗi ô khác nhau."

---

### Slide 7 — Mô hình có chỉ gợi ý game phổ biến? Phần lớn là có

Hình 4.3. 189 game (1,4% catalog) nhận 60–75% gợi ý.
WMF gần như bỏ qua đuôi dài (2,4%); ItemKNN gấp 6 lần (14,3%).

---

### Slide 8 — nDCG cao ≠ gợi ý có giá trị

Hình 4.4. Người chơi chuyên một dòng: nDCG cao nhất (0,060), novelty thấp nhất.
Người chơi tạp: nDCG 0,032, novelty cao nhất.

*Nói:* "Mô hình đúng nhất khi đoán thứ người ta đằng nào cũng tìm thấy."

---

## Câu hỏi hội đồng — chuẩn bị sẵn (phần đánh giá)

| Câu hỏi | Trả lời ngắn |
|---|---|
| Vì sao không RMSE? | Không có điểm 1–5; bài toán là xếp hạng top-N |
| Vì sao chia theo thời gian? | Chia ngẫu nhiên rò rỉ tương lai; RQ3 cần mốc cắt |
| k-core có làm đẹp kết quả? | Có — 7,5 triệu → 161 nghìn người dùng. Ghi ở hạn chế 3 |
| Có chỉ gợi ý game phổ biến? | Slide 7 — 60–75%, đo bằng coverage và novelty |
| Vì sao chỉ 3 mô hình CF? | Đi sâu một câu hỏi về tín hiệu; 3 mô hình đủ: ngưỡng sàn, đối chứng đơn giản, mô hình duy nhất dùng được trọng số tin cậy |
| nDCG 0,048 có thấp quá không? | Xếp hạng toàn 14 nghìn game, không lấy mẫu; ngẫu nhiên chỉ ~0,0004. So sánh tương đối mới có nghĩa |
