# Chương 6. Kết luận, hạn chế và hướng phát triển

> Cả ba cùng viết, C biên tập. Bản nháp của C ngày 08/12/2026 — A và B bổ sung bằng
> ghi chú `> [A]: ...`, `> [B]: ...`, không sửa trực tiếp.

## 6.1. Kết luận

Đồ án đặt câu hỏi: *cách định nghĩa tín hiệu học từ log hành vi ảnh hưởng thế nào đến
chất lượng gợi ý?* Trên 2,9 triệu đánh giá Steam, với giao thức chia theo thời gian và
xếp hạng toàn catalog, câu trả lời có bốn phần.

**Giờ chơi không làm tín hiệu tốt hơn.** Dùng giờ chơi làm trọng số tin cậy cho WMF —
dạng log hay có trần — không cải thiện được so với tín hiệu nhị phân; khác biệt nằm trong
độ nhiễu theo seed. Dùng giờ chơi tuyến tính còn làm hại. Thứ thực sự quyết định là
**α**, trọng số chung của tương tác dương so với ô chưa quan sát, và α điều khiển một
đánh đổi giữa chính xác và đa dạng. Bài học thiết kế: trước khi đưa một tín hiệu hành vi
"giàu" hơn vào mô hình, cần kiểm tra nó có mang thông tin mà tín hiệu nhị phân chưa có
không — ở đây thì không.

**Mô hình phức tạp hơn không chính xác hơn.** ItemKNN và WMF đạt độ chính xác ngang
nhau (nDCG@10 0,0480 và 0,0462 trên tập kiểm thử, thứ hạng đảo chiều trên tập kiểm
định), cả hai gấp khoảng ba lần MostPopular. Nhưng ItemKNN dùng tới 58% catalog trong
gợi ý, WMF chỉ 12%.

**Lọc cộng tác mù hoàn toàn với trò chơi cold-start.** Sau khi tách trò chơi Early
Access (đã có dữ liệu) khỏi trò chơi cold-start thật, lọc cộng tác chỉ đạt đúng bằng
một bảng xếp hạng cố định ở nhóm sau — tức không có tín hiệu nào. Nhóm này chiếm 10% tương
tác kiểm thử. ⟨Bổ sung kết quả content-based của A.⟩

**Độ chính xác cao không đồng nghĩa với gợi ý có giá trị.** 60–75% gợi ý rơi vào 1,4%
catalog. Mô hình phục vụ người chơi chuyên một dòng tốt nhất theo nDCG, nhưng bằng chính
những gợi ý ít mới mẻ nhất. Một hệ gợi ý chỉ được đánh giá bằng nDCG sẽ được tối ưu theo
hướng gợi ý thứ người dùng đằng nào cũng tìm thấy.

## 6.2. Hạn chế

1. **Tương tác là hành vi viết đánh giá**, không phải mua hay chơi. Kết luận chỉ áp dụng
   cho nhóm người dùng có viết đánh giá, vốn là thiểu số tích cực.
2. **Đánh giá hoàn toàn offline.** nDCG cao không bảo đảm người dùng thật sẽ bấm vào;
   gợi ý một trò chơi người dùng đã định mua được tính là "trúng" dù không tạo giá trị.
3. **Lọc 10-core loại chính nhóm người dùng thưa** mà hệ gợi ý cần phục vụ nhất: từ 7,5
   triệu người dùng chỉ còn 161 nghìn. Kết quả lạc quan hơn so với toàn bộ người dùng Steam.
4. **Không phân biệt được người chưa khám phá với người không muốn khám phá.** Cả hai để
   lại dấu vết giống hệt nhau trong log; phân biệt được cần tín hiệu chỉ có khi chạy trực
   tuyến.
5. **41% tương tác rơi vào trò chơi không có thẻ và mô tả** trong dữ liệu gốc, gồm phần
   lớn trò chơi phổ biến nhất. Điều này giới hạn phân tích độ rộng sở thích và
   content-based.
6. **Độ rộng sở thích tương quan với độ dài lịch sử** (Spearman 0,68); phân tích ở mục
   4.9 chưa tách được hai yếu tố này.
7. **Chỉ một seed cho tập kiểm thử.** Độ nhiễu theo seed được đo trên tập kiểm định
   (±0,00017); các khác biệt nhỏ hơn mức này trên tập kiểm thử không được diễn giải.

## 6.3. Hướng phát triển

Những hướng dưới đây được **chủ động để ngoài phạm vi** để đồ án đi sâu vào một câu hỏi
về thiết kế tín hiệu, thay vì trải mỏng trên nhiều mô hình.

- **BPR và các hàm mất mát xếp hạng.** Tối ưu trực tiếp thứ tự thay vì tái tạo ma trận;
  câu hỏi đáng thử là giờ chơi có giúp khi dùng làm trọng số lấy mẫu thay vì trọng số
  tin cậy.
- **Mô hình lai ghép** cho trò chơi cold-start: dùng content-based khi trò chơi chưa có
  tương tác, chuyển dần sang lọc cộng tác khi dữ liệu tích lũy. Kết quả RQ3 cho thấy
  nhóm cần phục vụ chiếm khoảng 10% tương tác.
- **Mô hình đồ thị** (LightGCN) để lan truyền tín hiệu tới trò chơi đuôi dài mà WMF bỏ qua.
- **Tín hiệu tiêu cực tường minh.** Dữ liệu có cả đánh giá "không giới thiệu"; đồ án chỉ
  dùng đánh giá tích cực. Phân biệt "đã chơi và không thích" với "chưa biết tới" là thông
  tin mà mọi mô hình ở đây đều đang bỏ phí.
- **Chuẩn hóa giờ chơi theo từng trò chơi** (RQ2): 10 giờ với một trò chơi ngắn và 10 giờ
  với một trò chơi nhập vai có ý nghĩa khác nhau. Kết quả RQ1 khiến hướng này kém hứa
  hẹn hơn dự kiến, nhưng chưa bị loại trừ.
- **Tái xếp hạng đa dạng hóa** (MMR) để giảm thiên lệch phổ biến mà không đổi mô hình.
