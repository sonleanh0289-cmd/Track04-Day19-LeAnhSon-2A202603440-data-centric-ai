# Báo cáo Bonus — Lab Ngày 19 (Data-Centric AI & Data Pipelines)

Báo cáo gồm cả hai phần bonus theo [rubric.md](../rubric.md):
1. **⭐ Nâng cao (5 điểm):** Huấn luyện mô hình **C (`v1 + đêm giả`)** và so sánh **A · B · C** trên tập test niêm phong (`TEST_SHA = f3abfce923b16c6c…`).
2. **Bài tập về nhà #2 (5 điểm):** Thay tín hiệu `bat_dinh` bằng tín hiệu không phụ thuộc vào hộp dự đoán (**độ tối của khung `255 − do_sang`**) và so sánh độ phủ phiên tối với chính sách **H** và **K** ở cùng ngân sách 60 suất.

---

## Phần 1 — ⭐ Đêm giả có thay được đêm thật không? (A · B · C)

### 1.1. Thiết lập thí nghiệm
- Cả ba mô hình dùng chung giao thức đã khóa (`giao_thuc_sha = d97bd3de86b17318…`: `yolo26n.pt`, 15 epoch trên GPU RTX 4060 CUDA, `imgsz=640`, `batch=16`, `seed=0`, `conf=0,25`, `iou_ghep=0,5`) và cùng tập test niêm phong (`234` khung / `24` phiên; lát tối `42` khung / `847` người / `10` phiên có người).
- **A (`D19-v1`)**: `542` khung train sạch (sau khi bỏ bản trùng, chia theo phiên, sửa `L05`, cách ly `L03` và `L07`).
- **B (`D19-v2`)**: `602` khung train = `v1` + `60` khung thật chọn từ `pool` theo chính sách **K** (tốn `60/60` suất gán nhãn, thêm `18` phiên mới trong đó có `23` khung thuộc `7` phiên tối thật).
- **C (`v1 + đêm giả`)**: `602` khung train = `v1` + `60` khung ảnh ban ngày trong `v1` được biến đổi bằng `lam_toi(gamma=2.2, he_so=0.45, nhieu=6.0)` (nguồn `aug`, có ghi `cha`, tốn `0` suất gán nhãn).

### 1.2. Kết quả trên tập test niêm phong

| Mô hình | Khung train | Suất gán | `mAP50` tất cả | `mAP50` sáng | `mAP50` tối | `recall` tối | `recall_nguoi` tối | `FP/khung` tối | `FP_nguoi/khung` tối |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A · `D19-v1`** | 542 | 0 | 0.288 | 0.291 | 0.273 | 0.316 | 0.282 | 20.595 | 9.214 |
| **B · `D19-v2`** | 602 | 60 | **0.306** | **0.306** | **0.306** | **0.359** | 0.290 | **18.381** | **9.048** |
| **C · `v1 + đêm giả`** | 602 | 0 | 0.298 | 0.302 | 0.281 | 0.357 | **0.309** | 22.833 | 11.048 |

### 1.3. Phân tích: vì sao đêm giả hỗ trợ được một phần nhưng **không thay được** đêm thật?
1. **Phần đêm giả làm được (miễn phí suất gán nhãn):** Vì `A (D19-v1)` đã cách ly `L07` (không còn phiên tối nào), việc bổ sung `60` khung `lam_toi` giúp `C` bớt bị "mù" ở cường độ sáng thấp: so với `A`, `C` tăng `recall_toi` (`0.316 → 0.357`, `+0.041`), tăng `recall_nguoi_toi` (`0.282 → 0.309`, `+0.027`) và tăng nhẹ `mAP50_toi` (`0.273 → 0.281`, `+0.008`).
2. **Lý do cốt lõi đêm giả không thay được đêm thật:**
   - **Khoảng cách miền quang học (domain gap):** `lam_toi` chỉ giảm độ sáng phi tuyến đồng đều trên toàn ảnh ban ngày, thêm sắc ám xanh và nhiễu Gaussian — hoàn toàn thiếu các đặc trưng vật lý của cảnh đêm thật (như quan sát trên `T0012`, `T0018`): nguồn sáng điểm gắt (đèn đường vàng/trắng, đèn pha/đèn hậu lóa), dải tương phản cục bộ cực lớn giữa vùng chói và vùng tối đặc, bóng đổ và phản chiếu mặt đường.
   - **Đánh đổi báo giả (False Positives) rất nặng:** Do không học được bối cảnh đêm thật, mô hình `C` phát hiện "rộng tay" hơn trong vùng tối khiến báo giả tăng vọt: `FP/khung` lát tối tăng từ `20.595` (A) lên **`22.833`** (`+2.238` so với A, cao hơn B tới **`+4.452` FP/khung**), và `FP_nguoi/khung` lát tối tăng từ `9.214` (A) lên **`11.048`** (cao hơn B `+2.000` FP người/khung). Hệ quả là chất lượng phát hiện tổng hợp **`mAP50_toi` của C (`0.281`) kém xa B (`0.306`, chênh `−0.025`)**, và `mAP50_tat_ca` của C (`0.298`) cũng thấp hơn B (`0.306`).
   - **Thiếu đa dạng phiên và bối cảnh mới:** 60 khung của `C` chỉ lặp lại nội dung hình học của các phiên ban ngày sẵn có trong `v1`, trong khi 60 khung của `B` bổ sung `18` phiên độc lập mới (gồm `7` phiên đêm thật), vừa nâng `mAP50_toi` lên `0.306` vừa **giảm** đồng thời cả FP chung (`20.595 → 18.381`) lẫn FP người (`9.214 → 9.048`).
3. **Kết luận thực hành:** Tăng cường làm tối (`lam_toi`) chỉ nên dùng làm **bước bổ trợ (augmentation)** để cải thiện độ bền với cường độ sáng thấp khi ngân sách hạn hẹp; để cải thiện thật chất lượng phát hiện ban đêm (tăng `mAP50_toi` đồng thời kiểm soát báo giả), bắt buộc phải thu thập và gán nhãn **ảnh đêm thật từ nhiều phiên độc lập**.

---

## Phần 2 — Bài tập về nhà #2: Hàng chờ không phụ thuộc hộp dự đoán

### 2.1. Động cơ và thiết kế tín hiệu
Trong Phần 5, tín hiệu `bat_dinh` của chính sách **H** và **K** phụ thuộc vào các hộp dự đoán lớp `nguoi` của `M0` (`conf ≥ 0,25`). Điểm yếu cố hữu là khi `M0` không đề xuất người nào (`bat_dinh = None`) — xảy ra ở tới **`40/96` khung thuộc phiên tối (`41,7%`)** trong `pool` — nhánh xếp hạng bất định bỏ qua hoàn toàn khung đó dù ảnh vẫn có người (ví dụ `U0203`, `U0042`, `U0052` đều có 2 người thật).

Để khắc phục, ta thay `bat_dinh` bằng tín hiệu **không phụ thuộc vào hộp dự đoán của detector**: **độ tối của khung `255 − do_sang(anh)`** (tính trực tiếp từ kênh V của ảnh HSV 160×90, luôn xác định cho `100%` khung trong `pool`, chi phí gần như bằng 0 và không cần chạy mô hình). Ta so sánh 4 chính sách ở cùng ngân sách **`60` suất** (`seed = 0`):
- **H:** chỉ xếp theo `bat_dinh` của `M0` giảm dần (không trần phiên, không mẫu nền).
- **K:** `30%` mẫu ngẫu nhiên nền + `70%` theo `bat_dinh` giảm dần, trần `4` khung/phiên.
- **D0 (độ tối thuần):** chỉ lấy `60` khung tối nhất theo `255 − do_sang` (không trần phiên, không mẫu nền).
- **D1 (độ tối kết hợp):** `30%` mẫu ngẫu nhiên nền + `70%` theo `255 − do_sang` giảm dần, trần `4` khung/phiên (thay đúng một thành phần tín hiệu so với **K**).

### 2.2. Bảng so sánh trên toàn bộ `pool` (269 khung / 24 phiên, gồm 96 khung thuộc 9 phiên tối)

| Chính sách (ngân sách 60 suất) | Tổng phiên | Khung thuộc phiên tối | Phiên tối phủ được (/9) | Khung tối (`V < 70`) | Khung `M0 = 0` người | Max khung / 1 phiên | Tổng người GT *(kiểm hậu)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **H** (chỉ bất định M0) | 15 | 8 | 5 / 9 (55,6%) | 6 | 0 | 12 | 1.273 |
| **K** (kết hợp bất định M0, trần 4, 30% nền) | 18 | 23 | 7 / 9 (77,8%) | 17 | 6 | 4 | **1.610** |
| **D0** (chỉ độ tối `255 − V`, không trần) | 7 | **60** | 7 / 9 (77,8%) | **60** | 32 | 24 | 310 |
| **D1** (kết hợp độ tối `255 − V`, trần 4, 30% nền) | **18** | 34 | **9 / 9 (100%)** | 31 | **19** | **4** | 1.456 |

### 2.3. Nhận xét và đánh đổi
1. **Độ phủ phiên tối vượt trội của `D1`:** Khi thay `bat_dinh` bằng `255 − do_sang` nhưng giữ nguyên cấu trúc kết hợp (`30%` mẫu nền + trần `4` khung/phiên), **`D1` phủ trọn `9/9` phiên tối (`100%`)** trong `pool` với `34` khung thuộc phiên tối (`31` khung `V < 70`), vượt hẳn **K** (`7/9` phiên tối, `23` khung thuộc phiên tối) và **H** (`5/9` phiên tối, `8` khung), đồng thời vẫn giữ nguyên tổng độ đa dạng **`18` phiên** và bắt được **`19` khung điểm mù `M0 = 0` người** (gấp hơn 3 lần K).
2. **Tại sao trần mỗi phiên và mẫu nền vẫn bắt buộc ngay cả với tín hiệu độ sáng (`D0` vs `D1`):** Nếu chỉ xếp theo độ tối thuần không trần (**D0**), hàng chờ dồn tới **`24` khung vào một phiên** (chỉ phủ tổng cộng `7` phiên, thậm chí bỏ lọt `2/9` phiên tối còn lại), và vì nhiều khung tối nhất là đường vắng không có người nên tổng số người GT trong 60 khung sụt mạnh chỉ còn **`310` người** (so với `1.456` ở `D1` và `1.610` ở `K`).
3. **Đánh đổi giữa `D1` và `K`:** `D1` ưu tiên mạnh độ phủ cảnh đêm (`9/9` phiên tối, `34` khung phiên tối, không phụ thuộc detector hiện tại nên tránh vòng lặp thiên lệch của mô hình), đổi lại tổng số người GT thu được thấp hơn nhẹ so với `K` (`1.456` so với `1.610`, giảm `~9,6%`) vì không dùng tín hiệu đề xuất người của `M0`. Trong thực tế khi mục tiêu là vá lỗ hổng ban đêm (`recall_nguoi_toi`), **`D1` (hoặc kết hợp lọc/ưu tiên độ tối + trần phiên + mẫu nền)** là lựa chọn rất mạnh và không tốn chi phí suy luận trên kho `pool` lớn.
