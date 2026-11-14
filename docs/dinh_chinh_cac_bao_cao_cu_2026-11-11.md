# ĐÍNH CHÍNH các phát biểu lỗi thời trong báo cáo cũ — 2026-11-11

Phạm vi: `bao_cao_ket_qua_train_v2_s0_s7_2026-11-07` (gọi tắt **R-S07**) và `bao_cao_post_hoc_train_v2_2026-11-07` (**R-PH**). Hai tệp này **không bị sửa thân** (R-S07 là bản ghi run1 ngày 07/11; số liệu trong hai tệp đúng với nguồn của chúng). Cái lỗi thời là **diễn giải** và **danh sách "chưa làm"**, vì các phân tích sau đó thay đổi cách đọc. Khi trích dẫn, dùng cột "Thay bằng". Bảng điểm hiện hành: `bang_diem_gia_thuyet_2026-11-11`.
Lý do không sửa trực tiếp bản trong project: công cụ ghi project phải ghi lại toàn bộ tệp, nên sửa tay hàng trăm dòng số liệu có nguy cơ gõ sai số. `chuan_bi_hop_nhom_train_v2` thì đã được viết lại có kiểm soát (P5).

Nguồn của các thay đổi: S8 + tính lại 5coin (08/11), split ablation (09/11), độ nhạy ngưỡng và event study (10/11), bảng lan truyền, LOGO 5coin, S6 với cạnh UST và P3 (11/11).

## R-S07
| Vị trí | Phát biểu cũ | Vì sao lỗi thời | Thay bằng |
|---|---|---|---|
| §0 "Kết quả chính" | "lift rõ … ở một ô duy nhất: up 24h … PR-AUC ≈ 0,64–0,67 so với 0,24" | Số đúng ở phạm vi `all`; ~72% hàng dương up 24h thuộc LUSD/FRAX; ở 5coin M2 0,002 vs M0_dir 0,010, không đủ lực ở 1% | "Ở `all`, M2 hơn M0_dir ở up 24h; ở 5coin không có bằng chứng (1%: không đủ lực; 0,5%: BỀN, M2 không hơn luật)" — báo cáo P3 |
| §0 bảng RQ1 | "Nhóm A và B … Trung bình" | LOGO 5coin: không nhóm nào có bằng chứng ở 4 ô đủ lực (A dương nhưng dưới MDE) | "A, B: tín hiệu ở `all`; ở 5coin chưa ủng hộ" — báo cáo LOGO 5coin |
| §0 bảng RQ3 | "thiếu phân tích sự kiện Terra/SVB" | Đã làm (10–11/11) | Bảng lan truyền + S6 cạnh UST: không bằng chứng đồ thị giúp; kết quả GNN nhạy seed |
| §4.2 mục 2, §7 mục 3, §8 | "so sánh có kiểm định với M0_dir chưa được tính" | Đã tính 07–08/11 | Báo cáo P3 (6 ô × `all`/5coin, n_boot 1000) |
| §4.7 mục 4, §5 RQ3, §8 | "Chưa làm: Terra/SVB, attention" | Terra/SVB đã làm; attention chưa | Bảng lan truyền; attention còn là giới hạn |
| §5 RQ1, §8 | "Chưa làm: SHAP/permutation; random split; ngưỡng 0,5%/3%" | Đã làm: SHAP down 24h (08/11), split ablation (09/11), ngưỡng (10/11) | S8, split ablation, độ nhạy ngưỡng. Đã làm thêm 11/11: độ dài n = 2h (BỀN), S6 đa seed. Còn chưa làm: độ dài 4h (XY không có nhãn), độ trễ tin, TFT, T-GNN, attention |
| §6 bảng độ tin cậy | "Cây hơn luật M0 và M0_dir ở up 24h — Khá" | như trên | "Chỉ ở `all`; không có bằng chứng ở 5coin" |
| §6 | "A và B mang thông tin — Trung bình" | như trên | "Chưa ủng hộ ở 5coin" |
| §8 "Việc chưa làm" cuối | "pool UST/USDe: chỉ cân nhắc nếu…" | Pool UST-3CRV đã thu và dùng ở S6 cạnh UST | UST được nối vào đồ thị (thăm dò, 11/11): vẫn không bằng chứng; thu thêm pool/XY v4.11: đề nghị đóng |

## R-PH
| Vị trí | Phát biểu cũ | Vì sao lỗi thời | Thay bằng |
|---|---|---|---|
| §1 nhận định | "Lift +0,13 đến +0,15 là lift *thực sự*, không ảo" | Dính artifact LUSD/FRAX | "Lift ở `all`; không giữ ở 5coin" |
| §2.1 | "Terra/UST là chiến thắng rõ nhất … lead 23 giờ" | Event study 10/11: luật có hướng cũng 24/24; M2 nhiễu hơn (53 vs 21 cảnh báo giả trong 7 ngày); 2 trong 4 coin của cụm là LUSD/FRAX | "Không có bằng chứng M2 cảnh báo sớm hơn luật ổn định qua 3 sự kiện" |
| §3 và §8 RQ3 | "Mô hình dự báo lan truyền ở SVB (bắt coin thứ cấp sớm)" | M0_dir (chỉ giá của chính coin) làm tương đương; không chứng minh truyền tín hiệu | Bảng lan truyền: "thứ tự thời gian phù hợp, mô tả, 2 sự kiện" |
| §5 và §8 "Phát hiện phụ" | "Loại cụm chỉ-LUSD: M2 hơn M0_dir rõ hơn (+0,17), mô hình học giá trị thật" | Tính lại 5coin (S8 §6): M2 0,067 vs M0_dir 0,195 ở down 24h; bốn cụm còn lại vẫn có hàng LUSD/FRAX của Terra/SVB | Mô tả, không bằng chứng; không dùng |
| §7, §10 | bảng "chưa làm", gợi ý `run2_exploratory` | Phần lớn đã làm (xem R-S07) | Kế hoạch chốt `ke_hoach_chot_aiml_2026-11-11` |
| §8 RQ1, RQ2 | "A và B mang hầu hết tín hiệu"; "cây hơn luật có hướng ở up 24h … còn trong walk-forward" | như trên | Bảng điểm giả thuyết (H1.1, H1.2, H2.2) |

## Còn đúng và dùng được
Quy trình đăng ký trước, kiểm tái lập, kết quả âm của fusion/TCN/LSTM/GNN, LOEO > walk-forward >> LOSO, hạn chế cỡ mẫu (8 cụm), ô 1h không diễn giải, cách đọc FA/tháng và lead trong R-PH §2.
