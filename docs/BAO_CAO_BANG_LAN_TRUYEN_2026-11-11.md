# Bảng coin thứ cấp trong Terra và SVB (RQ3, mô tả) — 2026-11-11

Nhãn: **post-hoc, mô tả**. Không train lại. Script: `research/post_hoc_tables/contagion_secondary.py` (mới; `event_study.py` và `train_v2/` không sửa). Kết quả: `research/post_hoc_tables/out/contagion_secondary.csv`, `contagion_onset_lag.csv`. Người làm: Claude (tự rà soát, chưa có người độc lập).

Kiểm tra: 16 hàng của coin chính (UST, USDC; M0_dir, M2) khớp từng cột với `event_study.csv` cũ (0 lệch).

## 1. Độ trễ onset (nhãn 1% down, lấy từ OOF)

| Sự kiện | Coin chính | Coin thứ cấp | Onset chính | Onset thứ cấp | Trễ |
|---|---|---|---|---|---|
| Terra (fold loeo_c24) | UST | USDT | 2022-05-09 14:00 | 2022-05-12 06:00 | 64 giờ |
| SVB (fold loeo_c26) | USDC | DAI | 2023-03-11 01:00 | 2023-03-11 03:00 | 2 giờ |

## 2. Ô down 24h, FPR 1% (24 hàng dương mỗi coin)

| Sự kiện | Coin | Mô hình | Lead đầu tiên (giờ) | Hàng dương bắt được | Cảnh báo giả 7 ngày (trên 144 giờ) |
|---|---|---|---|---|---|
| Terra | UST | M0_dir | 24 | 24/24 | 21 |
| Terra | UST | M2 | 24 | 24/24 | 53 |
| Terra | UST | M5a | không có | 0/24 | 20 |
| Terra | **USDT** | M0_dir | 14 | 14/24 | 0 |
| Terra | **USDT** | M2 | 17 | 16/24 | 0 |
| Terra | **USDT** | M5a | không có | 0/24 | 0 |
| SVB | USDC | M0_dir | 4 | 4/24 | 0 |
| SVB | USDC | M2 | 4 | 4/24 | 0 |
| SVB | USDC | M5a | 3 | 3/24 | 0 |
| SVB | **DAI** | M0_dir | 3 | 3/24 | 0 |
| SVB | **DAI** | M2 | 3 | 3/24 | 0 |
| SVB | **DAI** | M5a | 2 | 2/24 | 0 |

Ô down 6h (6 hàng dương) và FPR 5%: xem CSV. Cùng xu hướng; ở Terra, M5a bắt USDT 1/6 hàng, lead 1 giờ.

## 3. Đọc kết quả

**Được nói:**
- DAI mất neo 2 giờ sau USDC (nhãn 1%); cả ba mô hình đều có cảnh báo trước onset của DAI, nhưng chỉ sớm 2–3 giờ (3–5 giờ ở FPR 5%), và chỉ bắt 2–4 trên 24 hàng dương.
- USDT mất neo 64 giờ sau UST; M0_dir và M2 cảnh báo sớm 14–17 giờ trước onset của USDT, M5a không cảnh báo trong cửa sổ 24 giờ.
- Trả lời giả thuyết đề bài ở mức mô tả: **thứ tự thời gian phù hợp** với việc DAI/USDT bị kéo theo sau USDC/UST.

**Không được nói:**
- "USDC truyền sang DAI" hay "UST truyền sang USDT" như quan hệ nhân quả. Bảng không tách được tác động của coin chính khỏi việc coin thứ cấp tự trôi giá.
- M0_dir chỉ dùng độ lệch giá của chính coin đó, nên cảnh báo của M0_dir ở DAI/USDT không chứa thông tin từ USDC/UST. Chỉ M2/M5a có thể dùng tín hiệu chéo, và ta chưa kiểm xem chúng có dùng không.
- Dùng M5a làm bằng chứng cho lan truyền ở Terra: UST bị cô lập trong đồ thị (không có cạnh từ UST), và M5a bắt 0/24 hàng của UST ở ô 24h.
- Cột `n_fa_7d_other_coins` của coin thứ cấp: cửa sổ 7 ngày của USDT chứa giai đoạn UST đang sập (nhãn y=0 sau onset), nên số này bị nhiễm; không dùng.
- Đây là 2 sự kiện, 1 fold mỗi sự kiện, 1 seed, không có khoảng tin cậy.

## 4. Hạn chế

- Lead time chỉ tính trong 24 giờ trước onset (theo `event_study.py`).
- Ngưỡng θ do pipeline chọn trên fold validation; không điều chỉnh sau khi thấy kết quả.
- Chưa dùng dữ liệu pool Curve (UST-3CRV) để kiểm lan truyền; đó là bước tùy chọn sau.
