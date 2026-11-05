# graph/ — RQ3 đồ thị lây lan (SPEC §12)

Trạng thái: **M5a GraphSAGE, M5b GAT và baseline per-coin XGBoost đã hiện thực, mới chạy trên dữ liệu GIẢ.** M5c không làm => `SKIPPED_INSUFFICIENT_POWER` (D13).
Bảng cạnh chờ Minh xác nhận (D14) trước khi chạy dữ liệu thật. RQ3-E3 (event study Terra/SVB) và RQ3-E5 (explainer) chưa làm.

## Thiết kế
- `edges.py`: mỗi cạnh có `kind`, hướng, **nguồn dữ liệu** (không nguồn => lỗi khi tạo). Có: `shared_pool` (DAI-USDC-USDT qua Curve 3pool/Uniswap; LUSD, FRAX qua metapool 3CRV),
  `collateral_exposure` (USDC -> DAI, một chiều), `lending_link` (Aave: DAI, USDC, USDT, USDe). `EXCLUDED` ghi các quan hệ có thật nhưng không có dữ liệu (vd. UST-3CRV) => UST là node cô lập.
  Tất cả `verified=False` (chưa đối chiếu XY thật). Không dùng tương quan cuốn chiếu làm cạnh.
- `gnn_models.py`: PyTorch thuần, ma trận kề dày (≤ 7 node), không cần `torch_geometric`. Mẫu = (coin c, giờ t); ảnh chụp đồ thị = mọi coin có hàng ĐÚNG giờ t; coin vắng bị che.
  Điểm = logit của node c sau 2 tầng. Khi fit, láng giềng chỉ gồm hàng thuộc TRAIN (không dùng đặc trưng vùng test). GAT lưu `mean_attention` (chẩn đoán, không phải nhân quả).
  Huấn luyện như M3: epoch cố định, không early stopping, tiền xử lý D9 (D13).
- `percoin_xgb.py`: RQ3-E1, mỗi coin một XGBoost (siêu tham số M2′), không láng giềng; coin < 5 dương trong train dùng mô hình gộp và ghi `fallback_coins_`.

## Test (`tests/`)
`test_edges.py`: nguồn, tự vòng, đối xứng/hướng, UST cô lập, loại trừ có lý do. `test_gnn_models.py` (cần torch): tất định, **đổi đặc trưng giờ t±1 không đổi điểm tại t**, đối chứng đổi láng giềng cùng giờ thì đổi,
láng giềng khi fit ⊂ train, node cô lập vẫn có điểm, LOEO > 3× prevalence. `test_percoin_xgb.py`.

RQ3 chỉ có ~14 sự kiện từ 2021 nên kết luận phần lớn định tính (SPEC §19).
