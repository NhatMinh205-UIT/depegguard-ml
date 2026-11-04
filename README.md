# DepegGuard — Train v2 (mã huấn luyện và đánh giá)

Mã cho giai đoạn huấn luyện của đề tài cảnh báo sớm depeg stablecoin (Bài tập 10: RQ1 nguồn dữ liệu tốt nhất, RQ2 đa nguồn so với đơn nguồn, RQ3 đồ thị lây lan). Căn cứ duy nhất: [`docs/TRAIN_V2_SPEC_PREREG_2026-11-02.md`](docs/TRAIN_V2_SPEC_PREREG_2026-11-02.md) (SPEC r2, Minh đã duyệt 2026-11-03). Repo này **không chứa dữ liệu**.

## Đọc gì trước (thành viên mới)

1. Mục 0 ngay dưới đây (luật cứng, 2 phút).
2. `docs/TASK_SPLIT.md` — ai làm khối nào, làm gì trước. Và `docs/SPEC_DECISIONS_2026-11-04.md` — các điểm SPEC chưa nói đã chốt thế nào (kèm số liệu: chỉ 8 cụm hệ thống và 14 hàng dương ở 1h từ 2021).
3. SPEC, chỉ phần liên quan khối của mình (bảng mục 1 chỉ rõ §). Cách đọc nhanh: §1 đầu vào đóng băng, §2 ô nhãn, §4A thang mô hình, §7 metric, §10 dữ liệu thiếu, §13 chia dữ liệu, §15 điều cấm. §19 nói rõ dữ liệu mạnh và yếu ở đâu; đọc để không tuyên bố vượt quá những gì dữ liệu cho phép.
4. README trong thư mục khối của mình.

SPEC là bản **đã chốt trước khi thấy kết quả** (pre-registration). Không sửa file này trong repo. Thấy SPEC sai hoặc thiếu thì ghi vào mô tả PR để Minh quyết; Minh sửa thì sửa ở bản gốc rồi cập nhật lại, kèm hash mới trong `docs/SPEC_SOURCE.md`.

### Nếu bạn dùng trợ lý AI
Đưa cho nó `AGENTS.md` (hoặc `CLAUDE.md`) và SPEC trước khi nhờ viết code. Hai file này tóm tắt luật mà AI hay vi phạm nhất: tune theo test, điền 0 cho dữ liệu thiếu, rò rỉ tương lai, chạy dữ liệu thật quá sớm, sửa file đóng băng. Người commit chịu trách nhiệm về code AI viết: phải đọc, chạy `pytest`, và có ca tiêm lỗi phải FAIL.

## 0. Trạng thái và luật cứng

**Chưa chạy huấn luyện trên dữ liệu thật.** Cần đủ ba điều kiện: Codex PASS cho E_news v1.2 / XY v4.10, FINAL SPEC (allowlist + config có hash), và `GOLD_V1_APPROVED.md` do Minh ký. Cho đến lúc đó chỉ viết code và unit test trên **dữ liệu giả**.

1. Không tune trên test. Scaler, imputer, calibration, `θ_alert`, `θ_rule` chỉ fit trên train (hoặc validation của fold).
2. Thiếu dữ liệu = `NaN`, không điền 0.
3. Fold dưới 10 mẫu dương: đánh dấu `INSUFFICIENT_POS`, không bỏ im lặng.
4. Không sửa: nhãn, dữ liệu, `vendor/` (mã đóng băng), kết quả C3. Không tuyên bố "tuning để tăng metric".
5. Cột loại khỏi mô hình: `A_cexdex_now_gap`, `A_cexdex_now_dev_abs`.
6. Lỗi hay bất thường: ghi vào mô tả PR và báo Minh, không sửa lặng lẽ.
7. Không bao giờ commit khóa API, khóa ví, `.env`, dữ liệu, trọng số mô hình.

Đầy đủ: `docs/TASK_SPLIT.md`.

## 1. Cấu trúc và người phụ trách

| Thư mục | Phụ trách | Nội dung | SPEC |
|---|---|---|---|
| `train_v2/common/` | Minh | interface, loader có kiểm hash, `make_folds`, allowlist/config FINAL, manifest, dữ liệu giả | §1, §13, §16 |
| `train_v2/classic/` | Minh | M0 rule, M1 Logistic, M2 LightGBM, M2′ XGBoost, S1–S6, ladder L0–L6 (RQ1) | §4, §4A, §5A–5E |
| `train_v2/fusion/` | Minh | early/late fusion, calibration, L5 vs L6 (RQ2) | §6 |
| `train_v2/metrics/` | Thành viên 1 | PR-AUC, Recall@FPR, lead time, ECE, cluster bootstrap, MDE, chọn `θ_alert` | §7–§9 |
| `train_v2/seq/` | Thành viên 2 | TCN, LSTM (TFT nếu còn thời gian) | §4A (M3), §6A |
| `train_v2/explain/` | Thành viên 2 | SHAP, permutation importance theo khối 24 giờ | §5C, §11 |
| `train_v2/graph/` | Thành viên 3 | đồ thị 7 node, GraphSAGE, GAT, event study Terra/SVB (RQ3) | §12 |
| `vendor/eval_protocol_v1/` | — | bản sao đóng băng `eval_scoring.py` (SHA256 được test kiểm) | — |
| `scripts/` | — | `check_env.py`, `scan_secrets.py` | — |
| `reports/` | cả nhóm | báo cáo nhỏ (md/json) được commit | — |
| `data/`, `outputs/` | — | **không commit**; chia sẻ qua Google Drive | — |

Minh giao ai làm Thành viên 1, 2, 3. Mỗi thư mục có `README.md` riêng (phạm vi, việc làm được ngay, bài test cần có). Đường dẫn SPEC `scripts/evaluation/train_v2/<x>` tương ứng `train_v2/<x>` ở repo này.

Giao diện giữa các khối nằm ở `train_v2/common/interfaces.py` (`load_cell`, `make_folds`, `Model.fit/predict_proba`, `evaluate`). Muốn đổi chữ ký thì báo Minh.

## 2. Cài đặt (Windows, PowerShell)

```powershell
git clone <địa-chỉ-repo> depegguard_ml
cd depegguard_ml
py -0
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py
pytest
```

- `py -0` liệt kê các bản Python đã cài. Dùng Python 3.11–3.13 nếu có; nếu chỉ có 3.14 thì thay `3.12` bằng `3.14` cho phần cổ điển và metrics, nhưng PyTorch có thể chưa có bản dựng sẵn cho 3.14.
- Nếu PowerShell chặn `Activate.ps1`: chạy một lần `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- `pandas` bị ghim `<3` có chủ ý: `eval_scoring.py` đóng băng sai âm thầm với pandas 3 (xem test `test_cluster_events_unit_safe`).
- `check_env.py` chỉ báo cáo, không sửa gì. `pytest` phải xanh trước khi bắt đầu việc.

## 3. PyTorch (chỉ cần cho `seq/` và `graph/`)

GPU RTX dòng 50 cần bản build CUDA 12.8 trở lên:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"
```

Phải in `True`. Với `graph/`, sau đó thử `pip install torch_geometric`; nếu lỗi tương thích, báo Minh trước khi thử cách khác.

## 4. Dữ liệu

Xem `docs/DATA_ACCESS.md`. Tóm tắt: file XY v4.10 (112 MB) chia sẻ qua Google Drive sau khi Codex PASS và có GOLD; chép vào `data/`, chạy `python scripts/check_env.py --hash`. Trước đó dùng dữ liệu giả.

## 5. Cách làm việc với Git

Xem `docs/GIT_WORKFLOW.md`. Tóm tắt: mỗi người một nhánh `feat/<tên>-<khối>`, không push thẳng `main`, mở PR, Minh gộp. Trước mỗi lần push chạy `python scripts/scan_secrets.py`.

## 6. Kiểm thử

```powershell
pytest                       # toàn bộ
pytest train_v2/metrics      # riêng một khối
```

Mỗi module cần ca PASS và ca **tiêm lỗi phải FAIL** (mẫu: `tests/test_skeleton.py`).
