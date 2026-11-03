# Quy trình Git cho nhóm

## Một lần (Minh)

```powershell
cd D:\BlockChains\depegguard_ml
git init -b main
python scripts/scan_secrets.py
git add .
git status
git commit -m "Khung repo train_v2"
```

Xem `git status` trước khi commit: không được thấy `data/`, `outputs/`, `.env`, `*.parquet`. Sau đó tạo repo **private** trên GitHub (trống, không tick README/.gitignore), rồi:

```powershell
git remote add origin <địa-chỉ-repo>
git push -u origin main
```

Mời ba bạn vào repo với quyền Write (Settings → Collaborators). Nên bật bảo vệ nhánh `main` (Settings → Branches): bắt buộc PR.

## Mỗi người

```powershell
git clone <địa-chỉ-repo>
git switch -c feat/metrics-pr-auc
```

Tên nhánh: `feat/<khối>-<mô-tả-ngắn>` (ví dụ `feat/seq-dataset`, `feat/graph-edges`). Chỉ sửa trong thư mục của mình. Cần sửa thư mục người khác (nhất là `common/`) thì nhắn Minh.

Vòng lặp hằng ngày:

```powershell
git pull origin main
pytest
git add train_v2/metrics
git commit -m "metrics: PR-AUC + test điểm hoàn hảo"
python scripts/scan_secrets.py
git push -u origin feat/metrics-pr-auc
```

Rồi mở Pull Request trên GitHub vào `main`; điền checklist trong mẫu PR. Minh xem và gộp.

## Quy tắc

1. Không push thẳng `main`. Không `git push --force`.
2. Không commit: dữ liệu, `outputs/`, trọng số mô hình, `.env`, bất kỳ khóa nào. `git add` theo thư mục cụ thể, tránh `git add .` sau lần đầu.
3. Lỡ commit khóa/dữ liệu: dừng, báo Minh ngay. Xóa ở commit mới là chưa đủ, vì khóa vẫn nằm trong lịch sử; phải thu hồi khóa và dọn lịch sử.
4. Commit nhỏ, thông điệp nói rõ làm gì. Mỗi PR một khối việc.
5. `vendor/` không sửa. `pytest` kiểm SHA256 của file này; sửa là test đỏ.
6. Kết quả nặng (OOF, mô hình) đưa lên Drive, không lên Git. Chỉ bảng/báo cáo nhỏ vào `reports/`.
7. Bản chạy chính thức trên dữ liệu thật ghi git sha vào `train_v2_manifest.json` (SPEC §16): chỉ chạy từ `main` đã gộp, working tree sạch.
