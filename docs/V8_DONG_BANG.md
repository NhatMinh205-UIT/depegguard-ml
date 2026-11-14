# V8 — ĐÓNG BĂNG THÍ NGHIỆM AI/ML (tag `freeze-ai-ml-2026-11-24`) — bản Two-Tier

Chạy trong PowerShell, tại `E:\BlockChains\depegguard-ml`. Chạy tuần tự, đọc kết quả từng bước; nếu bước nào khác mô tả thì dừng và gửi log cho tôi.

**Cấu trúc 2 tầng**
- Tầng 1 (xác nhận, bị khoá bởi tag): `train_v2/`, `scripts/`, cấu hình, run1, các báo cáo S0–S8/R1–R5, khai báo cạnh bị loại (`docs/EDGE_KINDS_EXCLUDED_2026-11-14.md`) và kế hoạch hậu kiểm (`docs/PLAN_POST_FREEZE_2026-11-14.md`, đăng ký trước khi chạy script 3–4).
- Tầng 2 (hậu kiểm mở rộng, commit RIÊNG sau tag): `research/post_freeze/` và `docs/figures/post_freeze_*.png`. Mọi kết quả ở đây gắn nhãn "Hậu kiểm mở rộng sau đóng băng (Post-freeze Exploratory / Sensitivity Check)".

**Về edges.py:** KHÔNG sửa. `config_sha256` nhúng `GE.EXCLUDED` và `code_tree_sha256` băm mọi `.py` trong `train_v2/`; sửa edges.py làm hai mã băm của run1 mất hiệu lực. Khai báo 3 loại cạnh bị loại (swap_flow, bridge_flow, common_holder) nằm trong tài liệu ngoài phạm vi băm.

## 0. Dọn tệp khoá git mà phiên của tôi để lại
```powershell
cd E:\BlockChains\depegguard-ml
Remove-Item .git\stale-index-lock-20261113 -ErrorAction SilentlyContinue
Get-ChildItem .git -Filter "*lock*"      # phải không còn gì
```

## 1. Kiểm trước khi commit
```powershell
git rev-parse --abbrev-ref HEAD          # phải là: main
git status --short
python -c "from train_v2.pipeline import driver as D; print(D.run_identity()['code_tree_sha256'])"
```
Hash phải đúng `faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1`. **Khác là dừng.**
(Tôi đã kiểm trên bản sao của tôi sau khi thêm toàn bộ `research/post_freeze/`: hash vẫn đúng như trên.)

## 2. Đưa vào vùng chờ: loại `research/post_freeze` và hình hậu kiểm
```powershell
Remove-Item docs\figures\reliability_down.png, docs\figures\reliability_up.png -ErrorAction SilentlyContinue
git add -A -- . ':(exclude)research/post_freeze' ':(exclude)docs/figures/post_freeze_*'
git diff --cached --name-only | Select-String -Pattern "post_freeze"     # phải KHÔNG in ra gì
git diff --cached --name-only | Select-String -Pattern "\.parquet$"     # phải KHÔNG in ra gì
git status --short | Measure-Object -Line
git diff --cached --stat | Select-Object -Last 1
```
Hai dòng `Select-String` mà in ra tệp nào thì dừng. `.gitignore` đã loại `*.parquet`, nên OOF không bị commit. Sau bước này `git status --short` còn đúng hai nhóm chưa theo dõi: `research/post_freeze/` và `docs/figures/post_freeze_*`.

## 3. Commit (xác nhận)
```powershell
git commit -m "freeze AI/ML: ket qua cuoi, bang diem 14 gia thuyet ban chot" -m "Dong bang tang xac nhan (confirmatory) cua toan bo thi nghiem AI/ML. Sau commit nay khong chay lai va khong ghi de run1; khong sua XY v4.10, train_v2/, scripts/, cau hinh." -m "- run1 giu nguyen la ket qua chinh, code_tree_sha256 faa404cf...00d5f7d1 khong doi" -m "- Post-hoc da chay: R1 (S6 6 seed, down+up), R2 (do dai su kien), R3 (SHAP/hoan vi down 6h), R4 (attention M5b), R5 (GNN trong so canh theo thoi gian, 48 lan huan luyen, cong G1-G4 dat), split ablation, do nhay nguong, co che lan truyen, event study P/R/F1" -m "- Bang diem ban chot: BANG_DIEM_GIA_THUYET_2026-11-13_FINAL.md" -m "- Khai bao 3 loai canh bi loai (swap_flow, bridge_flow, common_holder) o docs/EDGE_KINDS_EXCLUDED_2026-11-14.md; khong sua edges.py de giu config_sha256 va code_tree_sha256" -m "- Ke hoach hau kiem dang ky truoc: docs/PLAN_POST_FREEZE_2026-11-14.md" -m "- Hau kiem mo rong sau dong bang chi dat trong research/post_freeze/, commit rieng, gan nhan Post-freeze Exploratory / Sensitivity Check, khong thay doi ket qua chinh" -m "- Khong commit OOF parquet (tai tao duoc tu ma va seed)" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01Gzi92CQmEA5P1tPhA8jBqP"
```

## 4. Gắn tag
```powershell
git tag -a freeze-ai-ml-2026-11-24 -m "Dong bang tang xac nhan AI/ML. run1 code_tree_sha256 faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1, seed 20261103, XY v4.10 (xy_1h_candidate_v4_10_news_v1_2.parquet). 14/14 gia thuyet co ket luan. Sau tag nay chi cho phep hau kiem trong research/post_freeze/, gan nhan Post-freeze Exploratory / Sensitivity Check; khong sua run1, XY, train_v2."
git tag -n99 freeze-ai-ml-2026-11-24
```

## 5. Đẩy lên GitHub
```powershell
git push origin main
git push origin freeze-ai-ml-2026-11-24
```

## 6. Kiểm sau cùng
```powershell
git show --stat freeze-ai-ml-2026-11-24 | Select-Object -First 20
git status --short       # chỉ còn: ?? research/post_freeze/ và ?? docs/figures/post_freeze_*
python -c "from train_v2.pipeline import driver as D; print(D.run_identity()['code_tree_sha256'])"   # vẫn faa404cf...
```
Xong bước 6 là V8 (tầng 1) hoàn tất. Gửi tôi log bước 2, 3, 6.

## 7. (Sau khi chạy xong hậu kiểm) Commit tầng 2, riêng biệt
Chỉ làm sau khi đã chạy `rgcn_check` và `gnn_loso` trên máy bạn và đọc kết quả.
```powershell
git add research/post_freeze docs/figures/post_freeze_* docs/BANG_DOI_CHIEU_DO_THI_VOI_DE_2026-11-14.md docs/MINI_PROPOSAL_V2_EXPERIMENTAL_PLAN_2026-11-14.md
git diff --cached --name-only | Select-String -Pattern "train_v2|scripts/|XY|\.parquet$"    # phải KHÔNG in ra gì
git commit -m "post-freeze: hau kiem mo rong (canh bao gia/thang, SHAP cuc bo, R-GCN, LOSO GNN)" -m "Hau kiem mo rong sau dong bang (Post-freeze Exploratory / Sensitivity Check). Khong thay doi run1, XY v4.10, train_v2/. Gate tai lap run1 xem research/post_freeze/*/repro_check.json va CELL_DONE.json." -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01Gzi92CQmEA5P1tPhA8jBqP"
git push origin main
```
Không di chuyển tag. Tag vẫn trỏ commit tầng 1.

## Ghi chú
- Tên tag giữ đúng tên đã đăng ký (`freeze-ai-ml-2026-11-24`) dù tạo sớm hơn ngày đó.
- Script 1 (cảnh báo giả/tháng) và 2 (SHAP cục bộ) đã chạy trước khi tôi viết `PLAN_POST_FREEZE`; điều này được khai trong §0 của plan. Script 3 (R-GCN) và 4 (LOSO GNN) chưa chạy trên số thật tại thời điểm đăng ký.
- Repo DApp (`depegguard-dapp`) không nằm trong lần đóng băng này.
