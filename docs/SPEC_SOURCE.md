# Nguồn của SPEC trong repo

`TRAIN_V2_SPEC_PREREG_2026-11-02.md` là bản sao nguyên byte của `data_v2/reports/TRAIN_V2_SPEC_PREREG_2026-11-02.md` (SPEC r2, Minh duyệt 2026-11-03). Không sửa trong repo.

| Bản | SHA256 |
|---|---|
| SPEC r2 sao chép 2026-11-03 | `bd29d2c0993eff0430a38c82dcae1f7ccd26431740442a8791b9fc37e3c21f86` |

Kiểm: `python -c "import hashlib;print(hashlib.sha256(open('docs/TRAIN_V2_SPEC_PREREG_2026-11-02.md','rb').read()).hexdigest())"` (đã có `.gitattributes` giữ nguyên byte).

SPEC ghi các chỗ **FINAL SPEC sẽ bổ sung** (tên cột cụ thể, `feature_allowlist.json`, `train_v2_config.json` có hash). Khi Minh phát hành bản mới, bảng trên được thêm một dòng.
