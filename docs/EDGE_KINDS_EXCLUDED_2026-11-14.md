# Khai báo họ cạnh KHÔNG đưa vào đồ thị (bổ sung cho `EXCLUDED` trong `train_v2/graph/edges.py`) — 2026-11-14

**Vì sao khai báo ở đây mà không sửa `edges.py`:** `edges.py` nằm trong `train_v2/`, nơi `code_hash()` quét mọi tệp `.py` (cùng `scripts/`). Hơn nữa `EXCLUDED` được nhúng vào `build_config()` (`config.py` dòng 140: `excluded=list(GE.EXCLUDED)`), tức là vào `config_sha256`. Sửa `EXCLUDED` làm đổi **cả hai** mã băm của run1, và `ensure_run`/`load_config` sẽ từ chối (`RunError`/`ValueError`). Vì vậy khai báo nằm ở tệp tài liệu này (thư mục `docs/`; chỉ ba tệp tài liệu cố định trong `manifest.DOCS` được băm, tệp này không nằm trong đó).

Đề (Bài tập 10, Câu hỏi 03) đặc tả 6 loại cạnh. Đồ thị của đề tài (run1) có 3 họ (`KINDS = shared_pool, collateral_exposure, lending_link`). Ba họ còn lại:

| Họ cạnh của đề | Trạng thái | Lý do (chỉ nêu điều đã kiểm) |
|---|---|---|
| `swap_flow` (dòng swap giữa hai tài sản) | **Không làm thành cạnh** | Thông tin dòng swap đã nằm ở **đặc trưng cấp nút** nhóm A/B (`A_imb_*`, `B_flow_*`, ví dụ `B_flow_imb_1h`, `B_flow_swaps_24h`), nên không tách thêm cạnh riêng. Chưa thử biểu diễn nó như cạnh, nên không có kết luận về việc cạnh dòng swap có ích hay không. |
| `bridge_flow` (dòng bridge giữa các chain) | **Không làm** | XY v4.10 không có cột bridge, và nhóm không thu thập dữ liệu bridge trong khuôn khổ dự án. Chưa kiểm xem có nguồn công khai miễn phí theo giờ với `available_time ≤ t` hay không; vì vậy tài liệu này chỉ khẳng định "không thu thập", không khẳng định "không tồn tại nguồn". |
| `common_holder` (nhóm holder lớn giống nhau) | **Không làm** | XY v4.10 không có dữ liệu phân bổ holder/ví lớn; nhóm không thu thập. Như trên: không kiểm nguồn công khai. |

Hệ quả cho báo cáo: đồ thị là đồng nhất 7 nút, 3 họ cạnh; mã run1 gộp 3 họ vào một ma trận kề nhị phân (`edges.adjacency`). Câu hỏi 03 nhắc bridge ngay trong câu hỏi, nên đây là **giới hạn dữ liệu cần khai báo**, không phải hạng mục đã thử.

Tham chiếu: `docs/BANG_DOI_CHIEU_DO_THI_VOI_DE_2026-11-14.md` §1.
