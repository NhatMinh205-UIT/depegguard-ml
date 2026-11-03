# graph/ — RQ3 đồ thị lây lan (Thành viên 3)

SPEC §12.

## Phạm vi
- Dựng đồ thị 7 node (coin); cạnh `shared_pool`, `collateral_exposure`, `lending_link` từ dữ liệu pool/Aave/Maker đã có.
- RQ3-E1: baseline XGBoost từng coin, không dùng láng giềng.
- RQ3-E2: GraphSAGE và GAT 2 tầng (static).
- RQ3-E3: event study Terra và SVB (lead time node thứ cấp, ΔRecall@1%FPR).
- RQ3-E5: GNNExplainer / attention. Dynamic graph chỉ khi static xong.

## Làm ngay được (không cần dữ liệu thật)
1. Danh sách cạnh dạng bảng; **mỗi cạnh ghi nguồn** (pool nào, thị trường nào, file nào). Cạnh không có nguồn thì không đưa vào.
2. Test cấu trúc đồ thị: 7 node, không cạnh tự vòng ngoài ý muốn, đối xứng đúng nơi cần.
3. Test không rò rỉ qua láng giềng: đặc trưng láng giềng tại t chỉ dùng thông tin ≤ t.

## Lưu ý
RQ3 chỉ có ~14 sự kiện từ 2021 trở đi nên kết luận phần lớn mang tính định tính (SPEC §19). Không tuyên bố mạnh hơn dữ liệu cho phép.
`torch_geometric` trên Windows: kiểm tương thích trước khi cài (README gốc, mục 3).
