# -*- coding: utf-8 -*-
"""make_summary.py — đọc out/ của run_split_ablation.py, kiểm cổng hợp lệ G1-G3, áp quy tắc diễn giải đã đăng ký (PLAN §4), ghi SUMMARY.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
meta = json.loads((out / "META.json").read_text(encoding="utf-8"))
res = pd.read_csv(out / "results_all.csv")
PRIMARY = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
f3 = lambda x: "n/a" if pd.isna(x) else f"{x:.3f}"  # noqa: E731

gates, bad = [], False
for d in sorted(p for p in out.iterdir() if p.is_dir()):
    rc = json.loads((d / "repro_check.json").read_text(encoding="utf-8")) if (d / "repro_check.json").is_file() else {}
    cc = json.loads((d / "control_check.json").read_text(encoding="utf-8")) if (d / "control_check.json").is_file() else {}
    for m, v in rc.items():
        if isinstance(v, dict) and "status" in v:
            ok = v["status"] == "REPRODUCED"
            gates.append((d.name, f"G1 tái tạo run1 {m}", v["status"], ok))
            bad |= (not ok) and not meta["synthetic"]
    for cs, v in cc.items():
        if isinstance(v, dict) and "status" in v:
            # AMENDMENT A1 (2026-11-09, SAU khi thấy dữ liệu thật): ngưỡng 1e-6 -> 1e-3 vì PR-AUC của eval_scoring phụ thuộc thứ tự hàng khi điểm trùng
            # (65% điểm của luật trùng nhau; xáo thứ tự hàng đã lệch ~2.5e-4). Bản tóm tắt với ngưỡng gốc: SUMMARY_strict_gate_1e-6_original.md
            ok = v["spread"] == v["spread"] and v["spread"] < 1e-3
            gates.append((d.name, f"G2 điều khiển M0_dir ({cs}), ngưỡng 1e-3 (A1)", f"độ lệch {v['spread']:.2e}", ok))
            bad |= not ok
gates.append(("toàn bộ", "G3 hash code train_v2 không đổi", str(meta["code_tree_unchanged"]), bool(meta["code_tree_unchanged"])))
bad |= not meta["code_tree_unchanged"]

L = []
L.append("# SUMMARY — Split ablation (post-hoc)\n")
L.append(f"> {meta['label']}\n")
if meta["synthetic"]:
    L.append("> **DỮ LIỆU GIẢ — chỉ kiểm đường ống, KHÔNG phải kết quả.**\n")
L.append(f"Tạo lúc {meta['created_utc']} · script sha256 `{meta['script_sha256'][:16]}…` · n_boot={meta['n_boot']}\n")
if bad:
    L.append("## ⚠ KẾT QUẢ KHÔNG HỢP LỆ — có cổng hỏng, không báo cáo các số bên dưới\n")
L.append("## 1. Cổng hợp lệ\n")
L.append("| Ô | Cổng | Trạng thái | Đạt |\n|---|---|---|---|")
for a, b, c, ok in gates:
    L.append(f"| {a} | {b} | {c} | {'✔' if ok else '✘'} |")

L.append("\n## 2. Cơ chế: tỷ lệ hàng dương của test có CÙNG sự kiện trong train\n")
L.append("| Ô | loeo | block | random |\n|---|---|---|---|")
for d in sorted(p for p in out.iterdir() if p.is_dir()):
    f = d / "same_event_leak.csv"
    if f.is_file():
        x = pd.read_csv(f)
        x = x[x["universe"] == "matchedU"].set_index("scheme")["same_event_leak_frac"]
        L.append(f"| {d.name} | {f3(x.get('loeo'))} | {f3(x.get('block'))} | {f3(x.get('random'))} |")

L.append("\n## 3. Kết quả trên tập chấm điểm chung U (so sánh được giữa các cách chia)\n")
for (b, h) in PRIMARY + [(b, h) for b, h in res[["base", "horizon"]].drop_duplicates().itertuples(index=False) if (b, h) not in PRIMARY]:
    sub = res[(res["base"] == b) & (res["horizon"] == h) & (res["universe"] == "matchedU")]
    if sub.empty:
        continue
    tag = "chính" if (b, h) in PRIMARY else "phụ"
    L.append(f"### {b} {h}h ({tag})\n")
    for cs in ("all", "5coin"):
        s = sub[sub["coin_scope"] == cs]
        L.append(f"**Phạm vi coin: {cs}**" + ("  _(có LUSD/FRAX — artifact thành phần, S8)_" if cs == "all" else "  _(bỏ LUSD, FRAX)_") + "\n")
        L.append("| Mô hình | Chia | hàng dương | cụm dương | tỷ lệ dương | PR-AUC [CI95] | lift | recall hàng@FPR1% | F1@FPR1% | lead trung vị (h) | power |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for m in sorted(s["model"].unique(), key=lambda z: (z == "M2", z)):
            for sc in ("loeo", "block", "random"):
                r = s[(s["model"] == m) & (s["scheme"] == sc)]
                if r.empty:
                    continue
                r = r.iloc[0]
                if "error" in r and isinstance(r.get("error"), str):
                    L.append(f"| {m} | {sc} | — | — | — | lỗi: {r['error']} | | | | | |")
                    continue
                L.append(f"| {m} | {sc} | {int(r['n_pos_rows'])} | {int(r['n_clusters_pos'])} | {f3(r['prevalence'])} | "
                         f"{f3(r['pr_auc'])} [{f3(r['pr_auc_lo'])}; {f3(r['pr_auc_hi'])}] | {f3(r['lift'])} | {f3(r['recall_rows_fpr1'])} | "
                         f"{f3(r['own_F1_fpr1'])} | {f3(r['lead_time_median_fpr1'])} | {r['power_status']} |")
        L.append("")

L.append("## 4. Phán quyết theo quy tắc đã đăng ký (PLAN §4) — M2, random so với LOEO\n")
verd = {}
for cs in ("all", "5coin"):
    row = []
    for (b, h) in PRIMARY:
        s = res[(res["base"] == b) & (res["horizon"] == h) & (res["universe"] == "matchedU") & (res["model"] == "M2") & (res["coin_scope"] == cs)]
        lo_r = s[s["scheme"] == "loeo"]
        ra_r = s[s["scheme"] == "random"]
        if lo_r.empty or ra_r.empty or "pr_auc" not in s or lo_r["pr_auc"].isna().any() or ra_r["pr_auc"].isna().any():
            v = "KHÔNG TÍNH ĐƯỢC"
        else:
            lo_r, ra_r = lo_r.iloc[0], ra_r.iloc[0]
            if ra_r["pr_auc_lo"] > lo_r["pr_auc_hi"]:
                v = "CLEAR"
            elif ra_r["pr_auc"] > lo_r["pr_auc"]:
                v = "DIRECTION_ONLY"
            else:
                v = "NOT_SUPPORTED"
            row.append((b, h, v, ra_r["pr_auc"], lo_r["pr_auc"], ra_r["power_status"]))
            continue
        row.append((b, h, v, np.nan, np.nan, ""))
    verd[cs] = row
    L.append(f"**Phạm vi {cs}**\n")
    L.append("| Ô | PR-AUC random | PR-AUC LOEO | Phán quyết | power |\n|---|---|---|---|---|")
    for b, h, v, pr, pl, pw in row:
        L.append(f"| {b} {h}h | {f3(pr)} | {f3(pl)} | {v} | {pw} |")
    vs = [r[2] for r in row]
    if all(v == "CLEAR" for v in vs):
        ov = "SUPPORTED"
    elif any(v == "CLEAR" for v in vs) or all(v == "DIRECTION_ONLY" for v in vs):
        ov = "PARTIAL"
    else:
        ov = "NOT_SUPPORTED"
    L.append(f"\n→ Kết luận chung phạm vi **{cs}**: **{ov}**" + (" (chỉ để tham khảo, không dùng lật kết luận)" if cs == "5coin" else "") + "\n")

L.append("## 5. Lưu ý đọc kết quả\n")
L.append("- Đây là phân tích post-hoc; không dùng để chọn mô hình. Không nói \"tốt hơn bài báo\".\n"
         "- Random-vs-LOEO lẫn khác biệt cỡ tập train. `block` không bắt buộc nằm giữa hai mức còn lại.\n"
         "- Phạm vi `all` chứa artifact thành phần LUSD/FRAX; phạm vi `5coin` thường INSUFFICIENT_POWER.\n"
         "- Số của Lee et al. không tái tạo được từ đây: nhãn của họ là ngưỡng vi mô (23–26% dương), dữ liệu hằng ngày.\n")
(out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
