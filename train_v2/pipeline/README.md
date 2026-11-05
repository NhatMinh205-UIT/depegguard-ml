# train_v2/pipeline — chạy TRAIN_V2 theo giai đoạn

Chạy bằng `scripts/run_train_v2.py` (xem docstring). 8 giai đoạn: S0_rule → S1_baselines → S2_single_source → S3_logo_ladder → S4_fusion → S5_sequence → S6_graph → S7_generalization.

Ràng buộc bằng mã (SPEC §15): giai đoạn k chỉ chạy khi k-1 có STAGE_DONE.json; giai đoạn đã xong không chạy lại; mã/config đổi giữa các giai đoạn của một run thì từ chối; chế độ thật cần GOLD_V1_APPROVED.md + config khớp code + manifest `--env` khớp, và cấm --quick/--n-boot/--days/--horizons.

Chưa triển khai: ô độ nhạy (0.5%/3%/duration), random split, SHAP/permutation, RQ3-E3/E5, ảnh reliability, tổng hợp SPEC §16.
