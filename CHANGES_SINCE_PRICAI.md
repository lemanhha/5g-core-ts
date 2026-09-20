# V5G-Core-TS: Thay đổi kể từ bản nộp PRICAI (Weak Reject / 2× Borderline / Reject) đến hiện tại

Tài liệu này đối chiếu từng ý kiến của 4 reviewer PRICAI với các thay đổi thực tế đã đưa vào
`benchmark_5gc_forecasting.py`, `convert_boom.py`, `convert_ett.py`, phục vụ resubmission
sang IEEE ITAIC 2026.

## Tóm tắt điểm số PRICAI

| Reviewer | Điểm | Trọng tâm phản đối |
|---|---|---|
| R1 | Weak Reject (-1) | Đóng góp cốt lõi chưa rõ; EventAwareRidge chưa nằm trong router; Toto so sánh không công bằng; thiếu bảng tần suất chọn candidate |
| R2 | Borderline (0) | Novelty hạn chế; thiếu baseline mạnh, thiếu ablation, thiếu uncertainty quantification |
| R3 | Borderline (0) | Novelty hạn chế; Toto bị xử lý dấu bất công; nhiều candidate con không được báo cáo riêng |
| R4 | Reject (-2) | 12 major comments: novelty, positioning 5G Core quá mạnh so với bằng chứng, Toto không công bằng, subset BOOM quá nhỏ/không rõ cách chọn, ETT sai seasonal period, thiếu baseline hiện đại, thiếu ablation routing, thiếu per-series diagnostics, EventAwareRidge không thực sự tích hợp, synthetic event yếu, thiếu đo latency/memory, thiếu uncertainty |

## Bảng đối chiếu: Ý kiến reviewer → Thay đổi code

| # | Vấn đề (Reviewer) | Trạng thái | Thay đổi thực tế |
|---|---|---|---|
| 1 | **Toto bị clip âm→0 trong khi target có dấu** (R1 mục 3, R3 mục 2, R4 mục 3 — "one of my strongest experimental concerns") | ✅ Đã sửa | `Toto2Forecast.forecast()`: bỏ `max(0.0, ...)`, trả thẳng `float(value)`. Toto giờ được đánh giá cùng điều kiện sign-handling với V5G-Core-TS. |
| 2 | **EventAwareRidge được nêu là thành phần cốt lõi nhưng chưa nằm trong router; tuyên bố "contribution" không khớp implementation** (R1 mục 1, R4 mục 9) | ✅ Đã sửa | Thêm `_router_candidate_factories()`: khi dataset có covariates, router có thêm candidate `SignedEventAwareRidge` (Ridge có dùng covariates). `EventAwareRidge` vẫn giữ nguyên vai trò baseline độc lập (không bị xoá) để so sánh "router có event" vs "router không cần biết trước" vs "baseline event cứng". |
| 3 | **Thiếu 3 so sánh bắt buộc: Global-Best, Simple Ensemble, V5G-Core-TS** (R1 mục 1 — yêu cầu rõ ràng nhất của reviewer) | ✅ Đã sửa | Thêm class `GlobalBestForecast` (chọn 1 candidate cố định tốt nhất toàn dataset theo validation MAE tổng hợp) và `SimpleEnsembleForecast` (blend toàn bộ candidate, uniform hoặc weighted theo 1/ValMAE). Cả hai được thêm vào mọi bảng kết quả (BOOM, ETT, synthetic) qua `--include-global-best` / `--include-simple-ensemble`. |
| 4 | **Không biết router thực sự chọn candidate nào, tỉ lệ ra sao** (R1 mục 4, R3 mục 3, R4 mục 7 — yêu cầu "a simple ensemble... table reporting the number or proportion") | ✅ Đã sửa | Thêm `MetricRow.extra`, `candidate_selection_frequency()`, `write_candidate_frequency_csv()`, `print_candidate_frequency()`. Mỗi lần chạy sinh thêm `candidate_selection_frequency.csv` + mục "Candidate Selection Frequency" trong `benchmark_summary.md`. |
| 5 | **BOOM subset 32/128 series không rõ cách chọn, không reproducible, không rõ có đại diện không** (R4 mục 4 — "does not sufficiently explain the exact selection procedure... whether different deterministic subsets produce similar conclusions") | ✅ Đã sửa | Viết lại hoàn toàn `convert_boom.py`: <br>• Sửa lỗi hiểu sai BOOM = 2.807 **series** chứa 32.887 **variates** (không phải 32.887 series) — đọc toàn bộ variate mỗi folder thay vì chỉ dòng đầu. <br>• `select_subset()`: chia pool thành `--num-draws` khối liền không chồng lấn, lấy mẫu cách đều trong khối → 3 subset độc lập thật sự thay vì trùng lặp. <br>• Phát hiện BOOM có nhiều tần số lấy mẫu khác nhau (5T/T/30T/H/10S...) → thêm `--auto-freq-group`, `--top-freqs`, mỗi subset giờ tách riêng theo tần số với seasonal period khuyến nghị tương ứng (`P = round(86400/freq_seconds)`), đảm bảo N=32 và N=128 dùng đúng cùng bộ tần số để so sánh nhất quán. <br>• Thêm `--cache-file` để không phải quét lại HuggingFace nhiều lần. |
| 6 | **ETT dùng chung P=24 cho cả ETTh (hourly) và ETTm (15-phút) — sai vì ETTm cần P=96** (R4 mục 5 — nêu đích danh con số) | ✅ Đã sửa | `convert_ett.py` (mới): tách `ett-small-hourly.csv` (ETTh1+ETTh2, P=24 khuyến nghị) và `ett-small-15min.csv` (ETTm1+ETTm2, P=96 khuyến nghị), báo cáo 2 bảng riêng thay vì gộp chung 28 series với P sai. |
| 7 | **MASE ~10⁵ trên BOOM-mini không thể diễn giải** (R1 mục 4, R4 minor comments) | ⚠️ Giữ nguyên có ghi chú | Quyết định giữ MASE (không xoá metric) nhưng nhấn mạnh MAE/RMSE là chỉ số xếp hạng chính trong phần trình bày kết quả — cần ghi rõ trong text khi viết lại bài báo (chưa động vào LaTeX theo quy tắc đã thống nhất). |
| 8 | **Thiếu baseline thời gian mới hơn (TSMixer/DLinear/PatchTST...)** (R1 mục 3, R4 mục 6) | ❌ Chưa làm | Ngoài phạm vi các thay đổi đã thực hiện; cần quyết định riêng có bổ sung 1 mô hình nhẹ (vd DLinear) hay không trước khi resubmit. |
| 9 | **Thiếu đo latency/memory/compute cost dù bài nhấn mạnh "chi phí thấp"** (R4 mục 11) | ❌ Quyết định không làm | Đã thảo luận và chủ động quyết định KHÔNG bổ sung phần này cho bản resubmit hiện tại. |
| 10 | **Thiếu uncertainty quantification / confidence interval, thiếu per-series diagnostics (median, IQR, percentile, win-rate)** (R2, R4 mục 8, mục 12) | ❌ Chưa làm | Ngoài phạm vi các thay đổi code đã thực hiện trong phiên này; candidate-selection-frequency (mục 4) là bước tiến gần nhất nhưng chưa phải per-series error distribution đầy đủ. |
| 11 | **Positioning "5G Core" quá mạnh so với bằng chứng thực nghiệm (không có dữ liệu 5G Core/NWDAF thật)** (R1 mục 2, R4 mục 2) | ❌ Chưa làm | Cần quyết định ở tầng viết lại paper (moderate claims hoặc thêm dataset thật) — chưa đụng vào LaTeX. |
| 12 | **Ridge training chậm (thuần Python, Gaussian elimination tay)** — không phải phản hồi trực tiếp từ reviewer nhưng ảnh hưởng khả năng chạy lại nhiều thí nghiệm hơn (BOOM N=32/128, nhiều tần số, ablation) mà reviewer yêu cầu | ✅ Đã tối ưu | `StandardizedRidge` viết lại bằng NumPy (`np.linalg.solve` thay Gaussian elimination tay). Không đổi công thức/độ chính xác, chỉ tăng tốc để có thể chạy đủ khối lượng thí nghiệm reviewer yêu cầu (nhiều subset, nhiều tần số, đủ candidate). GPU được đánh giá và loại bỏ cho Ridge (ma trận quá nhỏ ~40-50 chiều, không có lợi), chỉ giữ GPU cho Toto 2.0. |
| 13 | **Tên hiển thị "DREAM-TS+Calibrated" không khớp tên bài báo "V5G-Core-TS"** — vấn đề nhất quán trình bày | ✅ Đã sửa | Đổi `ValidationRouterForecast.name` thành `"V5G-Core-TS"` trong toàn bộ output/CSV/summary. |

## Trạng thái tái tạo thực nghiệm (tính đến hiện tại)

- **Synthetic**: đã chạy xong với đầy đủ preset `full` (toàn bộ baseline + V5G-Core-TS + GlobalBest + SimpleEnsemble + Toto), kết quả nhất quán (EventAwareRidge/V5G-Core-TS/GlobalBest đều hội tụ về `SignedEventAwareRidge`, 100% candidate selection frequency).
- **BOOM N=32 và N=128** (3 tần số: 5T P=288, T P=1440, 30T P=48): đang chạy trên server Ubuntu (RTX A4000), song song 9 job.
- **ETT** (hourly P=24, 15min P=96): đang chạy cùng batch song song ở trên.

## Việc còn lại trước khi resubmit ITAIC

1. Hoàn tất chạy full BOOM N=32/128 × 3 tần số + ETT × 2 tần số, đối chiếu số liệu với bảng cũ trong LaTeX.
2. Quyết định có bổ sung 1 baseline hiện đại nhẹ (DLinear/TSMixer) hay không (mục 8).
3. Quyết định moderate lại tuyên bố "5G Core" trong abstract/title hoặc bổ sung dataset thật (mục 11).
4. Cập nhật LaTeX: bảng kết quả (thêm cột GlobalBest/SimpleEnsemble), bảng candidate-selection-frequency, tách bảng ETT theo tần số, xoá/diễn giải lại MASE, cập nhật mô tả quy trình chọn subset BOOM (Reproducibility section) theo phương pháp non-overlapping block mới.