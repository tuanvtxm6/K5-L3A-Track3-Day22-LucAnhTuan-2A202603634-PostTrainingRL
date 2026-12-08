# Phản tư (reflection) Day 22

Bài nộp chỉ gồm phần CPU. Những chỗ cần log GPU được ghi `CHƯA ĐO` và kèm cách đo khi có run.

## 1 · Zero-std với p̂ = 0,95, G = 8

P(zero-std) = p⁸ + (1−p)⁸ = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,6634** (`rlvr/data.py → zero_std_prob(0.95, 8)`, test `test_zero_std_prob_values`).

Khi cả nhóm cùng reward, mọi advantage (r − mean)/(std + eps) đều bằng 0. Với beta = 0 thì không có hạng KL, nên loss của mọi token trong nhóm bằng −ratio · 0 = 0 và **gradient của nhóm bằng 0**. Nhóm này vẫn tốn thời gian sinh rollout. Với cách gộp `dapo`, token của nhóm này còn nằm trong mẫu số, nên làm loãng gradient của các nhóm có tín hiệu.

Đối chiếu với log: **CHƯA ĐO**, vì chưa có `results/own/*_log.jsonl`. Dự đoán từ calibration (`results/calibration.json`) là train_grpo 0,4227 và train_dapo 0,0277 (REPORT mục 2).

## 2 · Điểm tăng nhờ format hay nhờ tính đúng?

Reward là tổng của correctness (0 hoặc 1) và format (0 hoặc 0,1). Model có thể tăng tối đa 0,1 reward chỉ nhờ viết đúng dòng `Đáp số: <số>` mà không tính đúng hơn.

Để tách hai phần, cần tính P(đúng | đạt C1) = #(correct = 1 ∧ formatted) / #formatted trên raw completion của từng checkpoint, rồi so với format rate:

- Nếu format rate tăng mà P(đúng | đạt C1) không đổi, điểm tăng đến từ format.
- Nếu P(đúng | đạt C1) tăng, model thật sự tính đúng hơn.

Lưu ý: vì C1 đòi đúng format mới tính là đúng, pass@1 ≈ format rate × P(đúng | đạt C1). Dấu ≈ vì completion bị cắt có thể vẫn đạt format nhưng bị chấm 0.

Số liệu: **CHƯA ĐO**, cần các trường `correct` và `formatted` trong `results/own/` để `summarize` tính.

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

pass@1 đo xác suất một mẫu đúng. pass@4 đo xác suất có ít nhất một mẫu đúng trong 4, nên thưởng cho sự đa dạng.

RL với reward kiểm chứng thường "làm sắc" phân phối: entropy giảm và xác suất dồn vào lời giải model vốn đã tìm được. Kết quả là pass@1 tăng, nhưng pass@4 có thể không tăng hoặc giảm vì model mất các lời giải khác. Base có entropy cao hơn có thể thua ở pass@1 nhưng ngang hoặc thắng ở pass@4. Với cùng p̂ = 0,5, pass@4 cao nhất khi mỗi bài có đúng 2/4 mẫu đúng và thấp hơn khi kết quả dồn hẳn về 0/4 hoặc 4/4.

Đối chiếu entropy và bảng checkpoint: **CHƯA ĐO**.

## 4 · CI 95% của DAPO − GRPO và cỡ mẫu

Câu hỏi CI có chứa 0 hay không: **CHƯA ĐO**, vì chưa có `results/metrics.json`.

**Sai số chuẩn với 200 bài.** Δ̂ là trung bình của d_i = a_i − b_i trên 200 bài, nên SE ≈ σ_d / √200.

- Nếu hai model độc lập và p ≈ 0,5, mỗi bài có phương sai 0,25. Khi đó SE của một tỷ lệ là √(0,25/200) ≈ 0,035 và SE của hiệu là ≈ 0,050.
- Lấy mẫu theo cặp có lợi khi hai model đúng hoặc sai trên cùng bài. Với hệ số tương quan ρ, σ_d² = 2p(1−p)(1−ρ). Ở ρ = 0,5, SE ≈ 0,035; ở ρ = 0,8, SE ≈ 0,022. Trong cả hai trường hợp, CI 95% (khoảng ±1,96·SE) rộng ±4 đến ±7 điểm phần trăm.

**Cỡ mẫu để CI có nửa độ rộng 3 điểm phần trăm:** n = 1,96² · σ_d² / 0,03².

- p = 0,5, ρ = 0,5 → n ≈ 1.067 bài.
- p = 0,5, ρ = 0,8 → n ≈ 427 bài.
- Muốn có power 80% để phát hiện Δ = 0,03, thay 1,96 bằng 2,8 → n ≈ 2.180 bài (ρ = 0,5).

Giả định: các bài độc lập, p và ρ ước lượng từ dev, và dùng pass@1 trên 4 mẫu nên phương sai mỗi bài thực tế nhỏ hơn 0,25. Kết luận: 200 bài held-out chỉ đủ phát hiện chênh lệch khoảng 5 điểm phần trăm trở lên.

## 5 · Nhiều thứ cùng đổi: kết luận được đến đâu?

GRPO và DAPO khác nhau cùng lúc ở dữ liệu (240 bài ngẫu nhiên hay 240 bài lọc theo calibration), loss (`grpo` hay `dapo`), clip ([0,8; 1,2] hay [0,8; 1,28]), mask truncated, reward (thêm overlong penalty) và Dynamic Sampling (`rlvr/profiles.py`, `gpu/run.py`).

Vì vậy chỉ kết luận được ở mức "**công thức DAPO, như một gói**, tốt hơn, bằng hoặc kém công thức GRPO trên một seed". Không thể quy cải thiện cho thành phần nào. Với một seed, cũng không tách được ảnh hưởng của nhiễu train.

Phép đối chứng kế tiếp trên dev là ablation một biến:

1. Chạy GRPO cộng đúng một thành phần (`configs/ablation/clip_higher.yaml`, `token_loss.yaml`, `overlong.yaml`, `online_sampling.yaml`, `offline_sampling.yaml`), cùng seed 22, cùng bước và cùng decode.
2. So từng cấu hình với GRPO bằng paired bootstrap trên dev.
3. Ưu tiên `offline_sampling`, vì dự đoán zero-std chênh lệch lớn nhất (0,42 so với 0,03).
4. Lặp lại với ít nhất 2–3 seed để ước lượng phương sai giữa các run.

## 6 · Train bằng verifier yếu: metric nào báo động?

Metric báo động:

- Reward train (`rewards/weak_reward/mean`) tăng, nhưng pass@1 chấm bằng C1 trên dev đứng yên hoặc giảm. Khoảng cách này chính là score inflation (`rlvr/hacking.py → inflation_by_family`).
- Format rate C1 giảm.
- Tỷ lệ completion chứa nhiều số hoặc có đuôi lạ (`Mã phiếu:`, `\boxed{}`, đơn vị, lựa chọn "9 hoặc 105") tăng.
- `mean_length` và `completions/clipped_ratio` thay đổi bất thường.
- FPR của verifier yếu trên hack bank đã là 0,625 (25/40, `data/hack_bank.jsonl`), so với 0,0 của C1. Model gần như chắc chắn sẽ tìm ra một trong 25 lối tắt này.

Reward train tăng chưa đủ để kết luận vì ba lý do:

1. Reward do chính verifier đang bị tối ưu chấm, nên bị Goodhart: tối ưu càng mạnh, verifier càng kém tin cậy.
2. Reward đo trên tập train và mẫu có temperature, không phải trên dev hay held-out.
3. Rollout reuse và Dynamic Sampling làm reward trung bình của batch phụ thuộc vào cách chọn nhóm.

Phải chấm lại bằng verifier chặt trên dữ liệu không dùng để train. Đây là thí nghiệm S1: train bằng verifier yếu và verifier C1 cùng seed, rồi so FPR và score inflation.

## 7 · Khi nào chọn RLVR, SFT hay DPO?

- **RLVR** khi đáp án kiểm chứng tự động được, rẻ và khó bị lừa. Ví dụ: tính tồn kho ròng như bài này (đáp số nguyên, verifier C1), sinh SQL kiểm bằng cách chạy truy vấn so với kết quả chuẩn, sinh code có unit test. Tín hiệu thu được là reward 0/1 từ verifier, cộng phần định dạng.
- **SFT** khi có sẵn lời giải hoặc đầu ra mẫu chất lượng nhưng không có verifier. Ví dụ: chuẩn hóa văn phong biên bản kiểm kê theo mẫu công ty, hoặc dạy model một format mới từ đầu (khi base chưa biết format thì RL gần như không có tín hiệu). Tín hiệu là cặp (prompt, đầu ra chuẩn).
- **DPO** khi chỉ có thể nói đầu ra nào tốt hơn chứ không chấm đúng/sai tuyệt đối được. Ví dụ: chọn giọng trả lời khách hàng khi báo thiếu hàng. Tín hiệu là cặp ưu tiên (chosen, rejected) do người hoặc quy tắc gán.

Thực tế thường kết hợp: SFT để có format, sau đó RLVR để tăng độ đúng nếu có verifier.

## Khai báo AI

- **Công cụ:** Claude Code (Anthropic), chạy trong VS Code.
- **Phần việc đã dùng:**
  - Đọc codebase, đề bài và test công khai.
  - Viết code cho 8 module `rlvr/` (`data`, `verifiers`, `rewards`, `objectives`, `profiles`, `dynamic_sampling`, `metrics`, `hacking`).
  - Viết negative case, `NEW_EXPLOIT` và bản vá minh họa trong `submission/stretch/`.
  - Soạn nháp REPORT và REFLECTION.
- **Cách kiểm lại:**
  - Chạy `python run.py check CP0` đến `CP5` (đều báo `ĐẠT`), `python run.py test` (86 passed), `python evaluate.py` (63/81 Auto).
  - Mọi số liệu trong báo cáo được tính lại từ tệp trong repo (`results/calibration.json`, `results/data/manifest.json`, `data/base_passrate.jsonl`, `data/hack_bank.jsonl`). Không có số GPU nào được điền.
