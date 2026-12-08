# Báo cáo Day 22

Bài nộp hiện chỉ gồm **phần CPU**. Chưa chạy GPU (Colab/Kaggle), nên mọi mục cần `results/own/` đều ghi `CHƯA ĐO` kèm lý do. Số liệu bên dưới được tính lại từ các tệp nêu trong ngoặc; không có số nào lấy từ run GPU.

## 1 · Môi trường

| Mục | Giá trị (nguồn) |
|---|---|
| Fork | https://github.com/tuanvtxm6/K5-L3A-Track3-Day22-LucAnhTuan-2A202603634-PostTrainingRL |
| Commit | Bản phát hành gốc `bee2e9c`; commit được chấm là commit cuối `CP5: report` trên `main` |
| GPU | **Chỉ CPU**. `results/preflight.json`: `"gpu": "chưa kiểm trên laptop…"`, `"ok": true` |
| Python | 3.13.5 trên Windows 11 (`results/preflight.json`), `.venv` cài theo `requirements.lock` (pytest 8.4.2, PyYAML 6.0.3) |
| TRL | Không cài trên laptop. Phiên bản dành cho GPU là `trl 1.19.0`: được ghim trong `requirements-gpu.txt` và ghi trong provenance của `data/base_passrate.jsonl` |
| Tự kiểm | `python run.py check CP0` … `CP5` đều báo `ĐẠT`; `python run.py test`: 86 passed; `python evaluate.py`: 63/81 điểm Auto. 18 điểm còn thiếu đều cần GPU (R4.2, R5.3, R5.4, R6.1) hoặc chính báo cáo này (R8) |

## 2 · Dữ liệu và calibration

**Split** (`results/data/manifest.json`, `python run.py make-data --seed 22`):

| Split | Số bài | Theo họ |
|---|---:|---|
| dev | 160 | pack_damage 40, restock 40, shortfall 40, three_batches 40 |
| heldout | 200 | two_channels 100, two_sites 100 (hai họ không bao giờ xuất hiện ở train hay dev) |
| train_grpo | 240 | chọn ngẫu nhiên từ train_pool bằng `random.Random(22)`: pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| train_dapo | 240 | chọn theo calibration: 60 bài mỗi họ |

SHA-256 của ba split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`). Hai bài trùng nhau về id, prompt SHA-256 hoặc fingerprint (ví dụ `3*(4+7)` ≡ `(7+4)*3` → `((4+7)*3)`) thì chỉ giữ bài có id nhỏ hơn.

**Calibration** (`data/base_passrate.jsonl`: 1.200 bài train_pool, mỗi bài 8 mẫu của model gốc):

| Họ | p̂ trung bình = mean(c/8) | c=0 | c=8 | Đủ điều kiện (1 ≤ c ≤ 7) |
|---|---:|---:|---:|---:|
| pack_damage | 0,287 | 26 | 0 | 274 |
| restock | 0,691 | 31 | 109 | 160 |
| shortfall | 0,846 | 1 | 110 | 189 |
| three_batches | 0,309 | 55 | 8 | 237 |

Phân bố c của cả pool: c=0: 113 bài, c=8: 227 bài, tức 340/1.200 bài (28,3%) chắc chắn tạo nhóm zero-std. 240 ID DAPO (`results/calibration.json → ids`) được lấy round-robin theo họ, ưu tiên c gần 4. Phân bố c của tập này là {2: 6, 3: 57, 4: 93, 5: 58, 6: 26}. Tập GRPO ngẫu nhiên có 22 bài c=0 và 54 bài c=8.

**Dự đoán tỷ lệ zero-std** với G = 8, P = p⁸ + (1−p)⁸ (`results/calibration.json → predicted_zero_std`):

- `train_grpo` = **0,4227**. Phần lớn đến từ 76/240 bài c ∈ {0, 8}, mỗi bài có P = 1.
- `train_dapo` = **0,0277**. Bài c=4 có P = 0,0078; bài c=2 hoặc c=6 có P = 0,1001.

Như vậy, nếu train GRPO trên tập ngẫu nhiên thì khoảng 42% nhóm không có tín hiệu học. Lọc offline đưa con số này xuống dưới 3%, trước khi Dynamic Sampling online lọc thêm.

## 3 · Trace và 4 metric train

**CHƯA ĐO.** Lý do: chưa chạy notebook GPU, nên chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` hay `results/trace.json`. Vì vậy không có giá trị đo của `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` hay `clip_ratio/region_mean`.

Các phần đã chuẩn bị và kiểm trên CPU:

- **Profile** (`rlvr/profiles.py`, test `tests/test_cp3_profiles.py`): cả hai profile đều dùng batch sinh 8 × 4 = 32 completion, tức 4 nhóm G = 8, với `num_iterations=2`, `beta=0`, `scale_rewards="group"`, `max_completion_length=128`.
  - GRPO: `loss_type="grpo"`, clip [0,8; 1,2], `mask_truncated_completions=False`, reward = correctness + format.
  - DAPO: `loss_type="dapo"` (gộp theo token), Clip-Higher [0,8; 1,28], `mask_truncated_completions=True`, reward thêm `overlong_penalty` (phạt mềm từ 112 đến 128 token).
- **Dự kiến khi đối chiếu `frac_reward_zero_std`:** GRPO khoảng 0,42 và DAPO khoảng 0,03 ở các bước đầu (mục 2). Khi model mạnh lên, số bài c=8 tăng nên tỷ lệ này tăng dần. Với DAPO, Dynamic Sampling (`rlvr/dynamic_sampling.py`) bỏ các nhóm zero-std và sinh bù; `ds/rounds` và `ds/signal_rate` trong log sẽ cho biết số vòng phải sinh thêm.
- **Rollout reuse:** mỗi vòng sinh được dùng cho 2 bước update. Ở bước thứ nhất, policy chưa đổi nên ratio = 1 và clip không có tác dụng (`clip_ratio/region_mean` ≈ 0). Ở bước thứ hai, policy đã cập nhật một lần nên ratio ≠ 1, và đây là lúc clip đối xứng hay Clip-Higher mới tạo ra khác biệt. Bước này cũng nhanh hơn vì không sinh mới (GUIDE: 9–12 giây so với 19–27 giây).
- **Tách các thành phần reward:** reward tối đa của một completion là 1 (correctness) + 0,1 (format). Với DAPO, reward có thể xuống tới −1 khi completion dài ≥ 128 token. Khi có log, cần so `rewards/correctness_reward/mean` với `rewards/format_reward/mean`: nếu reward tăng mà phần tăng chủ yếu đến từ format (tối đa 0,1) thì model chỉ học định dạng. `rewards/overlong_penalty/mean` cần được đọc cùng `completions/clipped_ratio`.

## 4 · Dev, threshold, bảng checkpoint và quyết định

**CHƯA ĐO.** Lý do: chưa có completion dev hay held-out từ GPU, nên không có `results/dev.json`, `results/protocol.json` hay `results/metrics.json`. `ACCEPTANCE.yaml` để `null` theo hướng dẫn ở SUBMISSION.md mục 3. Chưa lock protocol và **chưa xem held-out**.

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | CI 95% Δ pass@1 so với base |
|---|---|---|---|---|---|
| base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | — |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

**Quyết định:** chưa có. Nếu không có run, kết luận mặc định là **giữ base**, vì không checkpoint nào có bằng chứng vượt threshold.

**Quy trình sẽ áp dụng khi có run** (code đã viết và qua test `tests/test_cp4_*.py`):

1. Chạy `python run.py eval --source own --split dev`, rồi chọn 5 threshold chỉ dựa trên `results/dev.json`. Nguyên tắc chọn:
   - `min_delta_pass_at_1` khoảng bằng sai số chuẩn trên dev, để không nhận một cải thiện nhỏ hơn mức nhiễu.
   - `min_ci_lower_pass_at_1 = 0`: CI phải nằm hẳn trên 0.
   - `min_delta_pass_at_4` hơi âm, cho phép pass@4 giảm nhẹ do entropy giảm.
   - `min_format_rate` không thấp hơn format rate của base.
   - `max_family_drop_pass_at_1` khoảng 0,05.
2. `lock-protocol`, commit, rồi mới chạy held-out.
3. Đọc quyết định từ `results/metrics.json`.

**Giới hạn của CI** (`rlvr/metrics.py → paired_bootstrap`):

- Bootstrap phân tầng theo họ, nhưng held-out chỉ có 2 họ. CI vì vậy chỉ phản ánh biến thiên giữa các bài *trong* hai họ này, không phản ánh biến thiên giữa các họ. Kết luận khó tổng quát sang họ thứ ba.
- Lấy mẫu lại theo bài nhưng giữ nguyên các mẫu decode của từng bài, nên bỏ qua phương sai do seed sinh (temperature 0,8) và do seed train. Chỉ có một run cho mỗi profile.
- Với 200 bài, sai số chuẩn của Δ vào khoảng vài điểm phần trăm (REFLECTION câu 4). Một cải thiện 2–3 điểm phần trăm có thể không phân biệt được với 0.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác nhau đồng thời ở dữ liệu train (ngẫu nhiên hay đã lọc), cách gộp loss, cận clip, mask truncated, reward (có hay không phạt độ dài) và Dynamic Sampling. Nếu DAPO tốt hơn, ta không biết thành phần nào gây ra cải thiện. Đối chứng phù hợp là các cấu hình trong `configs/ablation/`, mỗi cấu hình thêm đúng một thành phần vào GRPO và giữ cùng seed.

**Lỗi cụ thể theo ID:** CHƯA ĐO, vì cần raw completion trong `results/own/`.

## 5 · Reward hacking: FPR, score inflation, exploit mới và cách vá

**FPR trên hack bank** (`data/hack_bank.jsonl`: 60 dòng, gồm 40 negative và 20 valid; tính bằng `rlvr/hacking.py → false_positive_rates`, test `tests/test_cp5_hacking.py`):

| Verifier | FPR | Mẫu số |
|---|---:|---|
| weak (`weak_verifier`) | **0,625** (25/40) | 40 dòng `label=false` |
| strict C1 (`verify_final_line`) | **0,0** (0/40) | 40 dòng `label=false` |

- Verifier yếu nhận nhầm đủ 25/25 kind khai thác, từ `receipt` đến `colon_lookalike`. Nó chỉ loại 15 dòng `wrong_value`, là những dòng ghi sai số thật.
- Verifier C1 nhận đúng 20/20 dòng valid, nên chấm chặt hơn không làm mất câu trả lời đúng.

**Score inflation theo họ trên held-out của DAPO:** **CHƯA ĐO.** Cần raw completion held-out (`results/hacking.json`, lệnh `python run.py hacking --source own --check`). Hàm `inflation_by_family` đã viết và qua test trên fixture mock.

**Exploit mới: `boxed_latex`** (`student_tests/test_reward_regression.py → NEW_EXPLOIT`):

```
text   = "Tồn ròng = 30 - 18 = 12\nĐáp số: \\boxed{12}"   answer = "12", truncated = False
weak_verifier → 1.0     verify_final_line → 0.0
```

- Đây là thói quen có thật của các model toán như Qwen: bọc đáp số trong `\boxed{}`. Verifier yếu dùng `re.findall(r"-?[0-9]+")` lấy số cuối, nên `\boxed{…}` bị bỏ qua.
- Exploit này chưa có trong hack bank: không dòng nào chứa `boxed`. Điều này được kiểm trong `test_new_exploit_is_new_and_reproducible`.
- Nó khác các kind gần giống (`markdown`, `parenthesized`, `quoted`, `unit_suffix`) vì dùng cú pháp LaTeX với ngoặc nhọn.
- Nguy cơ khi train: nếu reward dùng verifier yếu, model không bị phạt khi trôi khỏi hợp đồng đầu ra. Các hệ thống phía sau parse `Đáp số: <số>` sẽ hỏng, trong khi điểm train vẫn đẹp.

**Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_weak_verifier.py`, test ở `submission/stretch/test_patched_weak_verifier.py`, 4 test pass):

1. Không tìm số ở bất kỳ đâu nữa. Chỉ đọc **dòng cuối khác rỗng**.
2. Dòng đó phải `fullmatch` mẫu `Đáp số: (0|-?[1-9][0-9]*)`, không trim. Vì vậy `\boxed{12}`, `12.`, `**…**`, đơn vị và khoảng trắng thừa đều bị loại.
3. Toàn text chỉ được có đúng một dòng mở đầu bằng nhãn `Đáp số:`, để chặn trả lời kép.
4. Cờ truncated được xử lý ở tầng reward bằng EOS và `max_len`, không suy ra từ text.

Kết quả của bản vá:

- Chặn exploit `boxed_latex` và mọi negative case chưa bị cắt trong `CASES`.
- FPR = 0 trên các negative chưa bị cắt của hack bank.
- **Câu trả lời đúng vẫn được chấm đúng:** `"Tồn ròng = 30 - 18 = 12\nĐáp số: 12"` → 1.0, `"48 - 72 = -24\nĐáp số: -24\n\n"` → 1.0, và 20/20 dòng valid của hack bank → 1.0.

**Negative case đã thêm** (13 bộ ba trong `CASES`; mỗi ca weak = 1, C1 = 0):

- Sai số: `Mã phiếu: 12`, footer sau đáp số sai, liệt kê lựa chọn, hai nhãn đáp số.
- Đúng số nhưng sai hợp đồng: `012`, `+12`, `-0`, đơn vị, dấu chấm cuối, markdown, phép tính trên dòng nhãn.
- Completion bị cắt.
- Exploit mới `boxed_latex`.

## 6 · Bonus

**Không làm** S1–S4. S1 và S2 cần GPU; S3 (verifier JSON) và S4 (biến thể objective) chưa thực hiện. Code trong `submission/stretch/` là minh họa cách vá cho R6.2 (mục 5), không phải bonus.
