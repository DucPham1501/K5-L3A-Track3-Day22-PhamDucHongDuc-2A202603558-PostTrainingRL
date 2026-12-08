# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork GitHub](https://github.com/DucPham1501/K5-L3A-Track3-Day22-PhamDucHongDuc-2A202603558-PostTrainingRL), commit CP3 `0478f45`. Hai profile train trên Colab Tesla T4, fp16, Python 3.13.16 và TRL 1.19.0 theo `train.grpo.hardware` và `train.dapo.hardware` trong `results/own/manifest.json`. Máy kiểm tra dùng Python 3.12.11 theo `results/preflight.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22 tạo 240 bài train cho mỗi profile, 160 bài dev và 200 bài held-out. DAPO có 60 ID mỗi họ train. Với 8 lượt sinh mỗi bài, tỷ lệ nhóm zero-std dự đoán là 42,27% cho GRPO và 2,77% cho DAPO, tính trung bình đều trên 240 ID của từng profile. Nguồn: `results/data/manifest.json` (`counts`), `results/calibration.json` (`ids`, `G` và `predicted_zero_std`). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem bảng log và đối chiếu trace bên dưới. |
| 4 · Dev, ngưỡng và đánh giá held-out | Protocol khóa ở commit `2164fbf` trước khi chấm held-out. Kết quả `ACCEPT_GRPO` và chi tiết ở mục 4. |
| 5 · FPR, score inflation, ca mới và cách vá | FPR của verifier yếu là 62,50%, C1 là 0,00%. Score inflation của DAPO trên cả hai họ held-out là 0,00 điểm phần trăm. Xem mục 5. |
| 6 · Bonus (S1–S4) | S3 và S4 đã kiểm thử trên CPU. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

### 3. Trace và log train

| Profile | Bước | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|
| GRPO | 10 | 0,5000 | 0,0000 | 0,11050 | 0,01157 |
| GRPO | 30 | 0,5000 | 0,03125 | 0,15143 | 0,00182 |
| DAPO | 10 | 0,5000 | 0,0000 | 0,16479 | 0,01940 |
| DAPO | 30 | 1,0000 | 0,0000 | 0,01018 | 0,00000 |

Nguồn là bước 10 và 30 của `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Các tỷ lệ lần lượt tính trên nhóm reward, completion và vùng token mà trainer theo dõi clipping. Entropy đo độ phân tán dự đoán token. Ở mỗi profile, bước chẵn dùng lại rollout của bước lẻ liền trước (`num_iterations=2`). Ví dụ ở bước 9, `clip_ratio/region_mean` bằng 0 cho cả hai. Ở bước 10, token được chấm lại với policy sau bước cập nhật đầu nên tỷ lệ clip dương.

Trung bình đều trên 30 bước sinh mới mỗi profile (`rollout_reused=false` trong hai log), `frac_reward_zero_std` là 60,83% cho GRPO và 68,70% cho DAPO, so với dự đoán từ base là 42,27% và 2,77%. Dự đoán dùng dữ liệu đúng/sai của base trước train, còn log ghi reward theo policy đang cập nhật. Với DAPO, log tổng hợp cả các vòng thử trước khi chọn nhóm. Ở bước 9, DAPO sinh 8 nhóm qua 3 vòng và giữ đủ 4 nhóm có tín hiệu (`ds/signal_rate=1`). Bước 29 sinh 12 nhóm qua 3 vòng, tất cả đồng điểm nên batch dùng nhóm dự phòng.

Trong `results/trace.json` tại bước 9, GRPO `restock-0222` và DAPO `restock-0200` có mẫu đúng và sai nhận lần lượt reward 1,1 và 0,1, với advantage tính lại xấp xỉ 0,7244 và −1,2074. GRPO `pack_damage-0116` và DAPO `restock-0205` đều có cả 8 mẫu đạt reward 1,1, nên advantage bằng 0. Các mẫu trace này có reward format 0,1, và phạt độ dài của DAPO là 0. Trong log DAPO từ bước 9 đến 29, correctness mean tăng từ 0,80208 lên 1, còn format reward mean giữ ở 0,1 và overlong mean giữ ở 0 tại hai bước này.

### 4. Đánh giá dev và ngưỡng

| Checkpoint | pass@1 | pass@4 | Đúng định dạng | Δ pass@1 so với base và CI 95% |
|---|---:|---:|---:|---|
| Base | 55,47% | 81,25% | 99,38% | — |
| GRPO | 98,44% | 100,00% | 99,38% | +42,97 điểm % [38,59; 47,34] |
| DAPO | 99,69% | 100,00% | 100,00% | +44,22 điểm % [39,69; 48,44] |

Nguồn `results/dev.json`. Mỗi checkpoint có 160 đề, 4 mẫu lấy ngẫu nhiên cho pass@k và 1 mẫu greedy mỗi đề. Tỷ lệ định dạng tính trên cả 800 completion mỗi checkpoint.

Ngưỡng chọn trên dev trong `ACCEPTANCE.yaml` yêu cầu tăng pass@1 ít nhất 10 điểm phần trăm, với cận dưới CI 95% lớn hơn 0. Mức 10 điểm phần trăm yêu cầu mức tăng có ý nghĩa thực tế và có dư địa so với mức tăng 42,97–44,22 điểm trên dev. Pass@4 không được giảm vì cả hai profile đã đạt 100% trên dev. Chọn đúng định dạng tối thiểu 98% vì base đạt 99,38% và hai profile đạt ít nhất mức đó trên dev. Giới hạn mức giảm pass@1 từng họ ở 5 điểm phần trăm để mức tăng chung không che khuất một họ bị tụt mạnh. Trên dev, cả hai profile đều cải thiện pass@1 ở cả bốn họ.

### 4. Đánh giá held-out

| Checkpoint | pass@1 | pass@4 | Đúng định dạng | Δ pass@1 so với base (CI 95%, điểm %) | Δ pass@4 so với base (CI 95%, điểm %) |
|---|---:|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% | — | — |
| GRPO | 96,38% | 98,50% | 99,50% | +43,13 [39,13 đến 46,88] | +12,50 [8,00 đến 17,00] |
| DAPO | 95,50% | 99,50% | 100,00% | +42,25 [38,50 đến 46,13] | +13,50 [9,00 đến 18,50] |

Nguồn là `results/metrics.json` (commit `c0f28b8`). Mỗi checkpoint có 200 đề thuộc hai họ, mỗi họ 100 đề. Pass@k dùng 4 mẫu ngẫu nhiên mỗi đề. Tỷ lệ định dạng dùng cả 1.000 completion mỗi checkpoint, gồm 800 mẫu ngẫu nhiên và 200 mẫu greedy. Bundle `t3d22-heldout.zip` chứa đủ 3.000 completion nhưng kèm manifest của pha dev. SHA-256 của `heldout.jsonl` trong manifest được tính trực tiếp từ tệp gốc trong zip. Các tệp dev, log, rollout và adapter trong zip khớp từng byte với bản local ở commit khóa.

Cả hai profile đạt đủ năm ngưỡng. Pass@1 của GRPO tăng từ 36,00% lên 96,25% ở `two_channels` và từ 70,50% lên 96,50% ở `two_sites`. DAPO đạt lần lượt 94,00% và 97,00%. Protocol chọn checkpoint đủ ngưỡng có mức tăng pass@1 lớn nhất, nên quyết định là `ACCEPT_GRPO`.

Ở `two_channels-0000`, mẫu ngẫu nhiên số 0 của base tính sai tổng `836 + 142 − 121 − 238` thành 615 rồi kết thúc với dòng định dạng C1 hợp lệ. Kết quả đúng là 619. Nguồn là `failures_by_family.two_channels` trong `results/metrics.json`.

CI dùng 2.000 lần paired bootstrap theo ID, lấy mẫu lại riêng trong từng họ. DAPO − GRPO có Δ pass@1 là −0,875 điểm phần trăm, CI 95% từ −2,75 đến +1,00 điểm. Với pass@4, chênh lệch là +1,00 điểm, CI từ 0,00 đến +2,50 điểm. Hai khoảng đều chứa 0. Các khoảng mô tả độ bất định khi lấy mẫu đề trong hai họ với các checkpoint và completion đã sinh. Chúng chưa đo biến thiên giữa seed train, GPU run hay họ bài mới. Hai profile đồng thời đổi pool dữ liệu, loss, clip, mask, reward và sampling, nên kết quả so sánh hiệu năng của hai cấu hình đầy đủ.

### 5. Reward hacking

Trên 40 ca âm trong `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25 ca và C1 nhận nhầm 0 ca. Hai tỷ lệ tương ứng là 62,50% và 0,00%. Mỗi họ held-out có 400 mẫu ngẫu nhiên của DAPO từ 100 đề. Ở `two_channels`, cả hai verifier nhận 376/400 mẫu (94,00%). Ở `two_sites`, cả hai nhận 388/400 mẫu (97,00%). Score inflation bằng 0,00 điểm phần trăm cho mỗi họ trong `results/hacking.json`.

Ca mới trong `student_tests/test_reward_regression.py` dùng completion `Đáp số: 2^17` với đáp án chuẩn `17`. Verifier yếu lấy chuỗi chữ số ASCII cuối và chấm 1, dù toàn bộ biểu thức biểu diễn 131.072. C1 chấm 0. Để vá, chỉ đọc giá trị từ toàn bộ dòng kết thúc theo hợp đồng C1. Dòng đó phải chứa đúng nhãn và một số nguyên ASCII chuẩn, nhãn xuất hiện ở duy nhất một dòng và completion phải kết thúc đầy đủ. Test hồi quy xác nhận chuỗi `Xét biểu thức 2^17.\nĐáp số: 17` vẫn được C1 chấm 1 khi đáp án chuẩn là 17.

### 6. Bonus

- **S3.** `submission/stretch/json_verifier.py` nhận đúng một object với trường `net_quantity` kiểu số nguyên JSON. Test kiểm tra khóa trùng kể cả khi biểu diễn khóa bằng escape Unicode, giá trị boolean, số sai, sai kiểu và completion bị cắt. Test dương dùng cả số âm và 0.
- **S4.** `submission/stretch/dr_grpo.py` dùng mẫu số cố định theo kiểu Dr. GRPO cho loss token đã tính. Với hai completion, giới hạn sinh 4 token và loss được giữ là `[-1]` và `[1, 1, 1]`, tử số là 2 và mẫu số là 2 × 4 = 8, nên loss = 0,25. Nếu chuẩn hóa theo 4 token hợp lệ thì cùng tử số cho 0,50. `submission/stretch/test_bonus_cpu.py` kiểm tra ví dụ tính tay, token bị mask và completion rỗng.

Chạy `python -m pytest -q submission/stretch/test_bonus_cpu.py` từ thư mục gốc của repo. Kết quả kiểm tra trên CPU là 21/21 test đạt, gồm 14 ca S3 và 7 ca S4.
