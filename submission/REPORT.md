# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork GitHub](https://github.com/DucPham1501/K5-L3A-Track3-Day22-PhamDucHongDuc-2A202603558-PostTrainingRL), commit CP3 `0478f45`. Hai profile train trên Colab Tesla T4, fp16, Python 3.13.16 và TRL 1.19.0 theo `train.grpo.hardware` và `train.dapo.hardware` trong `results/own/manifest.json`. Máy kiểm tra dùng Python 3.12.11 theo `results/preflight.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22 tạo 240 bài train cho mỗi profile, 160 bài dev và 200 bài held-out. DAPO có 60 ID mỗi họ train. Với 8 lượt sinh mỗi bài, tỷ lệ nhóm zero-std dự đoán là 42,27% cho GRPO và 2,77% cho DAPO, tính trung bình đều trên 240 ID của từng profile. Nguồn: `results/data/manifest.json` (`counts`), `results/calibration.json` (`ids`, `G` và `predicted_zero_std`). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem bảng log và đối chiếu trace bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem kết quả dev và lý do chọn ngưỡng bên dưới. Kết quả held-out và quyết định cuối đang chờ pha held-out. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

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
