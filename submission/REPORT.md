# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22 tạo 240 bài train cho mỗi profile, 160 bài dev và 200 bài held-out. DAPO có 60 ID mỗi họ train. Với 8 lượt sinh mỗi bài, tỷ lệ nhóm zero-std dự đoán là 42,27% cho GRPO và 2,77% cho DAPO, tính trung bình đều trên 240 ID của từng profile. Nguồn: `results/data/manifest.json` (`counts`), `results/calibration.json` (`ids`, `G` và `predicted_zero_std`). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | CHƯA ĐO trace và metric train vì chưa có run GPU. Cả hai profile đặt `num_iterations=2`, dùng mỗi batch rollout cho hai lần cập nhật. Lần thứ hai dùng lại completion và log probability lúc sinh để tính ratio sau lần cập nhật thứ nhất. DAPO ưu tiên nhóm có tín hiệu, sinh bù tối đa 3 vòng và dùng nhóm đồng điểm làm dự phòng nếu vẫn thiếu. Nguồn cấu hình: `rlvr/profiles.py`, `rlvr/dynamic_sampling.py`. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | _(điền)_ |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
