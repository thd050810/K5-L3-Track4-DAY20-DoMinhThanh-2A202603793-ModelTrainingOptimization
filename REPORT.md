# Do Minh Thanh (2A202603793) · Lab N20

## 1. Bài toán và dữ liệu

Model `yolo26n` (Ultralytics, AGPL-3.0), bài toán phát hiện vật thể, dữ liệu `construction-ppe` (1,000 ảnh công trường, 12 lớp, CC BY 4.0). Chia lại bằng `tools/prepare_data.py`: train 600 / val 200 / test 200, mỗi ảnh là một nhóm nên không rò rỉ. Metric chính là mAP50-95 trên val, metric phụ là recall. Người dùng là giám sát an toàn lao động; bỏ sót thiết bị bảo hộ (recall thấp) đắt hơn báo nhầm, vì bỏ sót nghĩa là không cảnh báo người đang thiếu đồ bảo hộ.

## 2. Baseline

Cấu hình: `yolo26n`, 30 epoch, imgsz=640, batch=16, `optimizer=AdamW lr0=0.002` (LR đặt tay, không dùng `auto`), lịch LR linear, chạy trên Colab T4, 8.2 phút/run. Val 200 ảnh: base_s0 mAP50-95 = 0.5167, mAP50 = 0.7395, precision = 0.854, recall = 0.6765; base_s1 (seed 1) mAP50-95 = 0.5146, recall = 0.6746. Hai seed lệch nhau khoảng 0.002 mAP, nên chênh lệch dưới mức này giữa các kỹ thuật chỉ là nhiễu.
Lệnh: `python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0`, rồi `python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview`.

## 3. Chẩn đoán

![Đường cong baseline](runs/base_s0/results.png)
![Dự đoán trên val](figures/base_s0_val_pred.jpg)
![Nhãn thật trên val](figures/base_s0_val_labels.jpg)

Đường cong base_s0 (`runs/base_s0/results.csv`): mAP50-95 val tăng đều 0.41 (epoch 6) → 0.46 (11) → 0.49 (16) → 0.50 (21) → 0.52 (30) và vẫn đang tăng; val box/cls loss giảm cùng train loss (cls 0.73 so với 0.68), không có khoảng cách overfit. Đây là chưa hội tụ / hơi underfit, không phải overfit. Ảnh lỗi trên val (dự đoán so với nhãn, cùng ảnh): model bỏ sót vật nhỏ và lớp "no_*" (ví dụ ảnh 2 thiếu `no_helmet`, ảnh 6 thiếu `no_vest`, nhiều `gloves`/`goggles` conf chỉ 0.3–0.5), khớp với recall thấp. Recall của baseline chỉ 0.68 trong khi precision 0.85, nghĩa là model bỏ sót nhiều hơn báo nhầm; đây là lỗi đắt nhất với giám sát an toàn. Ba giả thuyết kiểm: (H1) lịch LR linear giảm sớm làm hội tụ chưa tốt, kiểm bằng WSD; (H2) ánh sáng công trường biến thiên hơn dữ liệu train, kiểm bằng tăng độ sáng `hsv_v=0.6`; (H3) fine-tune toàn bộ làm hỏng đặc trưng pretrained trên tập 600 ảnh, kiểm bằng LP-FT.

## 4. Thí nghiệm

Metric chính: mAP50-95 trên val. Metric phụ: recall trên val.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val | Metric phụ trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5167 | 0.6765 | 8.23 | mốc so sánh |
| base_s1 | seed 1 | đo nhiễu giữa các seed | 0.5146 | 0.6746 | 8.14 | nhiễu seed khoảng 0.002 |
| wsd_s0 | `--schedule wsd --decay 0.2` | H1 | 0.5200 | 0.6798 | 7.93 | cao hơn base_s0 0.003, nhưng chỉ 1 seed, chưa đủ kết luận |
| hsv_s0 | `hsv_v=0.6` | H2 | 0.5128 | 0.6686 | 8.02 | thấp hơn base_s0 ở seed 0 |
| hsv_s1 | `hsv_v=0.6`, seed 1 | H2 | 0.5201 | 0.6911 | 7.98 | cao hơn base_s1 ở seed 1 |
| lpft_s0 | `--lpft 10 --freeze-layers 10` | H3 | 0.4882 | 0.6212 | 8.08 | thất bại: mAP giảm 0.028, recall giảm 0.055 |

## 5. So sánh công bằng

Chạy `compare.py` ghép cặp seed 0 và 1, baseline `base` so với `hsv` trên val:
- mAP50-95: hiệu từng seed −0.0038 và +0.0055, trung bình +0.0009, khoảng min–max [−0.0038, +0.0055], p = 1.0.
- recall: hiệu từng seed −0.0079 và +0.0166, trung bình +0.0043, khoảng [−0.0079, +0.0166], p = 1.0.
Khoảng cắt qua 0 ở cả hai metric, nên kết luận là chưa đủ bằng chứng hsv tốt hơn hay kém hơn baseline; đây không có nghĩa là hai cấu hình giống nhau. Tôi chốt `hsv` vì nó đúng giả thuyết H2 và có recall trung bình nhỉnh hơn, nhưng đây là lựa chọn rủi ro thấp, không phải chiến thắng được chứng minh. `wsd` chỉ có 1 seed nên không thể so ghép cặp; `lpft` kém hẳn trên 1 seed nên bị loại.

Baseline: base
Cấu hình chốt: hsv

## 6. Ngưỡng

Chạy `python tools/calibrate.py runs/hsv_s0` với quy tắc F1 trên val: ngưỡng chọn = 0.3604, precision 0.840, recall 0.666. So với ngưỡng mặc định 0.25: precision 0.778, recall 0.693. Ngưỡng cao hơn đổi 0.027 recall lấy 0.062 precision; vì bỏ sót đắt hơn báo nhầm, nếu triển khai thật nên cân nhắc ngưỡng thấp hơn (`--rule recall`).

## 7. Test (một lần)

Đánh giá test đúng 1 lần, với ngưỡng 0.3604 chọn trên val: `python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --split test --final --reuse`. Kết quả trên 200 ảnh test: mAP50-95 = 0.5237, mAP50 = 0.7236, precision = 0.828, recall = 0.678. Số lượt theo `runs/TEST_LOG.txt`: 1 lần. Số test cao hơn val một chút (0.5237 so với 0.5128 của hsv_s0), nhưng test chỉ 200 ảnh và khoảng chênh nằm trong mức nhiễu seed, nên không đọc đó là cải thiện.

## 8. Hạn chế và bước tiếp

Hạn chế: chỉ 2 seed (khoảng min–max chỉ cho thấy hướng, không chứng minh được; p tối thiểu là 0.5 với 2 seed), `wsd` và `lpft` chỉ chạy 1 seed, val 200 ảnh vừa dùng để chọn kỹ thuật và ngưỡng nên số val hơi lạc quan, một nguồn dữ liệu công trường, mỗi kỹ thuật chỉ thử một giá trị siêu tham số. Nếu có thêm 20 giờ GPU, tôi chạy ≥5 seed cho cả base, wsd, hsv rồi mới chốt, và thử `wsd` kết hợp `hsv`.

## 9. Cách chạy lại

Môi trường: Colab T4, Python 3.13, torch 2.14.1+cu130, ultralytics 8.4.226. Mở `notebooks/n20_colab.ipynb` trên Colab và chạy các ô theo thứ tự; notebook thực hiện các lệnh sau.
```bash
pip install -r requirements.txt
python tools/prepare_data.py            # chia train/val/test 600/200/200
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/compare.py --a "runs/base_s*" --b "runs/hsv_s*" --metric map50_95
python tools/calibrate.py runs/hsv_s0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --split test --final --reuse
python verify.py
```
