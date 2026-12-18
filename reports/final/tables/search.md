Parameter|ResNet-18|DINOv2 (frozen)|DINOv2 (fine-tuned, 2 blocks)
---|---|---|---
backbone_lr|2e-05–0.0002 (log) → **0.00019948**|—|2e-06–2e-05 (log) → **2.5044e-06**
batch_size|8, 16 → **8**|8, 16 → **8**|8, 16 → **8**
beta|0.5, 1.0 → **1**|0.5, 1.0 → **—**|0.5, 1.0 → **—**
dropout|0.0, 0.25, 0.5 → **0.5**|0.0, 0.25, 0.5 → **0.25**|0.0, 0.25, 0.5 → **0.5**
head_lr|0.0001–0.003 (log) → **0.00026276**|0.0001–0.003 (log) → **0.00072779**|0.0001–0.003 (log) → **0.00019722**
layer|—|last, fourth, eighth, mean4 → **eighth**|—
loss|smooth_l1, mse → **smooth_l1**|smooth_l1, mse → **mse**|smooth_l1, mse → **mse**
weight_decay|1e-06–0.01 (log) → **0.00012599**|1e-06–0.01 (log) → **2.3206e-06**|1e-06–0.01 (log) → **0.00011401**
width|—|128, 256 → **256**|128, 256 → **128**
