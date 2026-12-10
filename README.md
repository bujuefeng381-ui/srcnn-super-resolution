# SRCNN 图像超分辨率复现（PyTorch）

本仓库是对论文 **Image Super-Resolution Using Deep Convolutional Networks**（Dong et al., IEEE TPAMI 2016）的从零复现，包含 SRCNN 网络实现、T91 训练、Set5/Set14 评测与单图推理的完整流程。

- 论文：[arXiv:1501.00092](https://arxiv.org/abs/1501.00092)
- 官方项目页：http://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html

## 复现结果（Y 通道 PSNR / SSIM，T91 训练，Adam）

| 放大倍数 | Set5 双三次 | Set5 SRCNN | Set14 双三次 | Set14 SRCNN |
| --- | --- | --- | --- | --- |
| ×2 | 33.97 / 0.9332 | **35.29 / 0.9443** | 30.30 / 0.8750 | **31.03 / 0.8874** |
| ×3 | 30.62 / 0.8717 | **32.74 / 0.9096** | 27.56 / 0.7807 | **29.04 / 0.8217** |
| ×4 | 28.63 / 0.8136 | **30.17 / 0.8559** | 25.99 / 0.7084 | **27.07 / 0.7456** |

- 论文（ImageNet 训练）9-5-5 报告值：Set5 ×2 / ×3 / ×4 = 36.66 / 32.75 / 30.49 dB。本复现 ×3 与之几乎相同，×4 接近，×2 受限于 91 张图像的小训练集。
- 9-1-5 对照（×3）：Set5 32.30 dB，验证了“扩大映射层卷积核带来提升”的论文结论。
- 优化器对照（×3）：SGD+动量训练 4400 epoch 达 31.53 dB；Adam 训练 3000 epoch 达 32.74 dB。

## 环境

- Python 3.11，PyTorch 2.x（CUDA），见 `requirements.txt`
- 本仓库实验在 RTX 4060 Laptop (8 GB) 上完成

```bash
pip install -r requirements.txt
```

## 数据准备

将数据集整理为如下结构（`T91` 为 91 张训练图像；`Set5`/`Set14` 为测试集 HR/LR 图像对）：

```text
data/
├── T91/                 # 91 张训练图像（png/jpg）
└── bench/
    ├── Set5/            # img_001_x3_HR.png / img_001_x3_LR.png ...
    └── Set14/
```

数据来源：
- T91：Yang et al. 稀疏编码超分辨率论文的训练集（常见镜像仓库均可获取）
- Set5 / Set14：超分辨率标准基准，LR 图像由 MATLAB 双三次下采样生成

## 训练

```bash
# SRCNN 9-5-5，×3（论文建议的默认配置）
python train.py --scale 3 --arch 9-5-5 --epochs 8000 --val-every 200 --patience 8 \
    --out checkpoints/srcnn_9-5-5_x3.pth
```

- 网络结构：`conv9x9(64) + ReLU → conv5x5(32) + ReLU → conv5x5(1)`，无填充（valid）卷积，33×33 输入输出 17×17
- 损失：MSE；主模型优化器为 Adam（lr=2e-4，第 2000 epoch 衰减 ×0.1）；同时提供论文的 SGD + momentum 0.9 对照配置（`--optim sgd --lr1 1e-3 --lr3 1e-4`）
- 训练样本：T91 按步长 14 截取 33×33 子图，双三次下采样再上采样构造输入，在线做翻转/旋转增强

## 评测

```bash
python eval.py --checkpoint checkpoints/srcnn_9-5-5_x3.pth --scale 3 \
    --sets Set5,Set14 --out results/metrics_x3_955.csv --save-images
```

评测协议：RGB→YCbCr（BT.601，Y∈[16,235]），仅对 Y 通道超分，PSNR 以 255 为峰值，SSIM 采用高斯窗（σ=1.5）。

## 单图推理

```bash
python sr_infer.py --checkpoint checkpoints/srcnn_9-5-5_x3.pth --input path/to/image.png --output out.png
```

## 文件说明

```text
model.py       SRCNN 网络
data.py        训练子图构造与数据加载
train.py       训练脚本（含验证、早停、日志）
eval.py        测试集 PSNR/SSIM 评测
sr_infer.py    单幅图像超分辨率推理
utils.py       YCbCr 转换与 PSNR/SSIM 指标
check_data.py  数据集完整性检查
```

## 与论文的差异说明

- 论文最终结果在 ImageNet（约 39.6 万张图像）上训练 8×10⁸ 次反向传播；本复现按论文 4.1 节的小数据设置使用 T91（22,092 个样本），训练轮次受本机算力限制，因此 PSNR 略低于论文报告值，但相对双三次基线的增益与论文结论一致。
- 论文使用 SGD + momentum 0.9；本复现保留该配置作为对照实验（`--optim sgd`），主模型为在有限算力下加速收敛改用 Adam，两者在相同数据与网络上的对比见 results/metrics_x3_sgd.csv 与训练日志。
- 训练前将 Y 通道由 [16,235] 归一化到 [0,1]，推理时反归一化；这一处理与论文在归一化图像上训练的做法等价。
