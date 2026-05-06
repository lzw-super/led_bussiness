# Mix训练策略使用说明

## 概述

Mix训练策略是为 `UNetArch_tiny_mix` 模型设计的特殊训练方法。

**核心思想：**
- 将一个输入图像（4通道）使用两次不同的虚拟相机参数添加噪声
- 生成两个噪声图像（各4通道），拼接成8通道作为模型输入
- 模型输出4通道去噪结果

**优势：**
- 增加了训练数据的多样性
- 让模型学习不同相机噪声的联合特征
- 提升模型的泛化能力

## 文件结构

### 1. 模型文件
- **`led/archs/unet_tiny_arch_mix.py`**: 超轻量化UNet混合架构（输入8通道，输出4通道）
- **`led/models/raw_image_denoising_model_mix.py`**: Mix训练策略模型类

### 2. 配置文件

#### 数据集配置
- **`options/base/dataset/pretrain/SID_raw_gt_mix.yaml`**: Mix训练数据集配置（80x80分辨率）

#### 网络配置
- **`options/base/network_g/unet_tiny_mix.yaml`**: UNetArch_tiny_mix网络配置（不使用RepNR）
- **`options/base/network_g/repnr_unet_tiny_mix.yaml`**: 带RepNR的网络配置（可选）

#### 训练配置
- **`options/base/pretrain/tiny_mix.yaml`**: Mix训练策略配置
- **`options/base/val_and_logger_mix.yaml`**: 验证和日志配置

#### 预训练配置
- **`options/LED/pretrain/Tiny_LED_Pretrain_mix.yaml`**: 完整预训练配置

### 3. 训练脚本
- **`quick_op/pretrain.sh`**: 预训练启动脚本（已配置为使用Mix训练）

## 模型参数

```
模型名称: UNetArch_tiny_mix
输入形状: [B, 8, H, W]  (如 [1, 8, 82, 80])
输出形状: [B, 4, H, W]  (如 [1, 4, 82, 80])
总参数量: 178,692 (约178k)
模型大小: 698.02 KB
FLOPs: 336.29M
```

## 训练流程

### Mix训练策略流程图

```
输入图像 (GT)
    ↓
归一化处理
    ↓
┌───────┴───────┐
↓               ↓
虚拟相机1      虚拟相机2
(不同参数)     (不同参数)
↓               ↓
噪声图像1      噪声图像2
(4通道)        (4通道)
↓               ↓
└───────┬───────┘
        ↓
通道拼接 (8通道)
        ↓
    模型输入
        ↓
  UNetArch_tiny_mix
        ↓
    去噪输出 (4通道)
        ↓
    L1 Loss (与GT)
```

### 关键配置参数

**`Tiny_LED_Pretrain_mix.yaml`**:
```yaml
model_type: RAWImageDenoisingModelMix  # 使用Mix训练模型
mix_train: true                         # 启用Mix训练策略
```

**`unet_tiny_mix.yaml`**:
```yaml
network_g:
  type: UNetArch_tiny_mix
  inchannels: 8    # 输入8通道
  outchannels: 4   # 输出4通道
  channels: 32     # 基础通道数
```

## 如何使用

### 1. 准备数据集

确保数据集目录存在：
```bash
datasets/ICCV23-LED/Sony_train_long_patches_80_512/
```

每个 `.npz` 文件包含：
- `im`: 图像数据 (H, W, 4) - Bayer RAW格式
- `black_level`: 黑电平
- `white_level`: 白电平
- `wb`: 白平衡参数
- `ccm`: 色彩校正矩阵

### 2. 启动训练

```bash
bash quick_op/pretrain.sh
```

或手动运行：
```bash
python led/train.py \
    -opt options/LED/pretrain/Tiny_LED_Pretrain_mix.yaml \
    --force_yml name=YourExperimentName \
    datasets:train:dataroot=/path/to/your/dataset
```

### 3. 监控训练

训练日志保存在：
```
experiments/Tiny_LED_Pretrain_Mix_80_200k/
  ├── log.txt           # 训练日志
  ├── models/           # 模型权重
  │   ├── net_g_xxxx.pth
  │   └── net_g_xxxx.pth
  ├── training_state/   # 训练状态
  ├── tensorboard/      # TensorBoard日志
```

查看TensorBoard：
```bash
tensorboard --logdir experiments/Tiny_LED_Pretrain_Mix_80_200k/tensorboard
```

## 关键代码说明

### 1. 模型类 `RAWImageDenoisingModelMix`

核心方法 `optimize_parameters`:
```python
def optimize_parameters(self, current_iter):
    if hasattr(self, 'noise_g'):
        if self.mix_train:
            # 选择两个不同的相机
            camera_id_1 = torch.randint(0, num_cameras, (1,)).item()
            camera_id_2 = torch.randint(0, num_cameras, (1,)).item()

            # 两次噪声添加
            gt_1, lq_1, metadata_1 = self.noise_g(gt_normalized, scale, self.ratio, camera_id_1)
            gt_2, lq_2, metadata_2 = self.noise_g(gt_normalized, scale, self.ratio, camera_id_2)

            # 通道拼接
            self.lq = torch.cat([lq_1, lq_2], dim=1)  # [B, 8, H, W]
```

### 2. 数据集 `RAWGTDataset`

返回数据：
```python
{
    'lq': lq_im_patch,      # 清洁图像 (crop后)
    'gt': gt_im_patch,      # 清洁图像 (crop后)
    'ratio': ratio,         # 曝光比
    'black_level': black_level,
    'white_level': white_level,
    'wb': wb,
    'ccm': ccm,
}
```

注意：`lq` 和 `gt` 在数据集层面是相同的清洁图像，噪声在模型的 `optimize_parameters` 中动态添加。

## 禁用Mix训练

如果想使用标准训练（不使用Mix策略），修改配置：

```yaml
model_type: RAWImageDenoisingModelMix
mix_train: false  # 禁用Mix训练
```

此时模型会使用标准训练流程：
- 单次噪声添加
- 输入4通道，输出4通道
- 需要修改网络配置为 `inchannels: 4`

或直接使用：
```yaml
model_type: RAWImageDenoisingModel  # 标准模型
network_g:
  type: UNetArch_tiny
  inchannels: 4
  outchannels: 4
```

## 性能对比

| 训练策略 | 输入通道 | 输出通道 | 参数量 | 数据多样性 |
|---------|---------|---------|--------|-----------|
| Mix训练  | 8       | 4       | 178k   | 高（双相机）|
| 标准训练 | 4       | 4       | 177k   | 中（单相机）|

## 常见问题

### Q1: 为什么输入是82x80而不是80x80？

模型会自动padding到能被8整除的尺寸：
- 82 % 8 = 2 → 需要padding
- 80 % 8 = 0 → 不需要padding
- 最终padding后输入尺寸: 88x80

模型输出会自动裁剪恢复到原始尺寸82x80。

### Q2: 数据集需要特殊处理吗？

不需要。数据集提供4通道清洁图像，Mix训练在模型层面动态处理。

### Q3: 如何使用预训练模型？

```python
from led.archs.unet_tiny_arch_mix import UNetArch_tiny_mix
import torch

# 加载模型
model = UNetArch_tiny_mix(inchannels=8, outchannels=4, channels=32)
checkpoint = torch.load('path/to/model.pth')
model.load_state_dict(checkpoint['params'])

# 推理（需要提供8通道输入）
# 方式1: 使用两次不同噪声生成
lq_1 = generate_noise(gt, camera_params_1)
lq_2 = generate_noise(gt, camera_params_2)
lq_mix = torch.cat([lq_1, lq_2], dim=1)  # [B, 8, H, W]

# 方式2: 如果只有单个噪声图像，可以复制通道
lq_single = generate_noise(gt, camera_params)  # [B, 4, H, W]
lq_mix = torch.cat([lq_single, lq_single], dim=1)  # [B, 8, H, W]

output = model(lq_mix)  # [B, 4, H, W]
```

## 后续改进方向

1. **多种拼接策略**: 尝试其他通道组合方式（如差分、加权等）
2. **自适应相机选择**: 根据图像特征动态选择相机参数
3. **多尺度训练**: 支持不同分辨率输入
4. **知识蒸馏**: 将Mix模型作为学生网络，从大模型学习

---

创建时间: 2026-04-23
最后更新: 2026-04-23