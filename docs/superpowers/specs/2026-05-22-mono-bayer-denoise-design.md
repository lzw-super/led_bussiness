# 单通道 Bayer Mosaic 去噪网络设计

> 日期: 2026-05-22
> 状态: 已确认，待实现

## 1. 目标

基于 NoSkipDenoiseNetV2 构建一个输入/输出均为单通道 Bayer mosaic 的去噪网络 NoSkipDenoiseNetMono，配套完整的数据预处理、训练 pipeline，不改任何现有代码。

- 训练输入/输出: [B, 1, 256, 256]
- 推理输入/输出: [1, 1, 1280, 720]
- 参数量: ~144.3k (channels=16)
- 所有 NPU 算子兼容 (conv2d, deconv, depthwise_conv2d, max_pool, leaky_relu, add, pad)

## 2. 数据流

```
[预处理阶段 - 离线一次]
   ARW (Bayer raw)
     │
     ▼  rawpy.imread → raw_image_visible (单通道 mosaic, [Hraw, Wraw])
   原始 mosaic [Hraw, Wraw], uint16
     │  + metadata (raw_pattern, black/white_level, wb, ccm)
     ▼  滑窗裁剪成 patch（patch 尺寸为 2 的倍数, 默认 512, 起点强制偶数）
   patch [1, 512, 512], uint16
     │
     ▼  np.savez 保存
   *_mono/*.npz
     键: im=[1,512,512] uint16, raw_pattern, black_level[4,1,1], white_level[4,1,1], wb, ccm

[训练阶段 - 每个 iter]
   *.npz (im=[1,512,512])
     │
     ▼  RAWGTMonoDataset
         · 随机裁 256x256（起点强制偶数, 保 Bayer 对齐）
         · 输出 lq/gt 都是 [1, 256, 256] float32 (raw 数值域)
     │
     ▼  RAWImageDenoisingModelMono.feed_data
         · pack_raw_bayer_torch: [B,1,256,256] → [B,4,128,128]
         · noise_g(gt_4ch, scale, ratio) → 加噪后 lq_4ch (4ch, 归一化到 [0,1])
         · 同时 gt_4ch 归一化到 [0,1]
         · unpack_raw_bayer_torch: [B,4,128,128] → [B,1,256,256]
         · self.lq / self.gt 均为 [B,1,256,256] in [0,1]
     │
     ▼  net_g(lq) → output [B,1,256,256]
     ▼  L1Loss(output, gt)

[推理阶段 - ONNX 导出 / runtime]
   raw [1,1,1280,720] (已归一化到 [0,1] 的 mosaic)
     │
     ▼  NoSkipDenoiseNetMono(channels=16)
     │
     ▼  denoised [1,1,1280,720]
```

关键约束:
- 网络永远只见 1 通道 mosaic
- pack/unpack 是 model 内的临时操作，不出现在 ONNX 图里
- 推理 shape 1280x720: 1280%8=0, 720%8=0, 不触发 padding
- 训练 shape 256x256: 256%8=0, 不触发 padding

## 3. 网络结构

文件: `led/archs/no_skip_denoise_mono_arch.py`

参考 NoSkipDenoiseNetV2 的整体骨架，唯一改动是输入/输出通道数。

```
输入 [B, 1, H, W]  (H,W 任意, 内部 pad 到 8 的倍数)
   │
   ├─ InputConv: Conv2d(1 → 16, 3x3)
   │
   ├─ Enc1: DWS(16→32) + LeakyReLU + MaxPool(2)   [B, 32, H/2, W/2]
   ├─ Enc2: DWS(32→64) + LeakyReLU + MaxPool(2)   [B, 64, H/4, W/4]
   ├─ Enc3: DWS(64→96) + LeakyReLU + MaxPool(2)   [B, 96, H/8, W/8]
   │
   ├─ Bottleneck:
   │    Conv2d(96→96, 3x3, dilation=2) + LeakyReLU
   │    DWS(96→96)                     + LeakyReLU
   │
   ├─ Dec3: ConvT(96→64, 2,2) + DWS(64→64) + LeakyReLU   [B, 64, H/4, W/4]
   ├─ Dec2: ConvT(64→32, 2,2) + DWS(32→32) + LeakyReLU   [B, 32, H/2, W/2]
   ├─ Dec1: ConvT(32→16, 2,2) + DWS(16→16) + LeakyReLU   [B, 16, H,   W]
   │
   └─ OutputConv: Conv2d(16 → 1, 1x1)

输出 [B, 1, H, W]
```

与 NoSkipDenoiseNetV2 的差异:

| 位置 | V2 (4 通道) | Mono (1 通道) |
|---|---|---|
| input_conv  | Conv2d(4, 16, 3) | Conv2d(1, 16, 3) |
| output_conv | Conv2d(16, 4, 1) | Conv2d(16, 1, 1) |
| 其它层      | 不变             | 不变             |

参数量: ~144.3k (比 V2 少约 480 参数)

### 自测打印指标 (if __name__ == "__main__")

- 参数量与模型大小 (KB / MB)
- 在 (1,1,256,256) 与 (1,1,1280,720) 下的 FLOPs / MACs
- 前向 dry-run，校验输入/输出形状一致
- 最大中间特征图大小

### 注册

- `@ARCH_REGISTRY.register()`，类名 NoSkipDenoiseNetMono
- 通过 `led/archs/__init__.py` 的 `*_arch.py` 扫描机制自动加载

## 4. 数据预处理脚本

### 4.1 `scripts/data_preparation/extract_bayer_mono_subimages.py`

参考 `extract_bayer_subimages_with_metadata.py`，关键差异:

- 不调用 `pack_raw_bayer`，直接保留 `raw_vis` 为 `[1, H, W]` uint16
- 滑窗起点强制偶数 (x &= ~1, y &= ~1)
- 保留 raw_pattern 到 npz（训练时 pack 需要）
- 黑/白电平仍按 4 通道存（与 raw_pattern 对应）
- CLI: --data-path / --save-path / --suffix / --crop-size 512 / --step 512 / --thresh-size 512 / --n-thread 8

### 4.2 `scripts/data_preparation/bayer_mono_to_npy.py`

参考 `bayer_to_npy.py`，验证集/全图保留版本:

- 不调用 pack_raw_bayer，直接存 `raw_vis[None]` 为 `[1, Hraw, Wraw]` uint16
- 保留 raw_pattern 到 npz
- 用于全分辨率验证

### 4.3 `quick_op/preprocess_mono.sh`

并联脚本（不修改原 preprocess.sh）:

- 先调用 bayer_mono_to_npy.py 生成全图 npz（验证集）
- 再调用 extract_bayer_mono_subimages.py 生成训练 patches

## 5. Dataset 子类

文件: `led/data/raw_gt_mono_dataset.py`

```python
@DATASET_REGISTRY.register()
class RAWGTMonoDataset(data.Dataset):
    """1 通道 Bayer mosaic 数据集（未 pack）。
    npz 必含: im=[1,H,W] uint16, raw_pattern,
              black_level=[4,1,1], white_level=[4,1,1], wb, ccm
    """
```

- depack_meta: 读 npz → im float32 [1,H,W]、raw_pattern int [2,2]、black_level/white_level [4,1,1]、wb、ccm
- 也支持 postfix=None 时用 rawpy 直接读 .ARW
- __getitem__: 随机/中心裁 crop_size x crop_size，起点强制偶数
- 返回: lq, gt, ratio, black_level, white_level, wb, ccm, raw_pattern, lq_path, gt_path

## 6. Model 子类

文件: `led/models/raw_image_denoising_model_mono.py`

继承 RAWImageDenoisingModel，只 override feed_data 与 test。

### pack/unpack 工具函数

```python
def pack_raw_bayer_torch(mono, raw_pattern):
    """[B,1,H,W] + raw_pattern[2,2] → [B,4,H/2,W/2]，按 RGBG 顺序。"""

def unpack_raw_bayer_torch(packed, raw_pattern):
    """[B,4,H/2,W/2] → [B,1,H,W]，逆操作。"""
```

### feed_data 改写

1. gt/lq 都是 [B,1,H,W]
2. pack → [B,4,h,w] 进入 noise_g 加噪 + 归一化
3. unpack → [B,1,H,W] 喂网络
4. 验证/测试时不 pack/unpack，直接 1 通道推理

### 注册

- model_type: RAWImageDenoisingModelMono
- 通过 `led/models/__init__.py` 的 `*_model.py` 扫描自动注册

## 7. 配置 YAML

### 7.1 `options/base/network_g/no_skip_denoise_net_mono.yaml`

```yaml
network_g:
  type: NoSkipDenoiseNetMono
  inchannels: 1
  outchannels: 1
  channels: 16
```

### 7.2 `options/base/dataset/pretrain/SID_raw_gt_mono.yaml`

```yaml
datasets:
  train:
    name: RAWGT_Mono
    type: RAWGTMonoDataset
    dataroot: datasets/ICCV23-LED/Sony_train_long_patches_mono_512_512
    postfix: npz
    zero_clip: false
    ratio_range: [100, 300]
    use_patches: true
    use_hflip: true
    use_rot: true
    crop_size: 256
    load_in_mem: false
```

### 7.3 `options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml`

验证集，type 为 RAWGTMonoDataset，crop_size: ~，使用 Sony_npy_mono。

### 7.4 `options/base/pretrain/no_skip_denoise_net_mono.yaml`

与 V2 训练策略一致: Adam lr=8e-4, batch_size=16, total_iter=40000, L1Loss。

### 7.5 `options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml`

主配置，model_type: RAWImageDenoisingModelMono，复用原 noise_g_virtual.yaml 和 predefined_noise_g 权重。

## 8. 训练脚本

`quick_op/pretrain_mono.sh`:

```bash
PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
$PYTHON led/train.py -opt options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml --auto_resume
```

## 9. 交付清单

| # | 路径 | 类型 |
|---|---|---|
| 1 | `led/archs/no_skip_denoise_mono_arch.py` | 新增 |
| 2 | `led/data/raw_gt_mono_dataset.py` | 新增 |
| 3 | `led/models/raw_image_denoising_model_mono.py` | 新增 |
| 4 | `scripts/data_preparation/extract_bayer_mono_subimages.py` | 新增 |
| 5 | `scripts/data_preparation/bayer_mono_to_npy.py` | 新增 |
| 6 | `quick_op/preprocess_mono.sh` | 新增 |
| 7 | `quick_op/pretrain_mono.sh` | 新增 |
| 8 | `options/base/network_g/no_skip_denoise_net_mono.yaml` | 新增 |
| 9 | `options/base/dataset/pretrain/SID_raw_gt_mono.yaml` | 新增 |
| 10 | `options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml` | 新增 |
| 11 | `options/base/pretrain/no_skip_denoise_net_mono.yaml` | 新增 |
| 12 | `options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml` | 新增 |

不改动任何旧文件。

## 10. 风险与边界

1. **noise_g 接口**: 沿用父类 `self.noise_g(self.gt, scale, self.ratio, self.camera_id)` 签名，不修改 noise_generator，保证与已有预训练权重兼容。
2. **raw_pattern 一致性**: 同 batch 必须同 pattern（同相机即可保证）。model 端 raw_pattern[0] 取第 0 个。
3. **推理 1x1x1280x720**: 1280%8=0, 720%8=0，不触发 padding，ONNX 静态图形状就是 1x1x1280x720。
4. **训练 256x256**: 256%8=0，不触发 padding。
5. **pack/unpack 不进 ONNX**: onnx export 用 net_g(x) 输入直接 1ch，模型内部没有这两个算子。
