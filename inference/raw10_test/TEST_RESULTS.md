# RAW10 噪声模型测试结果报告

## 测试配置

**测试时间**: 2026-06-02
**预训练模型**: experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest.pth
**网络架构**: NoSkipDenoiseNetV2 (channels=16, 参数约145k)
**测试数据**: /home/shared_files/datasets/led/fintune-dataset/
**图像尺寸**: 1280x720 (RAW10, RGGB bayer)
**黑电平**: 64 (10-bit RAW)
**白电平**: 1023 (10-bit RAW)

## 测试结果汇总

### 配对1 (noisy_1.bin / clean_1.bin)

| Ratio | Noisy PSNR | Denoised PSNR | Improvement | 备注 |
|-------|-----------|--------------|------------|------|
| 1.0x  | 19.74 dB  | 18.71 dB     | **-1.03 dB** | 性能下降⚠️ |
| 4.0x  | 12.03 dB  | 22.19 dB     | **+10.16 dB** | 显著提升⭐ |
| 8.0x  | 4.78 dB   | 13.48 dB     | **+8.71 dB** | 良好提升 |
| 16.0x | 1.43 dB   | 8.43 dB      | **+7.00 dB** | 中等提升 |
| 32.0x | 1.43 dB   | 5.22 dB      | **+3.79 dB** | 小幅提升 |

### 配对2 (noisy_2.bin / clean_2.bin)

| Ratio | Noisy PSNR | Denoised PSNR | Improvement | 备注 |
|-------|-----------|--------------|------------|------|
| 4.0x  | 11.88 dB  | 25.44 dB     | **+13.55 dB** | 最佳性能⭐⭐⭐ |
| 8.0x  | 4.59 dB   | 13.04 dB     | **+8.45 dB** | 良好提升 |
| 16.0x | 1.51 dB   | 7.48 dB      | **+5.98 dB** | 中等提升 |
| 32.0x | 1.36 dB   | 5.12 dB      | **+3.77 dB** | 小幅提升 |

## 关键发现

### 1. 最佳性能区域

**ratio=4时表现最佳**：
- 配对2提升达 **13.55dB**（最佳结果）
- 配对1提升达 **10.16dB**
- 这符合预训练模型的训练噪声范围（100-300，约对应ratio 4-8）

### 2. 性能随噪声强度的变化趋势

**噪声强度越低，提升幅度越大**：
```
ratio=4  → ratio=8:  提升幅度减少约2dB
ratio=8  → ratio=16: 提升幅度减少约1.5dB
ratio=16 → ratio=32: 提升幅度减少约3dB
```

**解释**：
- 预训练模型在中等噪声强度（ratio 4-8）效果最好
- 极低噪声（ratio 1）反而引入伪影，导致性能下降
- 极高噪声（ratio 32）时提升有限，因为原始图像质量已很差

### 3. 低噪声场景的负面影响

**ratio=1时性能下降**：
- 这说明预训练模型不适合低噪声场景
- 原因：模型过度平滑处理，引入额外的模糊或伪影
- 建议：在低噪声场景（ratio<2）时，应直接使用原始图像而不进行去噪

### 4. 配对间的差异

**配对2比配对1表现更好**：
- ratio=4时：配对2提升13.55dB vs 配对1提升10.16dB（相差+3.4dB）
- 可能原因：配对2的噪声特征与预训练模型的虚拟噪声更接近

## 可视化结果

所有可视化对比图保存在 `inference/raw10_test/` 目录：

**对比图格式**：
- 左上：Noisy Input（噪声图）
- 左中：Denoised Output（去噪结果）
- 左下：Ground Truth（干净图）
- 右侧：Difference（去噪与干净图的差异）

**推荐查看**：
1. `pair2_ratio4.0_comparison_ratio4.png` - 最佳性能对比（+13.55dB）
2. `pair1_ratio1.0_comparison_ratio1.png` - 低噪声场景失败案例
3. `pair1_ratio4.0_comparison_ratio4.png` - 高噪声场景成功案例

## 结论与建议

### 适用场景

**推荐使用条件**：
- 数字增益倍数：**ratio 4-16**（最佳 4-8）
- 对应ISO场景：ISO 400-3200（假设base ISO 100）
- 噪声强度：中等到高噪声

**不推荐使用条件**：
- 数字增益倍数：< ratio 2（低噪声场景）
- 对应ISO场景：< ISO 200

### 下一步建议

1. **针对特定相机微调**：
   - 使用实际采集的配对数据进行微调（使用LED pipeline）
   - 预期提升：+2-5dB（相比预训练模型）

2. **调整训练配置**：
   - 扩展虚拟噪声范围（100-500），覆盖更高的ratio值
   - 增加训练迭代次数（40k → 100k）

3. **部署优化**：
   - 使用 `led/scripts/deploy_pth.py` 融合RepNR结构
   - 导出ONNX模型用于边缘端部署

4. **进一步测试**：
   - 测试更精细的ratio值（3, 5, 6, 7）找到最优增益
   - 测试不同场景的数据集（室外、室内、夜景等）

## 测试脚本

**脚本位置**: `scripts/test_raw10_model.py`

**使用方法**:
```bash
python scripts/test_raw10_model.py \
    -p experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest.pth \
    --ratios 4 8 16 \
    --pairs 1 2 \
    --black_level 64 \
    --white_level 1023
```

**输出文件**:
- 可视化对比图：`inference/raw10_test/*_comparison_ratio*.png`
- 单独图像：`inference/raw10_test/*_noisy.png`, `*_denoised.png`, `*_clean.png`