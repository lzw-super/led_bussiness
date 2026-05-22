"""
Simple UNet test with ONNX export and inference
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
import os


class SimpleUNet(nn.Module):
    """
    简单UNet网络，深度为1

    标准UNet结构特点（即使深度为1也要保留）：
    1. 编码器：卷积 + 下采样（池化）
    2. 解码器：上采样 + 与编码器特征拼接（跳跃连接） + 卷积
    3. 输出层：最终输出卷积

    跳跃连接是UNet的核心，用于保留编码器的细节信息
    """

    def __init__(self):
        super().__init__()
        # ==================== 编码器 ====================
        # 第1层卷积：输入1通道 → 输出2通道，保留特征用于跳跃连接
        self.conv1_1 = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=1)
        # self.conv1_2 = nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1)
        # 下采样：尺寸减半
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # ==================== 瓶颈层 ====================
        # 深度为1时，瓶颈层可选，这里添加一个增加表达能力
        # self.bottleneck = nn.Conv2d(2, 4, kernel_size=3, stride=1, padding=1)

        # ==================== 解码器 ====================
        # 上采样：尺寸恢复，通道数从2 → 2
        self.up1 = nn.ConvTranspose2d(2, 2, kernel_size=2, stride=2)
        # 拼接后通道数为 2 + 2 = 4（跳跃连接）
        self.conv_up1_1 = nn.Conv2d(4, 2, kernel_size=3, stride=1, padding=1)
        # self.conv_up1_2 = nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1)

        # ==================== 输出层 ====================
        self.conv_out = nn.Conv2d(2, 1, kernel_size=1, stride=1)

    def forward(self, x):
        # 编码器
        conv1 = F.relu(self.conv1_1(x))
        # conv1 = F.relu(self.conv1_2(conv1))  # 保留用于跳跃连接
        pool1 = self.pool1(conv1)  # 下采样

        # 瓶颈层
        # bn = F.relu(self.bottleneck(pool1))

        # 解码器
        up1 = self.up1(pool1)  # 上采样
        # 跳跃连接：拼接编码器特征
        up1 = torch.cat([up1, conv1], dim=1)  # 通道拼接: 2 + 2 = 4
        conv_up1 = F.relu(self.conv_up1_1(up1))
        # conv_up1 = F.relu(self.conv_up1_2(conv_up1))

        # 输出层
        out = self.conv_out(conv_up1)
        return out


def main():
    # 设置输出目录
    output_dir = os.path.dirname(os.path.abspath(__file__))
    onnx_path = os.path.join(output_dir, "simple_unet.onnx")
    input_npy_path = os.path.join(output_dir, "input_data.npy")
    output_npy_path = os.path.join(output_dir, "output_data.npy")

    # 创建模型
    model = SimpleUNet()
    model.eval()

    # 模拟输入数据：uint8格式，shape为1x1x1280x720
    input_data = np.random.randint(0, 256, size=(1, 1, 1280, 720), dtype=np.uint8)
    # 转换为float32用于PyTorch和ONNX
    input_tensor = torch.from_numpy(input_data.astype(np.float32))

    # 导出为ONNX
    print("Exporting model to ONNX...")
    torch.onnx.export(
        model,
        input_tensor,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=11
    )
    print(f"ONNX model saved to: {onnx_path}")

    # 加载ONNX模型并推理
    print("Loading ONNX model and running inference...")
    session = ort.InferenceSession(onnx_path)

    # ONNX推理输入需要float32
    input_float = input_data.astype(np.float32)
    outputs = session.run(["output"], {"input": input_float})
    output_data = outputs[0]

    print(f"Input shape: {input_data.shape}")
    print(f"Output shape: {output_data.shape}")

    # 保存输入和输出为npy文件（保存原始uint8输入和float32输出）
    np.save(input_npy_path, input_data)
    np.save(output_npy_path, output_data)
    print(f"Input saved to: {input_npy_path}")
    print(f"Output saved to: {output_npy_path}")
    print("Done!")


if __name__ == "__main__":
    main()