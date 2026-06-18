"""
将 embedded_denoise_arch 系列训练权重融合为部署权重.

与 RepNR 系统的 deploy_pth.py 不同:
    RepNR 需要把 align_weights/align_biases 融合到主卷积,
    而 embedded_denoise_arch 内部的 RepEdgeConv 自带 switch_to_deploy(),
    可把训练期的 3x3 + 1x1 + identity + Sobel/Laplacian 边缘分支
    精确融合为一个 3x3 Conv2d.

工作流程:
    1. 按 network_g yaml 构建 deploy=False 的训练态模型;
    2. 加载训练权重 (params);
    3. switch_to_deploy() -> 内部所有 RepEdgeConv 替换为单个 fused_conv;
    4. 在样本输入上数值验证 deploy 前后输出一致;
    5. 保存部署权重, 训练态 yaml 仍可直接加载 (因为顶层网络类不变).

使用方法:
    python scripts/embedded_deploy_pth.py \
        -p experiments/xxx/models/net_g_latest.pth \
        -opt options/base/network_g/repedge_downsample_denoise_net.yaml \
        --output_path experiments/xxx/models/net_g_latest_deploy.pth
"""

import argparse
import os
from copy import deepcopy

import torch

from led.archs import build_network
from led.utils.options import yaml_load


def _strip_module_prefix(state_dict):
    out = deepcopy(state_dict)
    for k, v in deepcopy(state_dict).items():
        if k.startswith("module."):
            out[k[7:]] = v
            out.pop(k)
    return out


def load_state_dict(net, load_path, param_key="params"):
    ckpt = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key not in ckpt and "params" in ckpt:
        print(f"  [提示] 未找到 {param_key}, 使用 params")
        param_key = "params"
    state = _strip_module_prefix(ckpt[param_key])
    net.load_state_dict(state, strict=True)
    return net


def main():
    parser = argparse.ArgumentParser(
        description="将 embedded_denoise_arch 训练权重融合为部署权重"
    )
    parser.add_argument(
        "-p", "--pretrained_network", type=str, required=True,
        help="训练态权重 .pth 路径",
    )
    parser.add_argument(
        "-opt", "--network_options", type=str, required=True,
        help="network_g YAML 配置文件路径",
    )
    parser.add_argument(
        "--output_path", type=str, default=None,
        help="部署权重保存路径, 默认在源文件名后加 _deploy",
    )
    parser.add_argument(
        "--param_key", type=str, default="params",
        help="源权重键名, 默认 params",
    )
    parser.add_argument(
        "--input_height", type=int, default=360,
        help="验证 deploy 前后输出一致性时使用的输入高度, 必须能被 downscale 整除",
    )
    parser.add_argument(
        "--input_width", type=int, default=640,
        help="验证 deploy 前后输出一致性时使用的输入宽度",
    )
    parser.add_argument(
        "--skip_verify", action="store_true",
        help="跳过 deploy 前后输出一致性验证 (调试用)",
    )
    args = parser.parse_args()

    if args.output_path is None:
        base_name = os.path.splitext(os.path.basename(args.pretrained_network))[0]
        output_dir = os.path.dirname(args.pretrained_network)
        args.output_path = os.path.join(output_dir, f"{base_name}_deploy.pth")

    print("=" * 60)
    print("Embedded denoise arch: 训练权重 -> 部署权重")
    print("=" * 60)
    print(f"源权重: {args.pretrained_network}")
    print(f"配置  : {args.network_options}")
    print(f"输出  : {args.output_path}")

    opt_dict = yaml_load(args.network_options)
    if "network_g" not in opt_dict:
        raise ValueError("配置文件缺少 network_g 字段")
    if "repnr_opt" in opt_dict:
        raise ValueError(
            "embedded 模型不应包含 repnr_opt, 请使用 scripts/deploy_pth.py"
        )

    net_cfg = dict(opt_dict["network_g"])
    if net_cfg.get("deploy", False):
        raise ValueError("network_g.deploy 已为 True, 不需要再融合")

    # 1. 构建训练态网络并加载权重
    print("\n构建训练态网络 (deploy=False) ...")
    net = build_network(net_cfg)
    total_train = sum(p.numel() for p in net.parameters())
    print(f"  训练态参数量: {total_train:,d}")

    print("加载训练权重 ...")
    load_state_dict(net, args.pretrained_network, param_key=args.param_key)
    net.eval()

    # 2. 数值验证 deploy 前后输出一致
    if not args.skip_verify:
        print("\n验证 deploy 前后输出一致性 ...")
        dummy = torch.randn(1, net_cfg.get("img_channel", 4), args.input_height, args.input_width)
        with torch.no_grad():
            y_train = net(dummy.clone())

    # 3. switch_to_deploy
    print("\n执行 switch_to_deploy() ...")
    if not hasattr(net, "switch_to_deploy"):
        raise RuntimeError(
            f"{net.__class__.__name__} 缺少 switch_to_deploy 方法, "
            "请检查 arch 是否继承自 embedded_denoise_arch"
        )
    net.switch_to_deploy()
    total_deploy = sum(p.numel() for p in net.parameters())
    print(f"  部署态参数量: {total_deploy:,d}")
    print(f"  参数节省: {total_train - total_deploy:,d}")

    # 4. 验证融合后输出
    if not args.skip_verify:
        with torch.no_grad():
            y_deploy = net(dummy)
        max_diff = (y_train - y_deploy).abs().max().item()
        mean_diff = (y_train - y_deploy).abs().mean().item()
        print(f"  deploy 前后最大绝对差: {max_diff:.3e}")
        print(f"  deploy 前后平均绝对差: {mean_diff:.3e}")
        if max_diff > 1e-3:
            print("  [警告] deploy 前后输出差异较大, 请检查融合实现")

    # 5. 保存部署权重
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save({"params": net.state_dict()}, args.output_path)
    print(f"\n部署权重保存成功: {args.output_path}")
    print(f"  文件大小: {os.path.getsize(args.output_path) / 1024:.2f} KB")

    print("=" * 60)


if __name__ == "__main__":
    main()
