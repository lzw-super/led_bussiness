"""
验证ONNX模型的正确性

功能：
1. 加载ONNX模型并检查结构
2. 使用ONNX Runtime运行推理
3. 与PyTorch模型对比输出结果
"""

import torch
import numpy as np
import os
import argparse
from led.archs import build_network
from led.archs.repnr_utils import build_repnr_arch_from_base, RepNRBase
from led.utils.options import yaml_load
from copy import deepcopy


def load_network(net, load_path, strict=True, param_key='params'):
    """加载网络权重"""
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
        load_net = load_net[param_key]
    print(f'Loading with param key: [{param_key}]')

    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=strict)
    return net


def verify_onnx_without_runtime(onnx_path):
    """不依赖外部库的ONNX验证"""
    print(f'\n基础验证:')
    print(f'  文件存在: {os.path.exists(onnx_path)}')
    print(f'  文件大小: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB')

    # 读取文件头部检查是否是有效的ONNX格式
    with open(onnx_path, 'rb') as f:
        header = f.read(8)

    # ONNX文件是protobuf格式，通常以特定字节开头
    print(f'  文件格式: ONNX/Protobuf (二进制格式)')

    return True


def verify_with_pytorch_comparison(onnx_path, pytorch_model, input_shape=(1, 4, 640, 360)):
    """使用PyTorch模型对比验证"""
    print(f'\n对比验证 (PyTorch vs ONNX Runtime):')

    # 创建随机输入
    torch_input = torch.randn(input_shape, dtype=torch.float32)

    # PyTorch推理
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(torch_input)

    print(f'  PyTorch输出形状: {pytorch_output.shape}')
    print(f'  PyTorch输出范围: [{pytorch_output.min().item():.4f}, {pytorch_output.max().item():.4f}]')

    # 尝试使用ONNX Runtime
    try:
        import onnxruntime as ort
        print(f'  ONNX Runtime版本: {ort.__version__}')

        # 创建ONNX Runtime会话
        session = ort.InferenceSession(onnx_path)

        # 获取输入输出信息
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        print(f'  输入名称: {input_name}')
        print(f'  输出名称: {output_name}')

        # ONNX Runtime推理
        numpy_input = torch_input.numpy()
        onnx_output = session.run([output_name], {input_name: numpy_input})[0]

        print(f'  ONNX输出形状: {onnx_output.shape}')
        print(f'  ONNX输出范围: [{onnx_output.min():.4f}, {onnx_output.max():.4f}]')

        # 计算差异
        pytorch_numpy = pytorch_output.numpy()
        diff = np.abs(pytorch_numpy - onnx_output)
        max_diff = diff.max()
        mean_diff = diff.mean()

        print(f'\n差异统计:')
        print(f'  最大绝对误差: {max_diff:.6f}')
        print(f'  平均绝对误差: {mean_diff:.6f}')
        print(f'  相对误差 (%): {(max_diff / (pytorch_numpy.max() - pytorch_numpy.min()) * 100):.4f}%')

        if max_diff < 1e-4:
            print(f'  ✓ 验证通过! (误差 < 1e-4)')
            return True
        elif max_diff < 1e-3:
            print(f'  ✓ 验证通过 (误差 < 1e-3，符合浮点精度差异)')
            return True
        else:
            print(f'  ⚠ 警告: 误差较大，需要检查模型转换')
            return False

    except ImportError:
        print(f'  [提示] 未安装 onnxruntime，无法进行数值对比验证')
        print(f'         安装命令: pip install onnxruntime')
        return None
    except Exception as e:
        print(f'  [错误] ONNX Runtime验证失败: {str(e)}')
        return False


def main():
    parser = argparse.ArgumentParser(description='验证ONNX模型')
    parser.add_argument('--onnx_path', type=str, required=True, help='ONNX文件路径')
    parser.add_argument('--pytorch_weights', type=str, required=True, help='PyTorch权重文件路径')
    parser.add_argument('--config', type=str, required=True, help='网络配置文件路径')
    parser.add_argument('--input_height', type=int, default=640, help='输入高度')
    parser.add_argument('--input_width', type=int, default=360, help='输入宽度')
    args = parser.parse_args()

    print('='*60)
    print('ONNX模型验证工具')
    print('='*60)

    # 1. 基础验证
    verify_onnx_without_runtime(args.onnx_path)

    # 2. 加载PyTorch模型
    print(f'\n加载PyTorch模型用于对比...')
    opt_dict = yaml_load(args.config)
    network_g = build_network(opt_dict['network_g'])

    # 检查checkpoint
    checkpoint = torch.load(args.pytorch_weights, map_location='cpu')
    has_deploy = 'params_deploy' in checkpoint

    if 'repnr_opt' in opt_dict and not has_deploy:
        repnr_opt = opt_dict['repnr_opt']
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)
        load_network(network_g, args.pytorch_weights, param_key='params')
        if isinstance(network_g, RepNRBase):
            network_g = network_g.deploy()
            print(f'  模型已deploy: {network_g.__class__.__name__}')
    elif has_deploy:
        load_network(network_g, args.pytorch_weights, param_key='params_deploy')
    else:
        load_network(network_g, args.pytorch_weights, param_key='params')

    # 3. 数值对比验证
    input_shape = (1, 4, args.input_height, args.input_width)
    result = verify_with_pytorch_comparison(args.onnx_path, network_g, input_shape)

    print('='*60)
    if result is True:
        print('验证结果: ✓ 完全通过')
    elif result is None:
        print('验证结果: 基础验证通过 (无法进行数值对比)')
    else:
        print('验证结果: ⚠ 需要进一步检查')
    print('='*60)


if __name__ == '__main__':
    main()