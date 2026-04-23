"""
详细的ONNX模型验证脚本

功能：
1. 输出尺寸验证
2. 数值精度对比（多次随机输入测试）
3. 边界值测试（极小、极大、全零输入）
4. 推理速度对比（PyTorch vs ONNX Runtime）
5. 参数量对比
6. 不同输入尺寸兼容性测试
"""

import torch
import numpy as np
import os
import argparse
import time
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

    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=strict)
    return net


def print_header(title):
    """打印标题头"""
    print(f'\n{"="*60}')
    print(f'{title}')
    print(f'{"="*60}')


def print_section(title):
    """打印小节头"""
    print(f'\n--- {title} ---')


def test_single_input(pytorch_model, onnx_session, input_tensor, test_name='随机输入'):
    """单次输入测试"""
    # PyTorch推理
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(input_tensor)

    # ONNX推理
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    onnx_output = onnx_session.run([output_name], {input_name: input_tensor.numpy()})[0]

    # 计算指标
    pytorch_numpy = pytorch_output.numpy()
    diff = np.abs(pytorch_numpy - onnx_output)

    max_diff = diff.max()
    mean_diff = diff.mean()
    relative_error = max_diff / (pytorch_numpy.max() - pytorch_numpy.min() + 1e-8) * 100

    print(f'\n{test_name}:')
    print(f'  输入范围: [{input_tensor.min().item():.4f}, {input_tensor.max().item():.4f}]')
    print(f'  PyTorch输出: shape={pytorch_numpy.shape}, range=[{pytorch_numpy.min():.4f}, {pytorch_numpy.max():.4f}]')
    print(f'  ONNX输出:    shape={onnx_output.shape}, range=[{onnx_output.min():.4f}, {onnx_output.max():.4f}]')
    print(f'  最大误差: {max_diff:.8f}')
    print(f'  平均误差: {mean_diff:.8f}')
    print(f'  相对误差: {relative_error:.4f}%')

    return {
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'relative_error': relative_error,
        'shape_match': pytorch_numpy.shape == onnx_output.shape
    }


def test_multiple_random_inputs(pytorch_model, onnx_session, input_shape, num_tests=10):
    """多次随机输入测试"""
    print_section(f'多次随机输入测试 (共{num_tests}次)')

    all_results = []
    for i in range(num_tests):
        input_tensor = torch.randn(input_shape, dtype=torch.float32)
        result = test_single_input(pytorch_model, onnx_session, input_tensor, f'测试 #{i+1}')
        all_results.append(result)

    # 统计汇总
    max_diffs = [r['max_diff'] for r in all_results]
    mean_diffs = [r['mean_diff'] for r in all_results]
    relative_errors = [r['relative_error'] for r in all_results]

    print(f'\n统计汇总:')
    print(f'  最大误差: max={max(max_diffs):.8f}, avg={np.mean(max_diffs):.8f}')
    print(f'  平均误差: max={max(mean_diffs):.8f}, avg={np.mean(mean_diffs):.8f}')
    print(f'  相对误差: max={max(relative_errors):.4f}%, avg={np.mean(relative_errors):.4f}%')
    print(f'  所有测试形状匹配: {all(r["shape_match"] for r in all_results)}')

    return all_results


def test_boundary_inputs(pytorch_model, onnx_session, input_shape):
    """边界值测试"""
    print_section('边界值测试')

    results = []

    # 1. 极小值输入
    small_input = torch.full(input_shape, 0.001, dtype=torch.float32)
    result = test_single_input(pytorch_model, onnx_session, small_input, '极小值输入 (0.001)')
    results.append(('极小值', result))

    # 2. 中等值输入
    medium_input = torch.full(input_shape, 0.5, dtype=torch.float32)
    result = test_single_input(pytorch_model, onnx_session, medium_input, '中等值输入 (0.5)')
    results.append(('中等值', result))

    # 3. 接近饱和值输入
    large_input = torch.full(input_shape, 0.99, dtype=torch.float32)
    result = test_single_input(pytorch_model, onnx_session, large_input, '接近饱和值输入 (0.99)')
    results.append(('接近饱和', result))

    # 4. 全零输入
    zero_input = torch.zeros(input_shape, dtype=torch.float32)
    result = test_single_input(pytorch_model, onnx_session, zero_input, '全零输入')
    results.append(('全零', result))

    return results


def test_inference_speed(pytorch_model, onnx_session, input_shape, num_runs=100):
    """推理速度对比"""
    print_section(f'推理速度对比 (预热10次 + 测试{num_runs}次)')

    input_tensor = torch.randn(input_shape, dtype=torch.float32)
    input_numpy = input_tensor.numpy()
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name

    # PyTorch预热
    pytorch_model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = pytorch_model(input_tensor)

    # PyTorch测试
    pytorch_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = pytorch_model(input_tensor)
            end = time.perf_counter()
            pytorch_times.append(end - start)

    # ONNX预热
    for _ in range(10):
        _ = onnx_session.run([output_name], {input_name: input_numpy})[0]

    # ONNX测试
    onnx_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = onnx_session.run([output_name], {input_name: input_numpy})[0]
        end = time.perf_counter()
        onnx_times.append(end - start)

    # 统计
    pytorch_avg = np.mean(pytorch_times) * 1000  # 转换为毫秒
    pytorch_std = np.std(pytorch_times) * 1000
    onnx_avg = np.mean(onnx_times) * 1000
    onnx_std = np.std(onnx_times) * 1000

    speedup = pytorch_avg / onnx_avg if onnx_avg > 0 else 0

    print(f'\nPyTorch推理:')
    print(f'  平均耗时: {pytorch_avg:.3f} ms')
    print(f'  标准差:   {pytorch_std:.3f} ms')
    print(f'\nONNX Runtime推理:')
    print(f'  平均耗时: {onnx_avg:.3f} ms')
    print(f'  标准差:   {onnx_std:.3f} ms')
    print(f'\n速度对比:')
    print(f'  ONNX加速比: {speedup:.2f}x')
    if speedup > 1:
        print(f'  ✓ ONNX推理更快')
    else:
        print(f'  ⚠ PyTorch推理更快')

    return {
        'pytorch_avg_ms': pytorch_avg,
        'onnx_avg_ms': onnx_avg,
        'speedup': speedup
    }


def test_different_input_sizes(pytorch_model, onnx_session, base_height=640, base_width=360):
    """不同输入尺寸兼容性测试"""
    print_section('不同输入尺寸兼容性测试')

    test_sizes = [
        (128, 128),
        (256, 256),
        (base_height, base_width),  # 原始尺寸
        (720, 480),
    ]

    results = []
    for h, w in test_sizes:
        input_shape = (1, 4, h, w)
        try:
            input_tensor = torch.randn(input_shape, dtype=torch.float32)

            # PyTorch推理
            pytorch_model.eval()
            with torch.no_grad():
                pytorch_output = pytorch_model(input_tensor)

            # ONNX推理
            input_name = onnx_session.get_inputs()[0].name
            output_name = onnx_session.get_outputs()[0].name
            onnx_output = onnx_session.run([output_name], {input_name: input_tensor.numpy()})[0]

            shape_match = pytorch_output.shape == onnx_output.shape
            max_diff = np.abs(pytorch_output.numpy() - onnx_output).max()

            print(f'  尺寸 {h}x{w}: shape_match={shape_match}, max_diff={max_diff:.8f}')
            results.append({
                'size': (h, w),
                'shape_match': shape_match,
                'max_diff': max_diff,
                'success': True
            })
        except Exception as e:
            print(f'  尺寸 {h}x{w}: 失败 - {str(e)}')
            results.append({
                'size': (h, w),
                'success': False,
                'error': str(e)
            })

    return results


def compare_model_info(pytorch_model, onnx_path):
    """模型信息对比"""
    print_section('模型信息对比')

    # PyTorch模型信息
    pytorch_params = sum(p.numel() for p in pytorch_model.parameters())
    pytorch_size_mb = pytorch_params * 4 / (1024 * 1024)

    print(f'\nPyTorch模型:')
    print(f'  类型: {pytorch_model.__class__.__name__}')
    print(f'  参数量: {pytorch_params:,d}')
    print(f'  内存大小: {pytorch_size_mb:.2f} MB')

    # ONNX模型信息
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    print(f'\nONNX模型:')
    print(f'  文件大小: {onnx_size_mb:.2f} MB')

    print(f'\n对比:')
    print(f'  参数量比例: ONNX / PyTorch = {onnx_size_mb / pytorch_size_mb:.2f}')
    print(f'  (ONNX文件包含参数权重，约为参数量×4字节)')


def main():
    parser = argparse.ArgumentParser(description='详细的ONNX模型验证')
    parser.add_argument('--onnx_path', type=str, required=True, help='ONNX文件路径')
    parser.add_argument('--pytorch_weights', type=str, required=True, help='PyTorch权重路径')
    parser.add_argument('--config', type=str, required=True, help='网络配置文件路径')
    parser.add_argument('--input_height', type=int, default=640, help='输入高度')
    parser.add_argument('--input_width', type=int, default=360, help='输入宽度')
    parser.add_argument('--num_random_tests', type=int, default=10, help='随机测试次数')
    parser.add_argument('--num_speed_tests', type=int, default=100, help='速度测试次数')
    args = parser.parse_args()

    print_header('ONNX模型详细验证工具')

    # 1. 加载模型
    print('\n加载模型...')
    opt_dict = yaml_load(args.config)
    network_g = build_network(opt_dict['network_g'])

    checkpoint = torch.load(args.pytorch_weights, map_location='cpu')
    has_deploy = 'params_deploy' in checkpoint

    if 'repnr_opt' in opt_dict and not has_deploy:
        repnr_opt = opt_dict['repnr_opt']
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)
        load_network(network_g, args.pytorch_weights, param_key='params')
        if isinstance(network_g, RepNRBase):
            network_g = network_g.deploy()
            print(f'  RepNR模型已deploy')
    elif has_deploy:
        load_network(network_g, args.pytorch_weights, param_key='params_deploy')
    else:
        load_network(network_g, args.pytorch_weights, param_key='params')

    # 加载ONNX
    import onnxruntime as ort
    onnx_session = ort.InferenceSession(args.onnx_path)

    input_shape = (1, 4, args.input_height, args.input_width)

    # 2. 模型信息对比
    compare_model_info(network_g, args.onnx_path)

    # 3. 多次随机输入测试
    test_multiple_random_inputs(network_g, onnx_session, input_shape, args.num_random_tests)

    # 4. 边界值测试
    test_boundary_inputs(network_g, onnx_session, input_shape)

    # 5. 推理速度对比
    test_inference_speed(network_g, onnx_session, input_shape, args.num_speed_tests)

    # 6. 不同输入尺寸测试
    test_different_input_sizes(network_g, onnx_session, args.input_height, args.input_width)

    # 7. 最终总结
    print_header('验证完成')
    print('所有测试已完成，请查看上方详细结果。')


if __name__ == '__main__':
    main()