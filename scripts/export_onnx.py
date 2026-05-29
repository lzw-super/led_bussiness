"""
将训练好的模型权重转换为ONNX格式

功能：
1. 加载模型权重文件
2. 检查是否存在deploy权重（params_deploy）
3. 对于RepNR模型，进行deploy转换（融合卷积层）
4. 导出为ONNX格式，输入尺寸为 1x4x640x360

使用方法：
python scripts/export_onnx.py \
    -p experiments/xxx/models/net_g_xxx.pth \
    -opt options/base/network_g/xxx.yaml \
    --output_path output/model.onnx \
    --input_height 640 \
    --input_width 360
"""

from led.archs import build_network
from led.archs.raw_mosaic_wrapper_arch import RawMosaicDenoiseWrapper
from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base
from led.utils.options import yaml_load
import torch
import argparse
import os
from copy import deepcopy


def load_network(net, load_path, strict=True, param_key='params'):
    """加载网络权重

    Args:
        load_path (str): 权重文件路径
        net (nn.Module): 网络模型
        strict (bool): 是否严格加载
        param_key (str): 权重的参数键名 ('params', 'params_deploy', 'params_ema')
    """
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
            print(f'Loading: {param_key} not found, using params instead.')
        load_net = load_net[param_key]
    print(f'Loading {net.__class__.__name__} model from {load_path}, with param key: [{param_key}]')

    # 移除不必要的 'module.' 前缀（分布式训练时添加的）
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=strict)
    return net


def check_checkpoint_keys(load_path):
    """检查权重文件包含的键名

    Returns:
        dict: 包含的键名列表
    """
    load_net = torch.load(load_path, map_location='cpu')
    keys = list(load_net.keys())
    print(f'Checkpoint keys: {keys}')

    has_params_deploy = 'params_deploy' in load_net
    has_params = 'params' in load_net
    has_params_ema = 'params_ema' in load_net

    return {
        'has_params_deploy': has_params_deploy,
        'has_params': has_params,
        'has_params_ema': has_params_ema,
        'keys': keys
    }


def export_to_onnx(net, output_path, input_height=640, input_width=360, input_channels=4):
    """将模型导出为ONNX格式

    Args:
        net: PyTorch模型
        output_path: ONNX文件保存路径
        input_height: 输入高度
        input_width: 输入宽度
        input_channels: 输入通道数
    """
    input_shape = (1, input_channels, input_height, input_width)
    dummy_input = torch.randn(input_shape)

    # 将模型设为评估模式
    net.eval()

    # 打印模型信息
    total_params = sum(p.numel() for p in net.parameters())
    print(f'\n导出模型信息:')
    print(f'  输入尺寸: {input_shape}')
    if input_channels == 1:
        print(f'  内部packed尺寸: (1, 4, {input_height // 2}, {input_width // 2})')
    print(f'  总参数量: {total_params:,d}')
    print(f'  输出路径: {output_path}')

    # 导出ONNX
    with torch.no_grad():
        torch.onnx.export(
            net,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=None,  # 固定尺寸
            verbose=False
        )

    print(f'\nONNX导出成功!')
    print(f'  文件大小: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB')

    # 验证ONNX模型
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f'  ONNX模型验证通过')
    except ImportError:
        print(f'  [提示] 未安装 onnx 库，跳过验证。安装命令: pip install onnx')
    except Exception as e:
        print(f'  [警告] ONNX验证失败: {str(e)}')


def main():
    parser = argparse.ArgumentParser(
        description='将训练好的模型权重转换为ONNX格式'
    )
    parser.add_argument(
        '-p', '--pretrained_network', type=str, required=True,
        help='模型权重文件路径 (.pth文件)'
    )
    parser.add_argument(
        '-opt', '--network_options', type=str, required=True,
        help='网络架构配置文件路径 (YAML格式)'
    )
    parser.add_argument(
        '--output_path', type=str, default=None,
        help='ONNX文件保存路径。默认使用权重文件同名路径，后缀改为.onnx'
    )
    parser.add_argument(
        '--input_height', type=int, default=640,
        help='输入图像高度。默认: 640'
    )
    parser.add_argument(
        '--input_width', type=int, default=360,
        help='输入图像宽度。默认: 360'
    )
    parser.add_argument(
        '--use_deploy', action='store_true',
        help='强制使用deploy权重。如果权重文件包含params_deploy，会自动使用'
    )
    parser.add_argument(
        '--force_build_repnr', action='store_true',
        help='强制构建RepNR架构（即使权重文件不是RepNR模型）'
    )
    parser.add_argument(
        '--raw_mosaic_wrapper', action='store_true',
        help='导出1通道RAW mosaic输入/输出模型，仅在模型前后做1ch↔4ch维度转换'
    )
    parser.add_argument(
        '--bayer_pattern', type=str, default='RGGB',
        help='RAW mosaic Bayer排列，当前仅支持RGGB。默认: RGGB'
    )
    parser.add_argument(
        '--skip_repnr', action='store_true',
        help='跳过 RepNR 架构构建，直接以普通网络加载权重 (适用于已经 deploy 转换后的权重)'
    )
    args = parser.parse_args()

    # 确定输出路径
    if args.output_path is None:
        base_name = os.path.splitext(os.path.basename(args.pretrained_network))[0]
        output_dir = os.path.dirname(args.pretrained_network)
        args.output_path = os.path.join(output_dir, f'{base_name}.onnx')

    print('='*60)
    print('模型权重转ONNX工具')
    print('='*60)

    # 1. 检查权重文件内容
    print(f'\n检查权重文件: {args.pretrained_network}')
    checkpoint_info = check_checkpoint_keys(args.pretrained_network)

    # 2. 构建网络架构
    print(f'\n加载网络配置: {args.network_options}')
    opt_dict = yaml_load(args.network_options)

    # 构建基础网络
    print('构建网络架构...')
    network_g = build_network(opt_dict['network_g'])

    # 3. 处理RepNR架构
    is_repnr_model = 'repnr_opt' in opt_dict and not args.skip_repnr
    has_params_deploy = checkpoint_info['has_params_deploy']

    if is_repnr_model and not has_params_deploy:
        # RepNR模型但没有deploy权重 -> 需要构建RepNR架构并手动deploy
        print('  检测到RepNR配置，构建RepNR架构...')
        repnr_opt = opt_dict['repnr_opt']

        # 构建RepNR架构
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)

        # 加载预训练权重（params）
        load_network(network_g, args.pretrained_network, param_key='params')

        # 执行deploy转换（融合卷积层）
        print('  执行RepNR deploy转换...')
        if isinstance(network_g, RepNRBase):
            network_g = network_g.deploy()
            print(f'  Deploy后的模型类型: {network_g.__class__.__name__}')
        else:
            print('  [警告] 模型不是RepNRBase类型，无法执行deploy')

    elif has_params_deploy:
        # 有deploy权重 -> 直接加载deploy权重
        print('  检测到params_deploy，使用deploy权重...')
        load_network(network_g, args.pretrained_network, param_key='params_deploy')

    else:
        # 普通模型 -> 直接加载params
        if args.skip_repnr:
            print('  --skip_repnr 已启用，跳过 RepNR 构建')
        print('  加载普通模型权重...')
        load_network(network_g, args.pretrained_network, param_key='params')

    input_channels = 4
    if args.raw_mosaic_wrapper:
        if args.input_height % 2 != 0 or args.input_width % 2 != 0:
            raise ValueError(f'RAW mosaic输入高宽必须为偶数，收到 {args.input_height}x{args.input_width}')
        print(f'  启用RAW mosaic封装: 1ch → 4ch → 网络 → 1ch, Bayer pattern={args.bayer_pattern}')
        network_g = RawMosaicDenoiseWrapper(network_g, bayer_pattern=args.bayer_pattern)
        input_channels = 1

    # 4. 导出ONNX
    print(f'\n开始导出ONNX...')
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    export_to_onnx(
        network_g,
        args.output_path,
        input_height=args.input_height,
        input_width=args.input_width,
        input_channels=input_channels
    )

    print('='*60)
    print('转换完成!')
    print('='*60)


if __name__ == '__main__':
    main()