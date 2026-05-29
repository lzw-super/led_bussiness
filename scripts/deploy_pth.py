"""
将 RepNR 训练得到的 .pth 权重转换为部署用的纯净 .pth 权重

功能:
1. 加载训练时的 RepNR 权重 (包含 align_weights/align_biases 等)
2. 执行 deploy 转换 (融合对齐参数到主卷积)
3. 保存为部署用 .pth 文件 (state_dict 可直接被普通模型加载)

使用方法:
python scripts/deploy_pth.py \
    -p experiments/xxx/models/net_g_latest.pth \
    -opt options/base/network_g/no_skip_denoise_net_v2.yaml \
    --output_path experiments/xxx/models/net_g_latest_deploy.pth
"""

import argparse
import os
from copy import deepcopy

import torch

from led.archs import build_network
from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base
from led.utils.options import yaml_load


def load_repnr_state_dict(net, load_path, param_key='params'):
    """加载 RepNR 训练权重 (兼容 module. 前缀)"""
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key not in load_net and 'params' in load_net:
        print(f'  [提示] 未找到 {param_key}，使用 params')
        param_key = 'params'
    load_net = load_net[param_key]

    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=True)
    return net


def main():
    parser = argparse.ArgumentParser(description='将 RepNR 训练权重转换为部署用纯净权重')
    parser.add_argument('-p', '--pretrained_network', type=str, required=True,
                        help='RepNR 训练权重 .pth 文件路径')
    parser.add_argument('-opt', '--network_options', type=str, required=True,
                        help='网络架构配置 YAML 文件路径')
    parser.add_argument('--output_path', type=str, default=None,
                        help='部署权重保存路径，默认在原文件名后加 _deploy')
    parser.add_argument('--param_key', type=str, default='params',
                        help='源权重的参数键名，默认 params')
    args = parser.parse_args()

    if args.output_path is None:
        base_name = os.path.splitext(os.path.basename(args.pretrained_network))[0]
        output_dir = os.path.dirname(args.pretrained_network)
        args.output_path = os.path.join(output_dir, f'{base_name}_deploy.pth')

    print('=' * 60)
    print('RepNR 权重 → 部署权重 转换工具')
    print('=' * 60)

    print(f'\n源权重: {args.pretrained_network}')
    print(f'配置文件: {args.network_options}')
    print(f'输出路径: {args.output_path}')

    opt_dict = yaml_load(args.network_options)
    if 'repnr_opt' not in opt_dict:
        raise ValueError('配置文件不包含 repnr_opt，无需 deploy 转换')

    print('\n构建 RepNR 网络架构...')
    base_net = build_network(opt_dict['network_g'])
    repnr_net = build_repnr_arch_from_base(base_net, **opt_dict['repnr_opt'])

    print('加载 RepNR 训练权重...')
    load_repnr_state_dict(repnr_net, args.pretrained_network, param_key=args.param_key)

    print('执行 deploy 转换 (融合对齐参数到主卷积)...')
    assert isinstance(repnr_net, RepNRBase), '模型不是 RepNRBase 类型'
    deployed_net = repnr_net.deploy()
    deployed_net.eval()

    total_params = sum(p.numel() for p in deployed_net.parameters())
    print(f'部署后模型类型: {deployed_net.__class__.__name__}')
    print(f'部署后参数量: {total_params:,d}')

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save({'params': deployed_net.state_dict()}, args.output_path)
    print(f'\n部署权重保存成功!')
    print(f'  文件大小: {os.path.getsize(args.output_path) / 1024:.2f} KB')

    print('\n验证: 用纯净网络加载部署权重...')
    plain_net = build_network(opt_dict['network_g'])
    state = torch.load(args.output_path, map_location='cpu')['params']
    plain_net.load_state_dict(state, strict=True)
    print('  ✓ 验证通过，权重可直接被普通模型加载')

    print('=' * 60)


if __name__ == '__main__':
    main()
