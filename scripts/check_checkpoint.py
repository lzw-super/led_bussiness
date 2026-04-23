import torch

load_path = 'experiments/norepnr_Tiny_LED_Pretrain_16_200k_100-300_crop128_512/models/net_g_215096.pth'
checkpoint = torch.load(load_path, map_location='cpu')

print('权重文件包含的键名:')
for key in checkpoint.keys():
    print(f'  - {key}')

if 'params_deploy' in checkpoint:
    print('\n✓ 检测到 params_deploy -> 这是已deploy的模型')
elif 'params' in checkpoint:
    print('\n✓ 检测到 params -> 这是预训练或微调中的模型')

if 'params' in checkpoint:
    params = checkpoint['params']
    print(f'\nparams 包含 {len(params)} 个参数')
    print('\n参数名示例 (前10个):')
    for i, key in enumerate(list(params.keys())[:10]):
        print(f'  {key}: {params[key].shape}')