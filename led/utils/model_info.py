def print_model_info(net, model_name='Model'):
    """打印模型的参数量和大小信息。

    Args:
        net: PyTorch模型
        model_name: 模型名称，用于打印输出
    """
    from led.archs.repnr_utils import RepNRBase

    print(f'\n{"="*60}')
    print(f'{model_name} 参数统计:')
    print(f'{"="*60}')

    # 检查是否为 RepNRBase 模型
    if isinstance(net, RepNRBase):
        # RepNRBase 包含 base_module 和 repnr_module
        base_params = sum(p.numel() for p in net.base_module.parameters())
        repnr_params = sum(p.numel() for p in net.repnr_module.parameters())

        # 实际保存的参数量（只有 repnr_module）
        saved_params = repnr_params
        saved_size_mb = saved_params * 4 / (1024 * 1024)

        # 内存中的总参数量
        total_params = base_params + repnr_params

        print(f'  模型类型: RepNRBase (包含 base_module + repnr_module)')
        print(f'  ─────────────────────────────────────────')
        print(f'  base_module 参数量:   {base_params:,d} (冻结，用于deploy)')
        print(f'  repnr_module 参数量:  {repnr_params:,d} (实际保存的权重)')
        print(f'  ─────────────────────────────────────────')
        print(f'  内存中总参数量:       {total_params:,d}')
        print(f'  实际保存的参数量:     {saved_params:,d}')
        print(f'  权重文件大小:         {saved_size_mb:.2f} MB (float32)')
        print(f'{"="*60}')
        print(f'  注: RepNRBase 在内存中保存了两份模型参数，')
        print(f'      但权重文件只保存 repnr_module 的参数。')
        print(f'{"="*60}\n')
    else:
        # 普通模型
        total_params = sum(p.numel() for p in net.parameters())
        trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        # 计算模型大小 (假设float32，每个参数4字节)
        model_size_bytes = total_params * 4
        model_size_kb = model_size_bytes / 1024
        model_size_mb = model_size_kb / 1024

        # 根据大小选择合适的单位
        if model_size_mb >= 1:
            size_str = f'{model_size_mb:.2f} MB'
        else:
            size_str = f'{model_size_kb:.2f} KB'

        print(f'  总参数量:       {total_params:,d}')
        print(f'  可训练参数:     {trainable_params:,d}')
        print(f'  冻结参数:       {frozen_params:,d}')
        print(f'  模型大小:       {size_str} (float32)')
        print(f'{"="*60}\n')