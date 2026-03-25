import torch
def print_model_info(net, model_name='Model', input_shape=(1, 4, 128, 128)):
    """打印模型的参数量、大小和FLOPs信息。

    Args:
        net: PyTorch模型
        model_name: 模型名称，用于打印输出
        input_shape: 输入张量形状，用于计算FLOPs (B, C, H, W)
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

        # 计算 FLOPs
        flops_info = calculate_flops(net, input_shape, model_type='RepNRBase')
        if flops_info:
            print(f'  ─────────────────────────────────────────')
            print(f'  FLOPs:                {flops_info["flops_str"]}')
            print(f'  MACs:                 {flops_info["macs_str"]}')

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

        # 计算 FLOPs
        flops_info = calculate_flops(net, input_shape, model_type='Normal')
        if flops_info:
            print(f'  ─────────────────────────────────────────')
            print(f'  FLOPs:          {flops_info["flops_str"]}')
            print(f'  MACs:           {flops_info["macs_str"]}')

        print(f'{"="*60}\n')
def _format_number(num):
    """格式化大数字为可读字符串。"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return f"{num:.2f}"

def calculate_flops(model, input_shape=(1, 4, 256, 256), model_type='Normal'):
    """计算模型的FLOPs和MACs。

    Args:
        model: PyTorch模型
        input_shape: 输入张量形状 (B, C, H, W)
        model_type: 模型类型 ('Normal' 或 'RepNRBase')

    Returns:
        dict: 包含FLOPs和MACs信息的字典，计算失败返回None
    """
    try:
        # 尝试导入 fvcore 库 (更准确的 FLOPs 计算)
        from fvcore.nn import FlopCountAnalysis
        use_fvcore = True
    except ImportError:
        use_fvcore = False
        print(f'  [提示] 未安装 fvcore 库')
        try:
            # 尝试导入 thop 库作为备选
            from thop import profile, clever_format
        except ImportError:
            print(f'  [提示] 未安装 fvcore 或 thop 库，无法计算 FLOPs')
            print(f'         安装命令: pip install fvcore 或 pip install thop')
            return None

    try:
        # 创建输入张量
        input_tensor = torch.randn(input_shape)

        # 对于 RepNRBase 模型，需要特殊处理
        from led.archs.repnr_utils import RepNRBase
        if model_type == 'RepNRBase' and isinstance(model, RepNRBase):
            model_to_profile = model.repnr_module
            # 对于 fvcore，使用 deploy 后的模型进行计算
            # 因为 RepNRConv2d 的 F.conv2d 调用无法被正确追踪
            if use_fvcore:
                # 使用 deploy 方法获取融合后的标准 Conv2d 模型
                model_to_profile = model.deploy()
        else:
            model_to_profile = model

        # 计算FLOPs
        model_to_profile.eval()
        with torch.no_grad():
            if use_fvcore:
                # 使用 fvcore 计算
                flop_counter = FlopCountAnalysis(model_to_profile, input_tensor)
                flops = flop_counter.total()
                params = sum(p.numel() for p in model_to_profile.parameters())
            else:
                # 使用 thop 计算
                flops, params = profile(model_to_profile, inputs=(input_tensor,), verbose=False)

        # 格式化输出
        if use_fvcore:
            # fvcore 风格的格式化
            flops_formatted = _format_number(flops)
            macs_formatted = _format_number(flops // 2)
        else:
            from thop import clever_format
            flops_formatted, _ = clever_format([flops, 1], "%.2f")
            macs_formatted, _ = clever_format([flops // 2, 1], "%.2f")

        macs = flops // 2  # MACs ≈ FLOPs / 2

        return {
            'flops': flops,
            'macs': macs,
            'flops_str': flops_formatted,
            'macs_str': macs_formatted,
            'params': params
        }
    except Exception as e:
        print(f'  [警告] FLOPs 计算失败: {str(e)}')
        import traceback
        traceback.print_exc()
        return None
