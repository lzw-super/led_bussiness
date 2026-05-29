from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import init
from torch.nn import functional as F
from torch.nn.init import kaiming_normal_, kaiming_uniform_
from torch.nn.modules.utils import _reverse_repeat_tuple

def zero_init_(x, a=None):
    x.zero_()

def build_repnr_arch_from_base(base_arch, **repnr_kwargs):
    """
    将基础架构中的 Conv2d 转换为 RepNRConv2d

    Args:
        base_arch: 基础网络架构
        **repnr_kwargs: RepNR 配置参数，包括:
            - dont_convert_module: list, 不转换的模块名称列表
            - convert_pointwise: bool, 是否转换 1x1 卷积 (默认 True)
            - convert_depthwise: bool, 是否转换深度卷积 (groups>1, 默认 True)

    Returns:
        RepNRBase: 包含 base_module 和 repnr_module 的包装器
    """
    base_arch = deepcopy(base_arch)

    # 获取转换控制参数
    dont_convert_module = repnr_kwargs.pop('dont_convert_module', [])
    convert_pointwise = repnr_kwargs.pop('convert_pointwise', True)  # 是否转换 1x1 卷积
    convert_depthwise = repnr_kwargs.pop('convert_depthwise', True)  # 是否转换深度卷积 (groups>1)

    def should_convert_conv(conv2d: nn.Conv2d) -> bool:
        """
        判断是否应该将该 Conv2d 转换为 RepNRConv2d

        深度可分离卷积包含:
        - 逐点卷积 (pointwise): kernel_size=1, groups=1
        - 深度卷积 (depthwise): groups > 1 (通常 groups=in_channels)
        """
        k_h, k_w = conv2d.kernel_size
        groups = conv2d.groups

        # 深度卷积 (groups > 1)
        if groups > 1:
            return convert_depthwise

        # 逐点卷积 (1x1 卷积)
        if k_h == 1 and k_w == 1:
            return convert_pointwise

        # 普通卷积 (非 1x1 且 groups=1)，默认转换
        return True

    def recursive_converter(base_arch, **repnr_kwargs):
        if isinstance(base_arch, nn.Conv2d):
            # 检查是否应该转换该卷积
            if should_convert_conv(base_arch):
                return RepNRConv2d(base_arch, **repnr_kwargs)
            else:
                # 不转换，直接复制原卷积
                return deepcopy(base_arch)

        repnr_arch = deepcopy(base_arch)
        for n, c in base_arch.named_children():
            if n not in dont_convert_module:
                setattr(repnr_arch, n, recursive_converter(c, **repnr_kwargs))
        return repnr_arch

    repnr_arch = recursive_converter(base_arch, **repnr_kwargs)
    return RepNRBase(base_arch, repnr_arch)


class RepNRConv2d(nn.Module):
    def _init_conv(self, init_type='kaiming_uniform_'):
        weight = torch.zeros_like(self.main_weight)
        init_func = eval(init_type)
        init_func(weight, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(weight)
        bias = torch.zeros((weight.size(0), ),
                            dtype=self.main_weight.dtype,
                            device=self.main_weight.device)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(bias, -bound, bound)
        return weight, bias

    def _init_from_conv2d(self, conv2d: nn.Conv2d):
        self.in_channels = conv2d.in_channels
        self.out_channels = conv2d.out_channels
        self.kernel_size = conv2d.kernel_size
        self.stride = conv2d.stride
        self.padding = _reverse_repeat_tuple(conv2d.padding, 2)
        self.padding_mode = 'constant' if conv2d.padding_mode == 'zeros' else conv2d.padding_mode
        self.dilation = conv2d.dilation
        self.groups = conv2d.groups  # 关键：保存原卷积的groups（深度可分离的groups=in_channels）
        self.bias = conv2d.bias is not None

        main_weight = conv2d.weight.data.clone()
        main_bias = conv2d.bias.data.clone() if self.bias else None
        self.main_weight = nn.Parameter(main_weight, requires_grad=True)
        self.main_bias = nn.Parameter(main_bias, requires_grad=True) if main_bias is not None else None

    def _init_alignments(self, align_opts):
        align_init_weight = align_opts.get('init_weight', 1.0)
        if 'init_bias' in align_opts:
            align_init_bias = align_opts['init_bias']
            align_bias = True
        else:
            align_bias = False
        align_channles = self.in_channels

        self.align_weights = nn.ParameterList(
            [
                nn.Parameter(torch.ones((1, align_channles, 1, 1),
                                        dtype=self.main_weight.dtype,
                                        device=self.main_weight.device) * align_init_weight,
                             requires_grad=True)
                for _ in range(self.branch_num + 1)
            ]
        )
        self.align_biases = nn.ParameterList(
            [
                nn.Parameter(torch.ones((1, align_channles, 1, 1),
                                        dtype=self.main_weight.dtype,
                                        device=self.main_weight.device) * align_init_bias,
                            requires_grad=True)
                for _ in range(self.branch_num + 1)
            ]
        ) if align_bias else None

    def _init_aux_conv(self, aux_conv_opts):
        if 'init' not in aux_conv_opts:
            aux_conv_opts['init'] = 'kaiming_normal_'

        aux_weight, aux_bias = self._init_conv(init_type=aux_conv_opts['init'])
        self.aux_weight = nn.Parameter(aux_weight, requires_grad=True)
        self.aux_bias = nn.Parameter(torch.zeros_like(aux_bias), requires_grad=True) \
                        if aux_conv_opts.get('bias', False) else torch.zeros_like(aux_bias)

    def __init__(self, conv2d, branch_num,
                       align_opts, aux_conv_opts=None,
                       forward_type='reparameterize'):
        super().__init__()
        self.branch_num = branch_num
        self.forward_type = forward_type
        self.align_opts = align_opts
        self.aux_conv_opts = aux_conv_opts

        self._init_from_conv2d(conv2d)
        self._init_alignments(align_opts)
        if aux_conv_opts:
            self._init_aux_conv(aux_conv_opts)   #微调时设置，模型外噪声拟合参数

        self.cur_branch = -1
        self.forward = self._reparameterize_forward if forward_type == 'reparameterize' \
            else self._trivial_forward

    def switch_forward_type(self, *, trivial=False, reparameterize=False):
        assert not (trivial and reparameterize)
        if trivial:
            self.forward = self._trivial_forward
            self.forward_type = 'trivial'
        elif reparameterize:
            self.forward = self._reparameterize_forward
            self.forward_type = 'reparameterize'

    # @staticmethod  old
    # def _sequential_reparamterize(k1, b1, k2, b2):
    #     # k1, b1 is the weight and bias of alignment
    #     def depthwise_to_normal(k, padding):
    #         k = k.reshape(-1)
    #         k = torch.diag(k).unsqueeze(-1).unsqueeze(-1)
    #         k = F.pad(k, _reverse_repeat_tuple(padding, 2), mode='constant', value=0.0)
    #         return k

    #     def bias_pad(b, padding):
    #         return F.pad(b, _reverse_repeat_tuple(padding, 2), mode='replicate')

    #     padding = (k2.shape[-2] - 1) // 2, (k2.shape[-1] - 1) // 2
    #     k1 = depthwise_to_normal(k1, padding)
    #     k = F.conv2d(k2, k1, stride=1, padding='same')
    #     b = F.conv2d(bias_pad(b1, padding), k2, bias=b2, stride=1).reshape(-1)
    #     return k, b

    @staticmethod # for dws
    def _sequential_reparamterize(k1, b1, k2, b2, groups=1):  # 新增groups参数
        # k1, b1 is the weight and bias of alignment
        # k2, b2 is the weight and bias of the main convolution

        if groups > 1:
            # 对于深度可分离卷积(groups > 1)：
            # k1 (align_weight) 形状: [1, C, 1, 1]，C = in_channels = groups
            # k2 (main_weight) 形状: [C, 1, H, W]
            # 融合方式：每个通道的对齐权重直接乘到对应的深度卷积核上
            # fused_weight[i] = k1[i] * k2[i]
            padding = (k2.shape[-2] - 1) // 2, (k2.shape[-1] - 1) // 2

            # 将对齐权重 reshape 为 [C, 1, 1, 1] 以便广播乘法
            align_w = k1.reshape(groups, 1, 1, 1)
            # 对齐权重与主卷积权重相乘
            k = align_w * k2

            # 处理偏置
            # aligned_x = x * align_weight + align_bias
            # 然后卷积: out = conv(aligned_x) = conv(x * align_w + align_b)
            # = conv(x * align_w) + conv(align_b)
            # 偏置融合需要对 align_bias 进行卷积
            if b1 is not None:
                # align_bias 形状: [1, C, 1, 1]，需要 pad 到卷积核大小
                align_b = b1.reshape(-1)  # [C]
                # 对每个通道的偏置进行填充并计算卷积后的偏置贡献
                # 对于深度卷积，每个通道独立，所以 conv(align_b) = sum(align_b * kernel)
                # 简化计算：直接用 align_b 与卷积核的求和
                # 但实际上更准确的方法是用 F.conv2d
                # 创建一个形状为 [1, C, H, W] 的张量，填充 align_b
                align_b_padded = F.pad(align_b.reshape(1, groups, 1, 1),
                                       _reverse_repeat_tuple(padding, 2),
                                       mode='replicate')
                # 计算 conv(align_b) 的贡献
                b_from_align = F.conv2d(align_b_padded, k2, groups=groups).reshape(-1)
                b = b_from_align + (b2 if b2 is not None else 0)
            else:
                b = b2

            return k, b
        else:
            # 对于普通卷积(groups=1)：使用原来的对角矩阵方法
            def depthwise_to_normal(k, padding):
                k = k.reshape(-1)
                k = torch.diag(k).unsqueeze(-1).unsqueeze(-1)
                k = F.pad(k, _reverse_repeat_tuple(padding, 2), mode='constant', value=0.0)
                return k

            def bias_pad(b, padding):
                return F.pad(b, _reverse_repeat_tuple(padding, 2), mode='replicate')

            padding = (k2.shape[-2] - 1) // 2, (k2.shape[-1] - 1) // 2
            k1_transformed = depthwise_to_normal(k1, padding)
            k = F.conv2d(k2, k1_transformed, stride=1, padding='same')
            # 对于普通卷积，需要正确处理 b1 可能为 None 的情况
            if b1 is not None:
                b = F.conv2d(bias_pad(b1, padding), k2, bias=b2, stride=1).reshape(-1)
            else:
                b = b2
            return k, b
    @staticmethod
    def _parallel_reparamterize(k1, b1, k2, b2):
        return k1 + k2, b1 + b2

    # @property
    # def _weight_and_bias(self):
    #     index = self.cur_branch
    #     align_weight = self.align_weights[index]
    #     align_bias = self.align_biases[index] if self.align_biases is not None \
    #         else torch.zeros_like(align_weight)

    #     main_weight, main_bias = self._sequential_reparamterize(
    #         align_weight, align_bias, self.main_weight, self.main_bias)

    #     if hasattr(self, 'aux_weight'):
    #         main_weight, main_bias = self._parallel_reparamterize(
    #             main_weight, main_bias, self.aux_weight, self.aux_bias)

    #     return main_weight, main_bias
    @property
    def _weight_and_bias(self):
        index = self.cur_branch
        align_weight = self.align_weights[index]
        align_bias = self.align_biases[index] if self.align_biases is not None \
            else torch.zeros_like(align_weight)

        # 获取分组数（优先读取depthwise的groups，否则默认1）
        groups = getattr(self, 'groups', 1)

        main_weight, main_bias = self._sequential_reparamterize(
            align_weight, align_bias, self.main_weight, self.main_bias, groups=groups)  # 传入groups  计算类比的卷积的参数

        if hasattr(self, 'aux_weight'):
            main_weight, main_bias = self._parallel_reparamterize(
                main_weight, main_bias, self.aux_weight, self.aux_bias)

        return main_weight, main_bias
    def _reparameterize_forward(self, x):    # 被换成repnr的前向传播函数
        weight, bias = self._weight_and_bias   #获取对应分支的权重参数
        x = F.pad(x, self.padding, self.padding_mode, value=0.0)
        # 对于深度可分离卷积，需要传入groups参数
        groups = getattr(self, 'groups', 1)
        x = F.conv2d(x, weight, bias, stride=self.stride, padding=0, dilation=self.dilation, groups=groups)
        return x

    def _trivial_forward(self, x):
        index = self.cur_branch
        align_weight = self.align_weights[index]
        align_bias = self.align_biases[index] if self.align_biases is not None \
            else torch.zeros_like(align_weight)

        aligned_x = x * align_weight + align_bias
        padded_aligned_x = F.pad(aligned_x, self.padding, self.padding_mode, value=0.0)
        # 对于深度可分离卷积，需要传入groups参数
        groups = getattr(self, 'groups', 1)
        main_x = F.conv2d(padded_aligned_x, self.main_weight, self.main_bias, stride=self.stride, padding=0, dilation=self.dilation, groups=groups)

        if hasattr(self, 'aux_weight'):
            padded_x = F.pad(x, self.padding, self.padding_mode, value=0.0)
            aux_x = F.conv2d(padded_x, self.aux_weight, self.aux_bias, stride=self.stride)
            main_x = main_x + aux_x

        return main_x

    def _trivial_forward_with_intermediate_features(self, x):
        index = self.cur_branch
        features = {}
        align_weight = self.align_weights[index]
        align_bias = self.align_biases[index] if self.align_biases is not None \
            else torch.zeros_like(align_weight)

        features['in_feat'] = x
        aligned_x = x * align_weight + align_bias
        features['aligned_feat'] = aligned_x

        padded_aligned_x = F.pad(aligned_x, self.padding, self.padding_mode, value=0.0)
        # 对于深度可分离卷积，需要传入groups参数
        groups = getattr(self, 'groups', 1)
        main_x = F.conv2d(padded_aligned_x, self.main_weight, self.main_bias, stride=self.stride, padding=0, dilation=self.dilation, groups=groups)
        features['main_feat'] = main_x

        if hasattr(self, 'aux_weight'):
            padded_x = F.pad(x, self.padding, self.padding_mode, value=0.0)
            aux_x = F.conv2d(padded_x, self.aux_weight, self.aux_bias, stride=1)
            features['aux_feat'] = aux_x
            main_x = main_x + aux_x

        features['out_feat'] = aux_x
        self.current_intermediate_features = features
        return main_x

    def __repr__(self):
        # We treat the extra repr like the sub-module, one item per line
        extra_lines = []
        extra_repr = self.extra_repr()
        # empty string will be split into list ['']
        if extra_repr:
            extra_lines = extra_repr.split('\n')
        child_lines = []
        lines = extra_lines + child_lines

        main_str = self._get_name() + '('
        if lines:
            # simple one-liner info, which most builtin Modules will use
            if len(extra_lines) == 1 and not child_lines:
                main_str += extra_lines[0]
            else:
                main_str += '\n  ' + '\n  '.join(lines) + '\n'

        main_str += ')'
        return main_str

    def extra_repr(self) -> str:
        s = (
            '{in_channels}, {out_channels}, kernel_size={kernel_size}, '
            'stride={stride}, padding={padding}, padding_mode={padding_mode},\n'
            'branch_num={branch_num}, align_opts={align_opts}\n'
            'forward_type={forward_type}'
        )
        if hasattr(self, 'aux_weight'):
            s += ', aux_conv_opts={aux_conv_opts}'
        return s.format(**self.__dict__)


class RepNRBase(nn.Module):
    def __init__(self, arch, repnr_arch) -> None:
        super().__init__()
        self.base_module = arch
        self.repnr_module = repnr_arch

        # base_module do not need optimize
        for p in self.base_module.parameters():
            p.requires_grad_(False)

    def state_dict(self, *args, **kwargs):
        return self.repnr_module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True):
        self.repnr_module.load_state_dict(state_dict, strict)
        return self

    def set_cur_branch(self, idx):
        for m in self.modules():
            if isinstance(m, RepNRConv2d):
                m.cur_branch = idx

    def forward(self, x, idx=-1):
        self.set_cur_branch(idx)
        return self.repnr_module(x)

    def switch_forward_type(self, *, trivial=False, reparameterize=False):
        for m in self.modules():
            if isinstance(m, RepNRConv2d):
                m.switch_forward_type(trivial=trivial, reparameterize=reparameterize)

    def generalize(self):
        def generalize_align_conv(align_conv: RepNRConv2d):
            align_weights = align_conv.align_weights[:-1]
            align_biases = align_conv.align_biases[:-1]
            average_weight = sum(align_weights) / len(align_weights)
            average_bias = sum(align_biases) / len(align_biases)
            align_conv.align_weights[-1].data = average_weight
            align_conv.align_biases[-1].data = average_bias

        for m in self.modules():
            if isinstance(m, RepNRConv2d):
                generalize_align_conv(m)

    @staticmethod
    def _set_requires_grad(align_conv: RepNRConv2d, *, pretrain=True, finetune=False, aux=True):
        assert not (pretrain and finetune)
        for i in range(align_conv.branch_num):
            align_conv.align_weights[i].requires_grad_(pretrain)
            if align_conv.align_biases is not None:
                align_conv.align_biases[i].requires_grad_(pretrain)
        align_conv.align_weights[-1].requires_grad_(finetune)  # 最后一个分支的参数用于微调
        if align_conv.align_biases is not None:
            align_conv.align_biases[-1].requires_grad_(finetune)

        # main weight and bias   原始的2d卷积权重
        align_conv.main_weight.requires_grad_(pretrain)
        if align_conv.main_bias is not None:
            align_conv.main_bias.requires_grad_(pretrain)

        # aux weight and bias
        if hasattr(align_conv, 'aux_weight') and aux:
            align_conv.aux_weight.requires_grad_(finetune)
            if isinstance(align_conv.aux_bias, nn.Parameter):
                align_conv.aux_bias.requires_grad_(finetune)

    def pretrain(self):
        for m in self.modules():
            if isinstance(m, RepNRConv2d):
                self._set_requires_grad(m, pretrain=True, finetune=False, aux=False)

    def finetune(self, *, aux=False):
        for m in self.modules():
            if isinstance(m, RepNRConv2d):
                self._set_requires_grad(m, pretrain=False, finetune=True, aux=aux)

    def __repr__(self):
        return f'{self._get_name()}: {str(self.repnr_module)}'

    @torch.no_grad()
    def deploy(self):
        def has_repnr_conv(m):
            for mm in m.modules():
                if isinstance(mm, RepNRConv2d):
                    return True
            return False

        def deploy(m_bak, m):
            if isinstance(m, RepNRConv2d):
                weight, bias = m._weight_and_bias
                m_bak.weight.data = weight
                if m_bak.bias is not None:
                    m_bak.bias.data = bias
                return
            if not has_repnr_conv(m):
                m_bak.load_state_dict(m.state_dict())
                return

            for n, mm in m_bak.named_children():
                deploy(mm, getattr(m, n))

        self.set_cur_branch(-1)
        deploy(self.base_module, self.repnr_module)

        return self.base_module
