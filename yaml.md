# 配置说明
## NAFNet:
repnr_opt:
  # 指定哪些模块不被RepNR卷积替换（保留原生Conv2d）
  dont_convert_module:
    - 'ending'    # NAFNet的最后一层输出卷积（ending）
    - 'dwconv2'   # NAFBlock中的深度卷积（dwconv2）
    - 'downconv'  # 下采样模块中的卷积（downconv）
    - 'upconv'    # 上采样模块中的卷积（upconv）
  branch_num: 5    # RepNR分支数（5个并行卷积分支）
  align_opts:      # 分支对齐参数初始化
    init_weight: 1.0  # 对齐权重初始值
    init_bias: 0.0    # 对齐偏置初始值
network_g:
  type: NAFNet               # 网络类型为NAFNet（非局部增强特征网络，主打轻量化和高效）
  img_channel: 4             # 输入图像通道数（RAW图像是4通道RGGB Bayer格式，RGB图为3）
  width: 32                  # 网络基础通道数（核心轻量化参数，越小参数量越少）
  enc_blk_nums: [2, 2, 2, 2]# 编码器各阶段的NAFBlock数量（4个阶段，每个阶段2个NAFBlock）
  middle_blk_num: 2          # 中间层NAFBlock数量（编码器和解码器之间的瓶颈层）
  dec_blk_nums: [2, 2, 2, 2]# 解码器各阶段的NAFBlock数量（和编码器对称，4个阶段各2个）
### 轻量化后的NAFNet配置可选
network_g:
  type: NAFNet
  img_channel: 4
  width: 16          # 基础通道数从32→16（参数量直接减半）
  enc_blk_nums: [1,1]# 编码器阶段从4→2，每个阶段Block数从2→1（减少计算量）
  middle_blk_num: 1  # 中间层Block数从2→1
  dec_blk_nums: [1,1]# 解码器和编码器对称，阶段数/Block数同步减少


## unet
network_g:
  type: UNetArch        # 指定网络架构类（对应unet_arch.py中的UNetArch类）
  inchannels: 4         # 输入通道数（RAW图像为RGGB四通道，因此设为4）
  outchannels: 4        # 输出通道数（与输入匹配，输出修复后的4通道RAW图）
  channels: 32          # 网络基础通道数，所有层的通道数都是该值的倍数（如32×2、32×4）
repnr_opt:  # RepNR（重参数化多分支模块）的配置（用于替换普通Conv2d）
  dont_convert_module:  # 指定不转换为RepNR模块的层（conv10_1是最后1×1卷积，保留原结构）
    - 'conv10_1'
  branch_num: 5         # RepNR模块的分支数量（分支越多计算量/参数量越大）
  align_opts:           # RepNR模块对齐参数的初始化值
    init_weight: 1.0    # 对齐权重初始值
    init_bias: 0.0      # 对齐偏置初始值

### unet减少参数量策略
- 基础通道数从32→16，核心轻量化
- 减少模型深度


