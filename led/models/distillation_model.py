"""
知识蒸馏训练模型

使用大模型(教师模型)指导小模型(学生模型)训练
教师模型权重冻结，只训练学生模型
"""

from copy import deepcopy
import os
import torch
from collections import OrderedDict

from led.archs import build_network
from led.data.noise_utils import VirtualNoisyPairGenerator, CalibratedNoisyPairGenerator, BasicTransform
from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base
from led.losses import build_loss
from led.utils import get_root_logger
from led.utils.registry import MODEL_REGISTRY
from .raw_base_model import RAWBaseModel


@MODEL_REGISTRY.register()
class DistillationModel(RAWBaseModel):
    """知识蒸馏训练模型

    使用教师模型(大模型)指导学生模型(小模型)训练

    损失函数:
        L_total = alpha * L_hard + beta * L_soft
        - L_hard: 硬标签损失 (学生输出 vs GT)
        - L_soft: 软标签损失 (学生输出 vs 教师输出)
        - alpha, beta: 损失权重系数
    """

    def __init__(self, opt):
        super(DistillationModel, self).__init__(opt)

        logger = get_root_logger()

        # 获取输入尺寸用于 FLOPs 计算
        # 注: yaml 中 crop_size 可能显式写成 ~ (None), 此时用 patch 数据集自带尺寸,
        # 这里仅用于 FLOPs 估计, 退化到默认 256 即可.
        crop_size = opt['datasets']['train'].get('crop_size') if 'datasets' in opt else None
        if crop_size is None:
            input_shape = (1, 4, 256, 256)
        elif isinstance(crop_size, int):
            input_shape = (1, 4, crop_size, crop_size)
        else:
            input_shape = (1, 4, crop_size[0], crop_size[1])

        # ========== 学生模型 (小模型, 需要训练) ==========
        self.net_g = build_network(opt['network_g'])
        repnr_opt = self.opt.get('repnr_opt', None)
        if repnr_opt:
            self.generalize = True
            logger.info(f'[学生模型] 将 {self.net_g._get_name()} 转换为 RepNRBase')
            self.net_g = build_repnr_arch_from_base(self.net_g, **repnr_opt)
            self.net_g.pretrain()
        self.net_g = self.model_to_device(self.net_g)
        logger.info('[学生模型] 网络信息:')
        self.print_network(self.net_g, input_shape)

        # ========== 教师模型 (大模型, 冻结权重) ==========
        teacher_opt = opt.get('teacher', {})
        if not teacher_opt:
            raise ValueError('蒸馏训练必须指定教师模型配置 (teacher)')

        self.net_teacher = build_network(teacher_opt['network_g'])
        teacher_repnr_opt = teacher_opt.get('repnr_opt', None)
        if teacher_repnr_opt:
            logger.info(f'[教师模型] 将 {self.net_teacher._get_name()} 转换为 RepNRBase')
            self.net_teacher = build_repnr_arch_from_base(self.net_teacher, **teacher_repnr_opt)

        # 加载教师模型权重
        teacher_path = teacher_opt.get('pretrain_network_g', None)
        if teacher_path is None:
            raise ValueError('蒸馏训练必须指定教师模型权重路径 (teacher.pretrain_network_g)')

        param_key = teacher_opt.get('param_key_g', 'params')
        self.load_network(self.net_teacher, teacher_path, True, param_key)
        logger.info(f'[教师模型] 权重路径: {teacher_path}')

        # 教师模型冻结并设置为评估模式
        self.net_teacher = self.net_teacher.to(self.device)
        self.net_teacher.eval()
        for param in self.net_teacher.parameters():
            param.requires_grad = False
        logger.info('[教师模型] 已冻结所有参数')

        # 打印教师模型信息
        logger.info('[教师模型] 网络信息:')
        self.print_network(self.net_teacher, input_shape)

        # ========== 噪声生成器 (用于虚拟噪声训练) ==========
        if 'noise_g' in opt:
            self.noise_g = self.build_noise_g(opt['noise_g'])
            self.noise_g = self.noise_g.to(self.device)
            self.print_network(self.noise_g)

            noise_g_path = self.opt['path'].get('predefined_noise_g', None)
            if noise_g_path is not None:
                self.load_network(self.noise_g, noise_g_path, self.opt['path'].get('strict_load_g', True), None)
            logger.info(f'采样相机配置: \n{self.noise_g.log_str}')

            dump_path = os.path.join(self.opt['path']['experiments_root'], 'noise_g.pth')
            torch.save(self.noise_g.state_dict(), dump_path)

        # 加载预训练权重 (学生模型)
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        if self.is_train:
            self.init_training_settings()

    def build_noise_g(self, opt):
        """构建噪声生成器"""
        opt = deepcopy(opt)
        noise_g_class = eval(opt.pop('type'))
        return noise_g_class(opt, self.device)

    def init_training_settings(self):
        """初始化训练设置"""
        self.net_g.train()
        train_opt = self.opt['train']
        repnr_opt = self.opt.get('repnr_opt', None)

        # EMA (指数移动平均)
        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'使用 EMA, decay={self.ema_decay}')
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if repnr_opt:
                self.net_g_ema = build_repnr_arch_from_base(self.net_g_ema, **repnr_opt)
                self.net_g_ema.pretrain()
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)
            self.net_g_ema.eval()

        # 数据增强
        if train_opt.get('augment_on_the_fly'):
            self.augment = BasicTransform(**train_opt['augment_on_the_fly'])
        else:
            self.augment = None

        # ========== 损失函数 ==========
        logger = get_root_logger()

        # 硬标签损失 (学生输出 vs GT)
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
            logger.info(f'硬标签损失: {train_opt["pixel_opt"]["type"]}')
        else:
            self.cri_pix = None
            logger.info('未配置硬标签损失 (pixel_opt)')

        # 软标签损失 (学生输出 vs 教师输出) - 蒸馏损失
        if train_opt.get('distill_opt'):
            self.cri_distill = build_loss(train_opt['distill_opt']).to(self.device)
            logger.info(f'软标签损失 (蒸馏): {train_opt["distill_opt"]["type"]}')
        else:
            self.cri_distill = None
            logger.info('未配置软标签损失 (distill_opt)')

        # 损失权重
        self.alpha = train_opt.get('alpha', 0.5)
        self.beta = train_opt.get('beta', 0.5)
        logger.info(f'损失权重: alpha={self.alpha} (硬标签), beta={self.beta} (软标签)')

        # 优化器和学习率调度器
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        """设置优化器"""
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'参数 {k} 不会被优化')

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        """输入数据"""
        self.lq = data['lq'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.ccm = data['ccm'].to(self.device)
        self.wb = data['wb'].to(self.device)
        self.ratio = data['ratio'].to(self.device)
        if 'black_level' in data:
            self.black_level = data['black_level'].to(self.device)
            self.white_level = data['white_level'].to(self.device)

    def optimize_parameters(self, current_iter):
        """优化参数 - 核心训练逻辑"""
        self.optimizer_g.zero_grad()

        # 噪声生成 (虚拟噪声训练)
        if hasattr(self, 'noise_g'):
            self.camera_id = torch.randint(0, len(self.noise_g), (1,)).item()
            with torch.no_grad():
                scale = self.white_level - self.black_level
                self.gt = (self.gt - self.black_level) / scale
                self.gt, self.lq, self.curr_metadata = self.noise_g(self.gt, scale, self.ratio, self.camera_id)
                if self.augment is not None:
                    self.gt, self.lq = self.augment(self.gt, self.lq)

        # 学生模型前向传播
        if isinstance(self.net_g, RepNRBase):
            self.output = self.net_g(self.lq, self.camera_id)
        else:
            self.output = self.net_g(self.lq)

        # 教师模型前向传播 (不计算梯度)
        with torch.no_grad():
            if isinstance(self.net_teacher, RepNRBase):
                teacher_output = self.net_teacher(self.lq, self.camera_id)
            else:
                teacher_output = self.net_teacher(self.lq)

        # 计算损失
        l_total = 0
        loss_dict = OrderedDict()

        # 硬标签损失 (学生 vs GT)
        if self.cri_pix is not None:
            l_hard = self.cri_pix(self.output, self.gt)
            l_total += self.alpha * l_hard
            loss_dict['l_hard'] = l_hard

        # 软标签损失 (学生 vs 教师) - 蒸馏损失
        if self.cri_distill is not None:
            l_soft = self.cri_distill(self.output, teacher_output)
            l_total += self.beta * l_soft
            loss_dict['l_soft'] = l_soft

        # 反向传播
        l_total.backward()
        self.optimizer_g.step()

        # 记录日志
        self.log_dict = self.reduce_loss_dict(loss_dict)

        # EMA更新
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def save(self, epoch, current_iter):
        """保存模型"""
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)