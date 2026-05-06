"""
RAW图像去噪模型 - Mix训练策略
支持将单个输入图像使用两次虚拟相机噪声生成，拼接成8通道输入
"""

from copy import deepcopy
import os
import torch
from collections import OrderedDict

from led.archs import build_network
from led.data.noise_utils import VirtualNoisyPairGenerator, CalibratedNoisyPairGenerator
from led.data.noise_utils import BasicTransform
from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base
from led.losses import build_loss
from led.models import lr_scheduler
from led.utils import get_root_logger
from led.utils.registry import MODEL_REGISTRY
from .raw_base_model import RAWBaseModel


@MODEL_REGISTRY.register()
class RAWImageDenoisingModelMix(RAWBaseModel):
    """
    Mix训练策略的RAW图像去噪模型

    特点：
    - 将单个输入图像使用两次虚拟相机添加噪声
    - 生成两个噪声图像，拼接成8通道作为模型输入
    - 模型输出4通道去噪结果
    - 通过 mix_train 配置控制是否使用该训练策略
    """

    def __init__(self, opt):
        super(RAWImageDenoisingModelMix, self).__init__(opt)

        # 获取输入尺寸用于 FLOPs 计算
        crop_size = opt['datasets']['train'].get('crop_size', 80) if 'datasets' in opt else 80
        # Mix模式：输入8通道，输出4通道
        # 处理crop_size为None的情况，使用默认值80
        if crop_size is None:
            crop_size = 80
        if isinstance(crop_size, int):
            input_shape = (1, 8, crop_size, crop_size)
        else:
            input_shape = (1, 8, crop_size[0], crop_size[1])

        # mix_train 配置
        self.mix_train = opt.get('mix_train', False)
        logger = get_root_logger()
        if self.mix_train:
            logger.info('启用 Mix 训练策略: 输入8通道(两次噪声拼接), 输出4通道')
        else:
            logger.info('禁用 Mix 训练策略: 使用标准训练流程')

        # define network
        self.net_g = build_network(opt['network_g'])
        repnr_opt = self.opt.get('repnr_opt', None)
        if repnr_opt:
            self.generalize = True
            logger = get_root_logger()
            logger.info(f'Convert {self.net_g._get_name()} into RepNRBase using kwargs:\n{repnr_opt}')
            self.net_g = build_repnr_arch_from_base(self.net_g, **repnr_opt)
            self.net_g.pretrain()
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g, input_shape)  # 打印网络结构，包含 FLOPs 信息

        if 'noise_g' in opt:
            self.noise_g = self.build_noise_g(opt['noise_g'])
            self.noise_g = self.noise_g.to(self.device)
            self.print_network(self.noise_g)

            noise_g_path = self.opt['path'].get('predefined_noise_g', None)
            if noise_g_path is not None:
                self.load_network(self.noise_g, noise_g_path, self.opt['path'].get('strict_load_g', True), None)
            logger = get_root_logger()
            logger.info(f'Sampled Cameras: \n{self.noise_g.log_str}')

            dump_path = os.path.join(self.opt['path']['experiments_root'], 'noise_g.pth')
            torch.save(self.noise_g.state_dict(), dump_path)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        if self.is_train:
            self.init_training_settings()

    def build_noise_g(self, opt):
        opt = deepcopy(opt)
        noise_g_class = eval(opt.pop('type'))
        return noise_g_class(opt, self.device)

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']
        repnr_opt = self.opt.get('repnr_opt', None)

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if repnr_opt:
                self.net_g_ema = build_repnr_arch_from_base(self.net_g_ema, **repnr_opt)
                self.net_g_ema.pretrain()
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        if train_opt.get('augment_on_the_fly'):
            self.augment = BasicTransform(**train_opt['augment_on_the_fly'])
        else:
            self.augment = None

        # define losses
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            raise NotImplementedError()

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.ccm = data['ccm'].to(self.device)
        self.wb = data['wb'].to(self.device)
        self.ratio = data['ratio'].to(self.device)
        if 'black_level' in data:
            self.black_level = data['black_level'].to(self.device)
            self.white_level = data['white_level'].to(self.device)

    def test(self):
        """测试/验证阶段

        对于Mix训练策略，验证数据是4通道的，需要复制一份拼接成8通道
        """
        # Mix训练策略：将4通道输入复制一份拼接成8通道
        if self.mix_train:
            # self.lq 是验证数据的低质量图像（4通道）
            # 复制一份并拼接成8通道
            self.lq = torch.cat([self.lq, self.lq], dim=1)  # [B, 4, H, W] -> [B, 8, H, W]

        # 调用父类的test方法进行推理
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(self.lq)
                if self.corrector is not None:
                    self.output = self.corrector(self.output, self.gt)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(self.lq)
                if self.corrector is not None:
                    self.output = self.corrector(self.output, self.gt)
            self.net_g.train()

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        if hasattr(self, 'noise_g'):
            if self.mix_train:
                # Mix训练策略：使用两次不同的虚拟相机噪声
                # 1. 随机选择两个不同的相机ID
                num_cameras = len(self.noise_g)
                camera_id_1 = torch.randint(0, num_cameras, (1,)).item()
                camera_id_2 = torch.randint(0, num_cameras, (1,)).item()
                # 确保两个相机不同（如果只有一个相机，则使用同一个）
                if num_cameras > 1 and camera_id_1 == camera_id_2:
                    camera_id_2 = (camera_id_1 + 1) % num_cameras

                with torch.no_grad():
                    scale = self.white_level - self.black_level
                    # 归一化gt
                    gt_normalized = (self.gt - self.black_level) / scale

                    # 第一次噪声添加
                    gt_1, lq_1, metadata_1 = self.noise_g(gt_normalized, scale, self.ratio, camera_id_1)

                    # 第二次噪声添加（使用不同的相机参数）
                    gt_2, lq_2, metadata_2 = self.noise_g(gt_normalized, scale, self.ratio, camera_id_2)

                    # 在通道维度拼接两个噪声图像，形成8通道输入
                    # lq_1: [B, 4, H, W], lq_2: [B, 4, H, W]
                    # lq_mix: [B, 8, H, W]
                    self.lq = torch.cat([lq_1, lq_2], dim=1)

                    # gt保持4通道（两个gt应该相同，取任意一个）
                    self.gt = gt_1

                    # 数据增强（如果配置了）
                    if self.augment is not None:
                        self.gt, self.lq = self.augment(self.gt, self.lq)

                    # 记录使用的相机ID（用于可能的调试或日志）
                    self.camera_ids = (camera_id_1, camera_id_2)
            else:
                # 标准训练策略
                self.camera_id = torch.randint(0, len(self.noise_g), (1,)).item()
                with torch.no_grad():
                    scale = self.white_level - self.black_level
                    self.gt = (self.gt - self.black_level) / scale
                    self.gt, self.lq, self.curr_metadata = self.noise_g(self.gt, scale, self.ratio, self.camera_id)
                    if self.augment is not None:
                        self.gt, self.lq = self.augment(self.gt, self.lq)

        if isinstance(self.net_g, RepNRBase):
            # RepNR模式下需要传递camera_id
            if self.mix_train:
                # Mix模式下使用第一个相机ID（或平均处理）
                self.output = self.net_g(self.lq, self.camera_ids[0])
            else:
                self.output = self.net_g(self.lq, self.camera_id)
        else:
            self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        # pixel loss
        l_pix = self.cri_pix(self.output, self.gt)
        l_total += l_pix
        loss_dict['l_pix'] = l_pix

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)