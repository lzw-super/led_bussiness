import importlib
from copy import deepcopy
from os import path as osp

from led.utils import get_root_logger, scandir
from led.utils.registry import MODEL_REGISTRY

__all__ = ['build_model']

# automatically scan and import model modules for registry
# scan all the files under the 'models' folder and collect files ending with '_model.py'
model_folder = osp.dirname(osp.abspath(__file__))
model_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(model_folder) if v.endswith('_model.py')]
# import all the model modules
_model_modules = [importlib.import_module(f'led.models.{file_name}') for file_name in model_filenames]

# 手动导入新创建的Mix模型（解决文件系统缓存问题）
try:
    import led.models.raw_image_denoising_model_mix
except ImportError as e:
    pass  # 如果导入失败，忽略（文件可能已经通过自动扫描导入）

# 手动导入 Mono 单通道模型（文件名不以 _model.py 结尾，自动扫描跳过）
try:
    import led.models.raw_image_denoising_model_mono
except ImportError as e:
    pass


def build_model(opt):
    """Build model from options.

    Args:
        opt (dict): Configuration. It must contain:
            model_type (str): Model type.
    """
    opt = deepcopy(opt)
    model = MODEL_REGISTRY.get(opt['model_type'])(opt)
    logger = get_root_logger()
    logger.info(f'Model [{model.__class__.__name__}] is created.')
    return model
