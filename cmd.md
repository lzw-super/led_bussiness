## 微调  /home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python led/train.py -opt options/LED/finetune/my_data.yaml

## 训练指令
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python led/train.py -opt options/LED/pretrain/CVPR20_ELD_Setting_mine.yaml
options/LED/pretrain/Tiny_LED_Pretrain_low.yaml
## 测试指令
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python scripts/image_process_sub.py -p /home/lizhengwu/desktop/LED/experiments/LED_Finetune_mydata_3-19_vary_CVPR20_ELD_Setting/models/net_g_latest.pth --data_path /home/shared_files/datasets/led/test_raw/mydata/ --save_path ./results/mydata_vary/ -opt ./options/base/network_g/repnr_unet.yaml --ratio 150 --bps 16 --led --save_original --save_comparison  --finetune

### 一些路径地址
- /home/shared_files/model_weights/led/LED_Pretrain_None_None_CVPR20_Setting_Ratio100-300.pth
- /home/lizhengwu/desktop/LED/experiments/LED_Finetune_SID_SonyA7S2_CVPR20_ELD_Setting_archived_20260318_222806/models/net_g_latest.pth
- /home/lizhengwu/desktop/LED/experiments/LED_Finetune_mydata_CVPR20_ELD_Setting/models/net_g_latest.pth

## 数据准备与切分
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python scripts/data_preparation/extract_bayer_subimages_with_metadata.py  --data-path /home/shared_files/datasets/led/Sony/Sony/long/  --save-path /home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_128 --suffix .ARW --crop-size 128  --step 64  --n-thread 8

/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python scripts/image_process_sub.py -p experiments/Tiny_LED_Pretrain_16_200k_100-300_crop128/models/net_g_latest.pth --data_path /home/shared_files/datasets/led/test_raw/mydata/ --save_path ./results/mydata_vary_dws_200k_100-300_crop128/ -opt ./options/base/network_g/repnr_unet_tiny_16.yaml --ratio 100 --bps 16 --led --save_original --save_comparison  --finetune
