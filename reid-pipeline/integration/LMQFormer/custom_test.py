# -*- coding: utf-8 -*-
# @Time    : 2022/3/4 9:14
# @Author  : Lin Junhong
# @FileName: test.py
# @Software: PyCharm
# @E_mails ：SPJLinn@163.com

import argparse
import os
import time

import PIL.Image
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from skimage import img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
from torch.utils.data import DataLoader
from tqdm import tqdm

import utils
from utils.dataset import get_test_data, get_validation_data
from models.LMQFormer import LMQFORMER as Net

import sys
sys.path.append('/home/stellacustodis/ChallengingWeatherReID/models')

import warnings
warnings.filterwarnings("ignore", message="The default value of the antialias parameter")

from rescale_image import rescale
from integrate_image import integrate
# from checkpoints.Ablation.VAE.VAE import LMQFORMER as Net

import time

# ======================================================================================================================



parser = argparse.ArgumentParser(description='Single Image Snow Removal')
parser.add_argument('--input_dir', default='/home/stellacustodis/Capstone/dataset/snow_image/snowy_25_scaled', type=str, help='Directory of validation images')
parser.add_argument('--result_dir', default='/home/stellacustodis/Capstone/dataset/snow_image/result', type=str, help='Directory for results')
parser.add_argument('--weights_dir', default='/home/stellacustodis/ChallengingWeatherReID/pretrained/LMQFormer/Snow100K.pth'
, type=str, help='Path to weights')
parser.add_argument('--scenario', default='synth', type=str, help='Different test Scenario')
parser.add_argument('--gpus', default='0', type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument('--device', default='cuda', type=str, help='cuda or cpu')
args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

data_dir = args.input_dir
result_dir = args.result_dir
weights_dir = args.weights_dir
Scenario = args.scenario

if os.path.isfile(data_dir):
    Scenario = 'single'
elif os.path.isfile(data_dir + os.listdir(data_dir)[0]):
    Scenario = 'real'
else:
    Scenario = 'synth'

data_dir_str = data_dir.split('/')[2:-1]
data_dir_str = '/'.join(data_dir_str)
# ======================================================================================================================
class TEST:
    def __init__(self, weights_dir):
        self.model = Net().to(args.device)
        utils.load_checkpoint(self.model, weights_dir)
        self.model.eval()
        # self.model = nn.DataParallel(self.model)
        # macs, params = get_model_complexity_info(model, (3, 256, 256), as_strings=True,
        #                                          print_per_layer_stat=False, verbose=True)

        result_dir = os.path.join(args.result_dir)
        utils.mkdir(result_dir)

        # print('====> Scenario: ', Scenario)
        # print(f'====> Params: {params}  Macs: {macs}')
        # print(f'====> Testing weights: {weights_dir}')
        # print('====> Save Dir: ', result_dir)

    def single_img(self, data_dir, result_dir, save_featmaps=False, imgname='VAE'):
        img_name = data_dir.split('/')[-1].split('.')[0]
        img = Image.open(data_dir)
        img = TF.to_tensor(img)
        H = img.shape[-2]
        W = img.shape[-1]
        if H % 32 != 0:
            new_H = H // 32 * 32
        else:
            new_H = H

        if W % 32 != 0:
            new_W = W // 32 * 32
        else:
            new_W = W

        COLORMODE = cv2.COLORMAP_TWILIGHT_SHIFTED
        # img = TF.resize(img, (new_H, new_W))
        img = TF.center_crop(img, (256, 256))
        utils.save_img((os.path.join(result_dir, img_name + '_origin.png')), img_as_ubyte(img))
        with torch.no_grad():
            # torch.cuda.ipc_collect()
            # torch.cuda.empty_cache()
            input_ = torch.unsqueeze(img, 0).to(args.device)
            # img = torch.clamp(img, 0, 1).permute(1, 2, 0).cpu().detach().numpy()
            # utils.save_img((os.path.join(result_dir, img_name + '.png')), img_as_ubyte(img))

            start_time = time.time()
            clean, res = self.model(input_)
            end_time = time.time()
            pred_time = end_time - start_time

            # res = TF.resize(res[0], (new_H, new_W))
            # res = torch.clamp(res, 0, 1).permute(1, 2, 0).cpu().detach().numpy()

            # utils.save_img((os.path.join(result_dir, imgname + '_res.png')), img_as_ubyte(res))
            utils.save_img((os.path.join(result_dir, imgname + '_clean.png')), img_as_ubyte(clean))

        # print(f"One Img Time: {pred_time}")

    def norefer(self, data_dir, result_dir):
        res_dir = result_dir + '/rescaled/'
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        # for img_path in tqdm(os.listdir(data_dir), desc="Rescale to 4 images"):
        #     # print(img_path)
        #     if img_path.endswith('.jpg'):
        #         rescale(data_dir + '/'+img_path, res_dir) # res_dir 에 4등분된 이미지들 저장

        test_dataset = get_test_data(data_dir, img_options={}) # data_dir 에 있는 이미지들을 불러옴 rescale 안한 애들
        test_loader = DataLoader(dataset=test_dataset, batch_size=1,
                                 shuffle=False, num_workers=0, drop_last=False, pin_memory=True)
        # print('Img Number: ', len(test_loader))

        with torch.no_grad():
            time_count = 0

            pbar = tqdm(test_loader)
            for ii, data_test in enumerate(pbar, 0):
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()

                input_ = data_test[0].to(args.device)
                filenames = data_test[1]
                fileformat = data_test[2]
                H, W = int(data_test[3][0]), int(data_test[4][0])
                
                start_time = time.time()
                clean, res = self.model(input_)
                end_time = time.time()
                pred_time = end_time - start_time
                
                clean = TF.resize(clean, (H, W), interpolation=PIL.Image.BICUBIC)
                clean = torch.clamp(clean, 0, 1).permute(0, 2, 3, 1).cpu().detach().numpy()
                # res = TF.resize(res, (H, W), interpolation=PIL.Image.BICUBIC)
                # res = torch.clamp(res, 0, 1).permute(0, 2, 3, 1).cpu().detach().numpy()

                time_count += pred_time

                for batch in range(len(clean)):
                    utils.save_img((os.path.join(result_dir, f'{filenames[batch]}{fileformat[batch]}')), img_as_ubyte(clean[batch]))
                    # utils.save_img((os.path.join(result_dir, f'{filenames[batch]}_res{fileformat[batch]}')), img_as_ubyte(res[batch]))

                # info = f'One Img Time:{pred_time:.4f} Total Processing Time:{time_count:.4f} '
                info = f'Precessing images'
                pbar.set_description(info)

        img_per_sec = time_count / (len(test_loader))
        # print(f"Avg One Img Time: {img_per_sec}")

        # for img_name in tqdm(os.listdir(res_dir), desc="Integrating images"):
        #     if '_1.jpg' in img_name:
        #         org_name = img_name.replace('_1.jpg', '')
        #         # print(org_name)
        #         integrate(org_name, res_dir, result_dir)


        # print(f"Integrated files saved at {result_dir}")




# ======================================================================================================================
if __name__ == '__main__':
    start = time.time()
    Test = TEST(weights_dir=weights_dir)
    Test.norefer(data_dir, result_dir)
    print('Time: ', time.time() - start)    