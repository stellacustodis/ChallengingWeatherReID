import argparse
import os

import numpy as np
import torch
import torchvision.transforms as tfs
import torchvision.utils as vutils
from PIL import Image
from tqdm import tqdm

from metrics import psnr, ssim
from models.C2PNet import C2PNet

import sys
sys.path.append('/home/stellacustodis/ChallengingWeatherReID/models')
import time
from rescale_image import rescale
from integrate_image import integrate

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--dataset_name', help='name of dataset', choices=['indoor', 'outdoor'],
                    default='outdoor')
parser.add_argument('--save_dir', type=str, default='/home/stellacustodis/ChallengingWeatherReID/data/system/haze/', help='dehaze images save path')
parser.add_argument('--haze_dir', default='/home/stellacustodis/ChallengingWeatherReID/data/system/haze/', type=str, help='Directory of hazy images')
opt = parser.parse_args()

dataset = opt.dataset_name
haze_dir = opt.haze_dir
save_dir = opt.save_dir
res_dir = save_dir + '/rescaled/'
if not os.path.exists(opt.save_dir):
    os.mkdir(opt.save_dir)
# if not os.path.exists(res_dir):
#     os.makedirs(res_dir)



if dataset == 'indoor':
    model_dir = '/home/stellacustodis/ChallengingWeatherReID/pretrained/C2PNet/ITS.pkl'
elif dataset == 'outdoor':
    model_dir = '/home/stellacustodis/ChallengingWeatherReID/pretrained/C2PNet/OTS.pkl'

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

net = C2PNet(gps=3, blocks=19)
ckp = torch.load(model_dir)
net = net.to(device)
net.load_state_dict(ckp['model'])
net.eval()

# for img_path in tqdm(os.listdir(haze_dir), desc="Rescale to 4 images"):
#     # print(img_path)
#     if img_path.endswith('.jpg'):
#         rescale(os.path.join(haze_dir, img_path), res_dir)  # res_dir에 4등분된 이미지 저장


start = time.time()
for im in tqdm(os.listdir(haze_dir), desc="Dehaze images"):
    haze = Image.open(os.path.join(haze_dir, im)).convert('RGB')
    haze1 = tfs.ToTensor()(haze)[None, ::]
    haze1 = haze1.to(device)
    with torch.no_grad():
        pred = net(haze1)
    ts = torch.squeeze(pred.clamp(0, 1).cpu())

    vutils.save_image(ts, os.path.join(save_dir, im))

print('Time: ', time.time() - start)

# for img_name in tqdm(os.listdir(res_dir), desc="Integrate images"):
#     if '_1.jpg' in img_name:
#         org_name = img_name.replace('_1.jpg', '')
#         # print(org_name)
#         integrate(org_name, res_dir, save_dir)
