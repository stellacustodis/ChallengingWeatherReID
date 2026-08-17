import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import os
from runpy import run_path
from skimage import img_as_ubyte
from collections import OrderedDict
from natsort import natsorted
from glob import glob
import cv2
import argparse
from tqdm import tqdm

import sys
sys.path.append('/home/stellacustodis/ChallengingWeatherReID/models')
import time
from rescale_image import rescale
from integrate_image import integrate

parser = argparse.ArgumentParser(description='mytest MPRNet')
parser.add_argument('--input_dir', default='/home/stellacustodis/ChallengingWeatherReID/data/realtest', type=str, help='Input images')
parser.add_argument('--result_dir', default='/home/stellacustodis/ChallengingWeatherReID/data/realtest_result', type=str, help='Directory for results')
parser.add_argument('--task', required=True, type=str, help='Task to run', choices=['Deblurring', 'Denoising', 'Deraining'])

args = parser.parse_args()

def save_img(filepath, img):
    cv2.imwrite(filepath,cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def load_checkpoint(model, weights):
    checkpoint = torch.load(weights)
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except:
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] # remove `module.`
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

task    = args.task
inp_dir = args.input_dir
out_dir = args.result_dir
res_dir = out_dir + '/rescaled/'
os.makedirs(out_dir, exist_ok=True)
os.makedirs(res_dir, exist_ok=True)





load_file = run_path(os.path.join("models/MPRNet",task, "MPRNet.py"))
model = load_file['MPRNet']()
# for img_path in tqdm(os.listdir(inp_dir), desc="Rescale to 4 images"):
#     # print(img_path)
#     if img_path.endswith('.jpg'):
#         rescale(inp_dir + img_path, res_dir) # res_dir 에 4등분된 이미지들 저장



load_file = run_path(os.path.join("models/MPRNet",task, "MPRNet.py"))
model = load_file['MPRNet']()
model.cuda()
weights = os.path.join('/home/stellacustodis/ChallengingWeatherReID/pretrained/MPRNet/', 'model_'+task.lower()+'.pth')
load_checkpoint(model, weights)
model.eval()

img_multiple_of = 8

files = natsorted(glob(os.path.join(inp_dir, '*.jpg'))
                + glob(os.path.join(inp_dir, '*.JPG'))
                + glob(os.path.join(inp_dir, '*.png'))
                + glob(os.path.join(inp_dir, '*.PNG')))
if len(files) == 0:
    raise Exception(f"폴더에 파일 없다 친구야 {inp_dir}")

for file_ in tqdm(files, desc="Processing images"):
    start = time.time()
    img = Image.open(file_).convert('RGB')
    input_ = TF.to_tensor(img).unsqueeze(0).cuda()

    # Pad the input if not_multiple_of 8 
    h,w = input_.shape[2], input_.shape[3]
    H,W = ((h+img_multiple_of)//img_multiple_of)*img_multiple_of, ((w+img_multiple_of)//img_multiple_of)*img_multiple_of
    padh = H-h if h%img_multiple_of!=0 else 0
    padw = W-w if w%img_multiple_of!=0 else 0
    input_ = F.pad(input_, (0,padw,0,padh), 'reflect')

    with torch.no_grad():
        restored = model(input_)
    restored = restored[0]
    restored = torch.clamp(restored, 0, 1)

    # Unpad the output
    restored = restored[:,:,:h,:w]

    restored = restored.permute(0, 2, 3, 1).cpu().detach().numpy()
    restored = img_as_ubyte(restored[0])

    f = os.path.splitext(os.path.split(file_)[-1])[0]
    save_img((os.path.join(out_dir, f+'.jpg')), restored)
    
# print(f"Scaled files saved at {res_dir}")
print("Time: ", time.time() - start)
# for img_name in tqdm(os.listdir(res_dir), desc = "Integrating images"):
#     if '_1.jpg' in img_name:
#         org_name = img_name.replace('_1.jpg', '')
#         # print(org_name)
#         integrate(org_name, res_dir, out_dir)









