import torch
import argparse
import os
from tqdm import tqdm
from data import get_training_data, DataLoaderTrain
from torch.utils.data import DataLoader
from models import ResNet, BasicBlock
import shutil

parser = argparse.ArgumentParser(description='Resnet test.py for weather classification')

parser.add_argument('--input_dir', default = '/home/stellacustodis/ChallengingWeatherReID/input_data/1/', type=str, help='Directory of validation images')
parser.add_argument('--result_dir', default = '/home/stellacustodis/ChallengingWeatherReID/result_data/1/', type=str, help='Directory for results')
parser.add_argument('--weights_dir', default = '/home/stellacustodis/ChallengingWeatherReID/pretrained/weather_Resnet/resnet_18_9770_9566.pth', type=str, help='Path to weights')

args = parser.parse_args()

test_dir = args.input_dir
result_dir = args.result_dir
weights_dir = args.weights_dir

test_dataset = get_training_data(test_dir, is_train=False, img_dup=1)
test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=1, drop_last=False, pin_memory=True)
# test_loader = DataLoaderTrain(test_loader)
resnet_18 = ResNet(bn_norm="BN", with_ibn=True, with_se=False, with_nl=False, block=BasicBlock, layers=[2,2,2,2], non_layers=[0,0,0,0], stride = 1)

model = resnet_18
state_dict = torch.load(weights_dir, map_location=torch.device('cpu'))
model.load_state_dict(state_dict, strict=False)
model.to(torch.device('cuda'))


# Test Phase
with torch.no_grad():
    model.eval()
    for step, batch in enumerate(tqdm(test_loader, desc="Processing Batches", unit="batch")):
        # input and target
        batch[0] = batch[0].to(torch.device('cuda'))
        logits = model(batch[0])
        _, predict = logits.max(1)

        img_type_dict = {
            0: '00000', 1: '00001', 2: '00010', 3: '01000', 4: '10000', 
            5: '01001', 6: '10001'
        }
        img_type_name = img_type_dict.get(predict.item(), 'Unknown')

        # file_path = '/'.join(batch[1][0].split('/')[:-1])
        file_path = '/'.join(batch[1][0].split('/')[:-3])
        img_name = batch[1][0].split('/')[-1]
        # img_type_folder = os.path.join(file_path, img_type_name)
        img_type_folder = os.path.join(result_dir, img_type_name)
        # print(img_type_folder)
        # print(result_dir)
        if not os.path.exists(result_dir):
            os.mkdir(result_dir)
        if not os.path.exists(img_type_folder):
            os.mkdir(img_type_folder)
        
        shutil.copy(batch[1][0], os.path.join(img_type_folder, img_name))


