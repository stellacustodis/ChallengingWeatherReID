import torchvision.transforms.functional as TF
import torch
from torch.utils.data import Dataset

import os
import random
from PIL import Image

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['jpeg', 'JPEG', 'jpg', 'png', 'JPG', 'PNG', 'gif', 'tif', 'psd'])

class DataLoaderTrain(Dataset):
    def __init__(self, img_dir):
        super(DataLoaderTrain, self).__init__()

        self.img_file_names = sorted(os.listdir(img_dir))

        self.img_file_paths = [os.path.join(img_dir, x)  for x in self.img_file_names if is_image_file(x)]

        self.sizex = len(self.img_file_names)  # get the size of target

        self.ps = 320

    def __len__(self):
        return self.sizex

    def __getitem__(self, index):
        index_ = index % self.sizex
        ps = self.ps

        imp_path = self.img_file_paths[index_]

        img = Image.open(imp_path)

        img_type_name = self.img_file_names[index_][0:4]

        if img_type_name == 'Rain':
            img_type = 0
        elif img_type_name == 'Snow':
            img_type = 1
        elif img_type_name == 'Haze':
            img_type = 2
        elif img_type_name == 'Lowl':
            img_type = 3
        elif img_type_name == 'Blur':
            img_type = 4
        else:
            raise ValueError(f"Unknown image type name: {img_type_name}")


        w,h = img.size
        padw = ps-w if w<ps else 0
        padh = ps-h if h<ps else 0

        # Reflect Pad in case image is smaller than patch_size
        if padw!=0 or padh!=0:
            img = TF.pad(img, (0,0,padw,padh), padding_mode='reflect')

        img = TF.to_tensor(img)

        hh, ww = img.shape[1], img.shape[2]

        rr     = random.randint(0, hh-ps)
        cc     = random.randint(0, ww-ps)
        aug    = random.randint(0, 8)

        # Crop patch
        img = img[:, rr:rr+ps, cc:cc+ps]

        # Data Augmentations
        if aug==1:
            img = img.flip(1)
        elif aug==2:
            img = img.flip(2)
        elif aug==3:
            img = torch.rot90(img,dims=(1,2))
        elif aug==4:
            img = torch.rot90(img,dims=(1,2), k=2)
        elif aug==5:
            img = torch.rot90(img,dims=(1,2), k=3)
        elif aug==6:
            img = torch.rot90(img.flip(1),dims=(1,2))
        elif aug==7:
            img = torch.rot90(img.flip(2),dims=(1,2))

        return img, img_type, self.img_file_paths[index_]

# 마찬가지로 데이터셋 불러오기
def get_training_data(img_dir):
    assert os.path.exists(img_dir), f"Directory {img_dir} does not exist."
    return DataLoaderTrain(img_dir)

