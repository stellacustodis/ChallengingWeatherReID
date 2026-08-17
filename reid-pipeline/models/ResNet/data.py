import os
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torchvision.transforms as T
from PIL import Image
import random

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['jpeg', 'JPEG', 'jpg', 'png', 'JPG', 'PNG', 'gif', 'tif', 'psd'])

# Rain_Snow_Blur_Haze_Lowlight

class DataLoaderTrain(Dataset):
    def __init__(self, img_dir, is_train, img_dup):
        super(DataLoaderTrain, self).__init__()

        self.img_file_names_tmp = sorted(os.listdir(img_dir))
        self.img_file_names = sorted(os.listdir(img_dir))
        for _ in range(img_dup-1):
            self.img_file_names.extend(self.img_file_names_tmp)
        self.img_file_paths = [os.path.join(img_dir, x)  for x in self.img_file_names if is_image_file(x)]
        self.sizex = len(self.img_file_names)  # get the size of target
        self.ps = 1280
        self.is_train = is_train

    def __len__(self):
        return self.sizex

    def __getitem__(self, index):
        index_ = index % self.sizex
        ps = self.ps
        imp_path = self.img_file_paths[index_]
        img = Image.open(imp_path)
        # img_type_name = self.img_file_names[index_][0:5]

        # if img_type_name == '00000':    # 맑음
        #     img_type = 0
        # elif img_type_name == '00001':  # 야간
        #     img_type = 1
        # elif img_type_name == '00010':  # 안개
        #     img_type = 2
        # elif img_type_name == '00100':  # 떨림
        #     img_type = 3
        # elif img_type_name == '01000':  # 눈
        #     img_type = 4
        # elif img_type_name == '10000':  # 비
        #     img_type = 5
        # elif img_type_name == '00101':  # 야간에 떨림
        #     img_type = 6
        # elif img_type_name == '01001':  # 야간에 눈
        #     img_type = 7
        # elif img_type_name == '10001':  # 야간에 비
        #     img_type = 8
        # elif img_type_name == '00110':  # 안개 떨림
        #     img_type = 9
        # # elif img_type_name == '01010':  # 안개 눈
        # #     img_type = 10
        # # elif img_type_name == '10010':  # 안개 비
        # #     img_type = 11
        # elif img_type_name == '01100':  # 눈 떨림
        #     img_type = 10
        # elif img_type_name == '10100':  # 비 떨림
        #     img_type = 11
        # elif img_type_name == '01101':  # 야간에 눈 오고 떨림
        #     img_type = 12
        # elif img_type_name == '10101':  # 야간에 비 오고 떨림
        #     img_type = 13
        # # elif img_type_name == '01110':  # 안개에 눈 오고 떨림
        # #     img_type = 16
        # # elif img_type_name == '10110':  # 안개에 비 오고 떨림
        # #     img_type = 17
        # else:
        #     raise ValueError(f"Unknown image type name: {img_type_name}")

        if self.is_train:
            # w,h = img.size
            # padw = ps-w if w<ps else 0
            # padh = ps-h if h<ps else 0
            # # Reflect Pad in case image is smaller than patch_size
            # if padw!=0 or padh!=0:
            #     img = TF.pad(img, (0,0,padw,padh), padding_mode='reflect')

            img = TF.to_tensor(img)
            # hh, ww = img.shape[1], img.shape[2]
            # rr     = random.randint(0, hh-ps)
            # cc     = random.randint(0, ww-ps)
            # aug    = random.randint(0, 8)

            # # Crop patch
            # img = img[:, rr:rr+ps, cc:cc+ps]
            transpose = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),

                T.ToTensor(),  # Convert PIL image to tensor before applying RandomErasing
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                T.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False),
            ])
            img = transpose(TF.to_pil_image(img))
            # Data Augmentations
            # if aug==1:
            #     img = img.flip(1)
            # elif aug==2:
            #     img = img.flip(2)
            # elif aug==3:
            #     img = torch.rot90(img,dims=(1,2))
            # elif aug==4:
            #     img = torch.rot90(img,dims=(1,2), k=2) 
            # elif aug==5:
            #     img = torch.rot90(img,dims=(1,2), k=3)
            # elif aug==6:
            #     img = torch.rot90(img.flip(1),dims=(1,2))
            # elif aug==7:
            #     img = torch.rot90(img.flip(2),dims=(1,2))
        else:
            img = TF.to_tensor(img)

        return img, self.img_file_paths[index_]

def get_training_data(img_dir, is_train, img_dup):
    assert os.path.exists(img_dir), f"Directory {img_dir} does not exist."
    return DataLoaderTrain(img_dir, is_train, img_dup)