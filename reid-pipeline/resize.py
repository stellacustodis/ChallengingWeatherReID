import os
import cv2
import numpy as np



path = 'new_data_test'
newpath = 'new_data_test_resize'

if not os.path.exists(newpath):
    os.makedirs(newpath)

for file in os.listdir(path):
    img_path = os.path.join(path, file)
    img = cv2.imread(img_path)

    img_new = np.zeros((1080, 1920, 3), dtype=np.uint8)

    img_new[:img.shape[0], :img.shape[1], :] = img
    save_path = os.path.join(newpath, file)
    cv2.imwrite(save_path, img_new)


# img_dir = './system_data_03/'
# img_file_names = sorted(os.listdir(img_dir))
# print(len(img_file_names))
# count = 0
# for file_name in img_file_names:
#     tmp = int(file_name[6:10])
#     if tmp >= 434:
#         src = img_dir + file_name
#         dst = img_dir + file_name[:10] + '_c4s1' + file_name[10:]
#         print(src,dst)
#         os.rename(src, dst)