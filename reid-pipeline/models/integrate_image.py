import os
import cv2
import numpy as np
import argparse



#-------------------------------------------------------------------------------------------

def integrate(org_name, input_dir, output_dir):
    # print(input_dir + org_name + '_1.jpg')
    org_name = org_name.split('.')[0]
    # print(org_name)
    img_1 = cv2.imread(input_dir + org_name + '_1.jpg')
    img_2 = cv2.imread(input_dir + org_name + '_2.jpg')
    img_3 = cv2.imread(input_dir + org_name + '_3.jpg')
    img_4 = cv2.imread(input_dir + org_name + '_4.jpg')


    top_half = np.hstack((img_1, img_2))
    bottom_half = np.hstack((img_3, img_4))
    original_img = np.vstack((top_half, bottom_half))
    # print(output_dir + org_name + '.jpg')
    cv2.imwrite(output_dir + org_name + '.jpg', original_img)

def main():
    parser = argparse.ArgumentParser(description='Integrate 4 images into 1')
    parser.add_argument('--input_dir', default = '/home/stellacustodis/Capstone/dataset/snow_image/result/', \
                        type=str, help='path to the folder containing the 4 scaled images') # 눈을 맨 처음 해서 일단 이렇게
    parser.add_argument('--output_dir', default = '/home/stellacustodis/Capstone/dataset/snow_image/snowy_25_integrated/', \
                        type=str, help = 'path to save the integrated iamge') # 이것도 눈 기준으로 일단 이렇게
    
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    # input_dir = '/home/stellacustodis/Capstone/dataset/snow_image/result/'
    # output_dir = '/home/stellacustodis/Capstone/dataset/snow_image/snowy_25_integrated/'
    # print(input_dir)
    # print(output_dir)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for img_name in os.listdir(input_dir):
        if '_1.jpg' in img_name:
            org_name = img_name.replace('_1.jpg', '')
            # print(org_name)
            integrate(org_name, input_dir, output_dir)

if __name__ == '__main__':
    main()
