import os
import cv2
import argparse

# input_dir = '/home/stellacustodis/Capstone/dataset/snow_image/snowy_25/'
# output_dir = '/home/stellacustodis/Capstone/dataset/snow_image/snowy_25_scaled/'
def rescale(img_path, output_dir):
    img_name = img_path.split('/')[-1].replace('.jpg', '')
    # print(img_path)
    org_img = cv2.imread(img_path)
    # print(org_img.shape)
    img_1 = org_img[0:org_img.shape[0]//2, 0:org_img.shape[1]//2, :]
    img_2 = org_img[0:org_img.shape[0]//2, org_img.shape[1]//2:, :]
    img_3 = org_img[org_img.shape[0]//2:, 0:org_img.shape[1]//2, :]
    img_4 = org_img[org_img.shape[0]//2:, org_img.shape[1]//2:, :]
    cv2.imwrite(output_dir + img_name + '_1.jpg', img_1)
    cv2.imwrite(output_dir + img_name + '_2.jpg', img_2)
    cv2.imwrite(output_dir + img_name + '_3.jpg', img_3)
    cv2.imwrite(output_dir + img_name + '_4.jpg', img_4)

def main():
    parser = argparse.ArgumentParser(description='Integrate 4 images into 1')
    parser.add_argument('--input_dir', default = '/home/stellacustodis/dataset/data_train_00101/org/', \
                        type=str, help='path to the folder containing the 4 scaled images') # 눈을 맨 처음 해서 일단 이렇게
    parser.add_argument('--output_dir', default = '/home/stellacustodis/dataset/data_train_00101/scaled/', \
                        type=str, help = 'path to save the integrated iamge') # 이것도 눈 기준으로 일단 이렇게    main()

    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for img_path in os.listdir(input_dir):
        if img_path.endswith('.jpg'):
            rescale(input_dir + img_path, output_dir)

if __name__ == '__main__':

    main()