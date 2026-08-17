import os
import pandas as pd
import cv2
from shutil import copyfile

# CSV 파일 경로 및 이미지 폴더 경로 설정
csv_file_path = '../Dataset/Fashion-How24_sub2_train.csv'
image_folder_base = '../Dataset/train'
output_base = '../Dataset_yolo'

# YOLO 데이터셋 폴더 생성
os.makedirs(os.path.join(output_base, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(output_base, 'labels', 'train'), exist_ok=True)

# CSV 파일 읽기
df = pd.read_csv(csv_file_path)

# 클래스 수 설정 (예: Color가 클래스)
classes = sorted(df['Color'].unique())
class_map = {cls: idx for idx, cls in enumerate(classes)}

# 이미지와 레이블 변환
for index, row in df.iterrows():
    image_name = row['image_name']
    bbox_xmin = row['BBox_xmin']
    bbox_ymin = row['BBox_ymin']
    bbox_xmax = row['BBox_xmax']
    bbox_ymax = row['BBox_ymax']
    class_id = class_map[row['Color']]
    class_id = 0  # 클래스가 1개인 경우

    # 이미지 경로 설정 및 복사
    image_folder = os.path.join(image_folder_base, os.path.dirname(image_name))
    image_path = os.path.join(image_folder, os.path.basename(image_name))
    img = cv2.imread(image_path)
    if img is None:
        print(f"Image not found: {image_path}")
        continue
    
    # 이미지 크기 정보
    h, w, _ = img.shape
    
    # YOLO 형식으로 변환 (중심점 x, y, 너비, 높이)
    x_center = (bbox_xmin + bbox_xmax) / 2.0 / w
    y_center = (bbox_ymin + bbox_ymax) / 2.0 / h
    bbox_width = (bbox_xmax - bbox_xmin) / w
    bbox_height = (bbox_ymax - bbox_ymin) / h
    
    # 레이블 텍스트 파일 작성
    label_path = os.path.join(output_base, 'labels', 'train', os.path.splitext(os.path.basename(image_name))[0] + '.txt')
    with open(label_path, 'w') as f:
        f.write(f"{class_id} {x_center} {y_center} {bbox_width} {bbox_height}\n")
    
    # 이미지 복사
    output_image_path = os.path.join(output_base, 'images', 'train', os.path.basename(image_name))
    copyfile(image_path, output_image_path)

print("YOLO 형식 데이터셋 생성 완료")
