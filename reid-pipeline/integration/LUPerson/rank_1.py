import numpy as np
import torch
import torch.nn.functional as F
import argparse
import os
import shutil
import time
import json
import cv2

argparser = argparse.ArgumentParser()
argparser.add_argument('--gallery_dir', type=str, default='gallery_vec')
argparser.add_argument('--query', type=str, default='00010_0162_c4s1_C_01_23_ggj_su_11-06_11-45-06_b_for_DF4.npy')
argparser.add_argument('--save_dir', type=str, default='reid_result')
argparser.add_argument('--query_dir', type=str, default='query_vec')
argparser.add_argument('--input_image_dir', type=str, default='result_data/')

args = argparser.parse_args()
start = time.time()
save_dir = args.save_dir
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

image_dir = args.input_image_dir
query_dir = args.query_dir

for query in os.listdir(query_dir):
    query_feature = np.load(os.path.join(query_dir, query))
    query_feature = torch.from_numpy(query_feature).cuda()
    query_feature = F.normalize(query_feature, dim=1)

    rank_list = []
    for img_numpy in os.listdir(args.gallery_dir):
        img_path = os.path.join(args.gallery_dir, img_numpy)
        gallery_feature = np.load(img_path)
        gallery_feature = torch.from_numpy(gallery_feature).cuda()
        gallery_feature = F.normalize(gallery_feature, dim=1)

        dist = 1 - torch.mm(query_feature, gallery_feature.t())
        dist = dist.cpu().numpy().item()

        rank_list.append((dist, img_path))

    rank_list = sorted(rank_list, key=lambda x: x[0])[:3]

    # Save top 3 results
    for rank, (dist, path) in enumerate(rank_list, start=1):
        print(f"Rank {rank}: Distance={dist}, Path={path}")
    name = query.split('.')[0]
    # print(query)
    query_image_dir = '/'.join(image_dir.split('/')[:-2]) + '/5/restore_image'
    # print(query_image_dir)
    # print(os.path.join('/'.join(image_dir.split('/')[:-2]) + '/5/restore_image', query.replace('.npy', '.jpg')))
    query_image_path = os.path.join('/'.join(image_dir.split('/')[:-2]) + '/5/restore_image', query.replace('.npy', '.jpg'))
    if not os.path.exists(os.path.join(save_dir, name)):
        os.makedirs(os.path.join(save_dir, name))
    # Save results to a file if needed
    save_path = os.path.join(save_dir, f'{name}/top3_ranked_results.txt')

    with open(save_path, 'w') as f:
        f.write(f"Query image={query_image_path}\n")
        for rank, (dist, path) in enumerate(rank_list, start=1):
            image_name = path.split('/')[-1].replace('.npy', '.jpg')
            
            # org_path = os.path.join(image_dir, image_name.split('_')[0], 'restore_image') # 가짜 데이터는 얘로 써야함
            org_path = os.path.join(image_dir, image_name)
            save_path = os.path.join(save_dir, query.split('.')[0])
            f.write(f"Rank {rank}: Distance={dist}, Path={org_path}\n")
            print(org_path)
            # print(image_dir)
            # print(image_name)
            # print(org_path)
            # shutil.copy(image_dir, os.path.join(save_path , f'rank_{rank}.jpg'))
            shutil.copy(org_path, os.path.join(save_path, f'rank_{rank}.jpg'))
        # Copy and save the query image
        # shutil.copy(query_image_path, os.path.join(save_dir, name, 'query_image.jpg'))
        # shutil.copyfile(query_image_path, os.path.join(save_dir, name, 'query_image.jpg'))
        os.system(f"cp {query_image_path} {os.path.join(save_dir, name, 'query_image.jpg')}")
        # img = cv2.imread({os.path.join(save_dir, name, 'query_image.jpg')})
        # cv2.imwrite(os.path.join(save_dir, name, 'query_image.jpg'), img)

print(f"total time: {time.time() - start}")

with open('./reid_result/result.txt', 'w') as f:
    f.write(f"Processing Done")