import json
import os
import argparse
import cv2
import shutil

query_gt_label_path = './label/'

argparser = argparse.ArgumentParser(
    description='Convert GT label to JSON format')
argparser.add_argument(
    '--input_weather_query', type=str, help = 'clear, haze, rain, snow -> 0 / night, night_rain, night_snow -> 1', default='0')
argparser.add_argument(
    '--input_weather_gallery', type=str, help = 'clear, haze, rain, snow -> 0 / night, night_rain, night_snow -> 1', default='0')
argparser.add_argument(
    '--input_dir', type=str, help = 'path to the input json directory', default='./detect_data')
argparser.add_argument(
    '--gt_dir', type=str, help = 'path to the ground truth json directory', default = './label/')
argparser.add_argument(
    '--output_dir', type=str, help = 'path to the output json directory', default = './reid_result/')
argparser.add_argument(
    '--query_video_num', type=str, help = 'query video number', default = '6')
argparser.add_argument(
    '--gallery_video_num', type=str, help = 'gallery video number', default = '1,2,3,4')
argparser.add_argument(
    '--original_save_dir', type=str, help = 'path to the original image save directory', default = './original_data/')
args = argparser.parse_args()
input_weather_query = args.input_weather_query
input_weather_gallery = args.input_weather_gallery
input_dir = args.input_dir
gt_dir = args.gt_dir
output_dir = args.output_dir
query_video_num = args.query_video_num

gallery_video_num = args.gallery_video_num
original_save_dir = args.original_save_dir

gallery_video_num = []
gallery_original_video_num = []
gallery_original_video_weather = []
with open("./input_data/input_change_Name.json", "r") as input_change_name:
    input_change_name = json.load(input_change_name)
for entry in input_change_name:
    video_name = entry.get("video_name")
    original_video_name = entry.get("original_video_name")
    weather = entry.get("weather")
    if video_name in args.gallery_video_num: # '1,2,3,4'
        gallery_video_num.append(video_name)
        gallery_original_video_num.append(original_video_name)
        gallery_original_video_weather.append(weather)
        # print(video_name, original_video_name, weather)
    else:
        query_video_num = original_video_name
        query_weather = weather
        # print(video_name, original_video_name, weather)

print(gallery_video_num)
print(gallery_original_video_num)
print(gallery_original_video_weather)
print(query_video_num)
print(query_weather)


for i in range(1, 5):
    if not os.path.exists(original_save_dir + f'/{i}'):
        os.makedirs(original_save_dir + f'/{i}', exist_ok=True)
detect_path = './detect_data'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# if input_weather_query == '0':
#     query_gt_label_path = gt_dir + f'clear/{query_video_num}/updated_detection_info.json'
# elif input_weather_query == '1':
#     query_gt_label_path = gt_dir + f'night/{query_video_num}/updated_detection_info.json'

if query_weather in ['clear', 'haze', 'rain', 'snow']:
    query_gt_label_path = gt_dir + f'clear/{query_video_num}/updated_detection_info.json'
elif query_weather in ['night', 'night_rain', 'night_snow']:
    query_gt_label_path = gt_dir + f'night_enhanced/{query_video_num}/updated_detection_info.json'

base_path = './reid_result'
json_path = input_dir
query_json_file = json_path + '/5/detection_info.json'

query_dict = {}
for image_dir in os.listdir(base_path + '/1'):
    image_dir_path = os.path.join(base_path + '/1', image_dir)
    print(f"Processing image directory: {image_dir}")
    
    # Path to top3_ranked_results.txt
    top3_ranked_results = os.path.join(image_dir_path, 'top3_ranked_results.txt')
    if not os.path.exists(top3_ranked_results):
        print(f"File not found: {top3_ranked_results}")
        continue
    query_dict[image_dir] = []
    with open(top3_ranked_results, 'r') as f:
        lines = f.readlines()
        query_image_path, rank1_image_path, rank2_image_path, rank3_image_path = None, None, None, None
        
        # Parse lines
        for line in lines:
            if 'Query image' in line:
                query_image_path = line.split('=')[-1].strip()
                video_query = query_image_path.split('/')[-3]
                image_query = query_image_path.split('/')[-1]
                image_name = image_query.split('.')[0]
                for i in range(1, 5):
                    if not os.path.exists(original_save_dir + f'/{i}/{image_name}'):
                        os.makedirs(original_save_dir + f'/{i}/{image_name}', exist_ok=True) 

                # Add parsed data to the dictionary for this image_dir
                query_dict[image_dir].append({
                    "query_image_path": query_image_path,
                    "video_query": video_query,
                    "image_query": image_query
                })


# 쿼리 이미지의 정보 다 불러옴
with open(query_json_file, 'r') as q_file:
    query_data = json.load(q_file)

with open(query_gt_label_path, 'r') as gt_file:
    gt_data = json.load(gt_file)
def calculate_distance(center1, center2):
    import math
    return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
results = []

for query_entry in query_data:
    query_video = query_entry["video"]
    query_image = query_entry["image"]
    query_center = query_entry["detections"][0]["center"]

    min_distance = float('inf')
    closest_class = None
    closest_gt_video = None
    closest_gt_image = None

    for gt_entry in gt_data:
        for detection in gt_entry["detections"]:
            gt_center = detection["center"]
            gt_class = detection.get("class", None)

            # Calculate distance
            distance = calculate_distance(query_center, gt_center)
            if distance < min_distance:
                min_distance = distance
                closest_class = gt_class
                closest_gt_video = gt_entry["video"]
                closest_gt_image = gt_entry["image"]

    # Save the result in the dictionary
    results.append({
        "image": query_image,
        "query_video": query_video,
        "query_center": query_center,
        "closest_class": closest_class,
        "min_distance": min_distance,
        "gt_video": closest_gt_video,
        "gt_image": closest_gt_image,
        "weather": query_weather
    })

# Print results
for result in results:
    print(f"Query Image: {result['image']} (Video {result['query_video']})")
    print(f"Closest Match: {result['gt_image']} (Video {result['gt_video']})")
    print(f"Class: {result['closest_class']}, Min Distance: {result['min_distance']}")
    print("-" * 50)

# Save results to a JSON file if needed
with open("./reid_result/query_closest_matches.json", "w") as output_file:
    json.dump(results, output_file, indent=4)




# Iterate over subfolders
results = []
original_image_dir = []
for subfolder in os.listdir(base_path):
    subfolder_path = os.path.join(base_path, subfolder)

    

    if not os.path.isdir(subfolder_path):
        print(f"Skipping non-directory: {subfolder_path}")
        continue
    # real_video_num = gallery_video_num.split(',')[int(subfolder)-1]
    real_video_num = gallery_original_video_num[int(subfolder)-1]
    # Skip non-directories
    gallery_json_file = os.path.join(json_path, f'{subfolder}/detection_info.json')

    if gallery_original_video_weather[int(subfolder) - 1] in ['clear', 'clear_haze', 'rain', 'snow']:
        gallery_gt_label_path = gt_dir + f'clear/{real_video_num}/updated_detection_info.json'
    elif gallery_original_video_weather[int(subfolder) - 1]  in ['night', 'night_rain', 'night_snow']:
        gallery_gt_label_path = gt_dir + f'night_enhanced/{real_video_num}/updated_detection_info.json'
    with open(gallery_gt_label_path, 'r') as gt_file: #+++++++++++++++++++++++++++++fgdsagfsgsdfhsdfbsfdgbsdfghsertnfdgnsdfghsdf
        gt_data = json.load(gt_file)

    if not os.path.exists(gallery_json_file):
        print(f"Gallery JSON file not found: {gallery_json_file}")
        continue

    with open(gallery_json_file, 'r') as g_file:
        gallery_data = json.load(g_file)

    for image_dir in os.listdir(subfolder_path):
        image_dir_path = os.path.join(subfolder_path, image_dir)

        # Skip non-directories
        if not os.path.isdir(image_dir_path):
            print(f"Skipping non-directory: {image_dir_path}")
            continue

        top3_ranked_results = os.path.join(image_dir_path, 'top3_ranked_results.txt')
        if not os.path.exists(top3_ranked_results):
            print(f"File not found: {top3_ranked_results}")
            continue

        with open(top3_ranked_results, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if 'Query image' in line:
                    query_image_path = line.split('=')[-1].strip()
                    query_video = query_image_path.split('/')[-2]
                    query_image = query_image_path.split('/')[-1]
                    image_name = query_image.split('.')[0]
                elif 'Rank 1' in line:
                    rank1_image_path = line.split('=')[-1].strip()
                    rank1_video = rank1_image_path.split('/')[-2]
                    rank1_image = rank1_image_path.split('/')[-1]
                    with open(detect_path + '/' + rank1_video + '/detection_info.json', 'r') as detect_file:
                        print(rank1_video)
                        detect_data = json.load(detect_file)
                        for detect_entry in detect_data:
                            if rank1_image == detect_entry["image"]:
                                detect_bbox = detect_entry["detections"][0]["bbox"]
                                print(detect_bbox)
                                x1, y1, x2, y2 = map(int, detect_bbox)
                                original_image = cv2.imread('./input_data/' + rank1_video + '/' + rank1_image.split('_')[0] + '.jpg')
                                cropped_image = original_image[y1:y2, x1:x2]
                                output_path = base_path + f'/{rank1_video}/{image_name}/original_1.jpg'
                                cv2.imwrite(output_path, cropped_image)
                                break
                    # shutil.copy(detect_path + '/' + rank1_video + '/' + rank1_image, base_path + '/' + rank1_video + '/' + image_name + '/' + 'original_1.jpg')
                elif 'Rank 2' in line:
                    rank2_image_path = line.split('=')[-1].strip()
                    rank2_video = rank2_image_path.split('/')[-2]
                    rank2_image = rank2_image_path.split('/')[-1]
                    with open(detect_path + '/' + rank2_video + '/detection_info.json', 'r') as detect_file:
                        detect_data = json.load(detect_file)
                        for detect_entry in detect_data:
                            if rank2_image == detect_entry["image"]:
                                detect_bbox = detect_entry["detections"][0]["bbox"]
                                print(detect_bbox)
                                x1, y1, x2, y2 = map(int, detect_bbox)
                                original_image = cv2.imread('./input_data/' + rank2_video + '/' + rank2_image.split('_')[0] + '.jpg')
                                cropped_image = original_image[y1:y2, x1:x2]
                                output_path = base_path + f'/{rank2_video}/{image_name}/original_2.jpg'
                                cv2.imwrite(output_path, cropped_image)
                                break
                    # shutil.copy(detect_path + '/' + rank2_video + '/' + rank2_image, base_path + '/' + rank2_video + '/' + image_name + '/' + 'original_2.jpg')
                elif 'Rank 3' in line:
                    rank3_image_path = line.split('=')[-1].strip()
                    rank3_video = rank3_image_path.split('/')[-2]
                    rank3_image = rank3_image_path.split('/')[-1]
                    with open(detect_path + '/' + rank3_video + '/detection_info.json', 'r') as detect_file:
                        detect_data = json.load(detect_file)
                        for detect_entry in detect_data:
                            if rank3_image == detect_entry["image"]:
                                detect_bbox = detect_entry["detections"][0]["bbox"]
                                print(detect_bbox)
                                x1, y1, x2, y2 = map(int, detect_bbox)
                                original_image = cv2.imread('./input_data/' + rank3_video + '/' + rank3_image.split('_')[0] + '.jpg')
                                cropped_image = original_image[y1:y2, x1:x2]
                                output_path = base_path + f'/{rank3_video}/{image_name}/original_3.jpg'
                                cv2.imwrite(output_path, cropped_image)
                                break
                    # shutil.copy(detect_path + '/' + rank3_video + '/' + rank3_image, base_path + '/' + rank3_video + '/' + image_name + '/' + 'original_3.jpg')

        for rank, (video, image) in enumerate(
            [(rank1_video, rank1_image), (rank2_video, rank2_image), (rank3_video, rank3_image)], start=1
        ):
            for gallery_entry in gallery_data:
                
                if gallery_entry["video"] == video and gallery_entry["image"] == image:
                    gallery_center = gallery_entry["detections"][0]["center"]
                    # Find closest match in GT data
                    min_distance = float('inf')
                    closest_class = None
                    for gt_entry in gt_data:
                        for detection in gt_entry["detections"]:
                            gt_center = detection["center"]
                            gt_class = detection.get("class", "Unknown")
                            distance = calculate_distance(gallery_center, gt_center)
                            if distance < min_distance:
                                min_distance = distance
                                closest_class = gt_class
                                closest_gt_image = gt_entry["image"]

                    # Save result
                    results.append({
                        "subfolder": subfolder,
                        "rank": rank,
                        "video": real_video_num,
                        "image": image,
                        "closest_class": closest_class,
                        "min_distance": min_distance,
                        "query_name": image_dir,
                        "weather": gallery_original_video_weather[int(subfolder) - 1],
                        "gt_image": closest_gt_image
                    })

# Output results to JSON
output_file = os.path.join(base_path, "gallery_closest_labels.json")
with open(output_file, 'w') as out_file:
    json.dump(results, out_file, indent=4)

print(f"Results saved to {output_file}")




with open("./reid_result/gallery_closest_labels.json", "r") as f:
    gallery_data = json.load(f)



# JSON 파일 읽기
with open("./reid_result/gallery_closest_labels.json", "r") as gallery_file:
    gallery_data = json.load(gallery_file)

with open("./reid_result/query_closest_matches.json", "r") as query_file:
    query_data = json.load(query_file)

# Query 데이터를 딕셔너리로 변환 (image 이름으로 접근하기 쉽게)
query_dict = {entry["image"]: entry for entry in query_data}

# 결과 저장용 리스트
results = []

# Gallery 데이터를 순회하며 closest_class 비교
for gallery_entry in gallery_data:
    
    query_name = gallery_entry["query_name"]
    query_image_name = query_name + '.jpg'
    gallery_closest_class = gallery_entry["closest_class"]
    
    # print(query_image_naem in query_dict)
    # query_name에 해당하는 query_closest_class 가져오기
    if query_image_name in query_dict:
        query_closest_class = query_dict[query_image_name]["closest_class"]
        
        # 일치 여부 확인
        if gallery_closest_class == query_closest_class:
            match_result = "MATCH"
            gallery_image_path = os.path.join(base_path, gallery_entry["subfolder"], query_name, f"rank_{gallery_entry['rank']}.jpg")
            image = cv2.imread(gallery_image_path)
            color = (0, 255, 0)  # 녹색
            thickness = 2
            cv2.resize(image, (200, 100))
            image_with_border = cv2.copyMakeBorder(
                image, thickness, thickness, thickness, thickness, cv2.BORDER_CONSTANT, value=color
            )

            cv2.imwrite(gallery_image_path, image_with_border)
        else:
            match_result = "MISMATCH"
            gallery_image_path = os.path.join(base_path, gallery_entry["subfolder"], query_name, f"rank_{gallery_entry['rank']}.jpg")
            image = cv2.imread(gallery_image_path)
            color = (0, 0, 255)  # 적색
            thickness = 2
            cv2.resize(image, (200, 100))
            image_with_border = cv2.copyMakeBorder(
                image, thickness, thickness, thickness, thickness, cv2.BORDER_CONSTANT, value=color
            )

            cv2.imwrite(gallery_image_path, image_with_border)            
        
        # 결과 저장
        results.append({
            "subfolder": gallery_entry["subfolder"],
            "query_name": query_name,
            "gallery_image": gallery_entry["image"],
            "gallery_closest_class": gallery_closest_class,
            "query_closest_class": query_closest_class,
            "match_result": match_result,
            "original_video_name": gallery_entry["video"]
        })
    else:
        print(f"Query name {query_name} not found in query_closest_matches.json")

for result in results:
    print(f"Query Name: {result['query_name']}")
    print(f"Gallery Image: {result['gallery_image']}")
    print(f"Gallery Closest Class: {result['gallery_closest_class']}")
    print(f"Query Closest Class: {result['query_closest_class']}")
    print(f"Match Result: {result['match_result']}")
    print("-" * 50)

# JSON 파일로 저장 (선택 사항)
output_file_path = "./reid_result/match_results.json"
with open(output_file_path, "w") as output_file:
    json.dump(results, output_file, indent=4)

print(f"Match results saved to {output_file_path}")




