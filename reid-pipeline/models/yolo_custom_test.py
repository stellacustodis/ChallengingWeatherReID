from ultralytics import YOLO
import os
import argparse
import time
from pathlib import Path
import json

def rename_images(folder_path):
    folder = Path(folder_path)
    image_files = sorted(folder.glob("*.jpg"))  # 확장자가 jpg인 파일만 대상으로 함
    
    for image in image_files:
        name, ext = image.stem, image.suffix
        
        if '_' in name:
            main_index, sub_index = name.split('_')
            new_name = f"{main_index}_{sub_index}.{ext[1:]}"
        else:
            main_index = name
            sub_index = 1
            new_name = f"{main_index}_{sub_index}.{ext[1:]}"
        
        new_path = folder / new_name
        image.rename(new_path)
def save_detection_info_to_json(results, output_dir):
    """Save center coordinates, confidence scores, and detailed image names to JSON format."""
    output_dir = Path(output_dir)
    json_path = output_dir / "detection_info.json"
    data = []

    for result in results:
        if result.boxes is None:
            continue  # Skip if no detections

        # Loop through detections in the result
        for idx, box in enumerate(result.boxes):
            # Extract the generated cropped image name (e.g., 0018_1.jpg)
            cropped_image_name = f"{Path(result.path).stem}_{idx + 1}.jpg"

            # Calculate center coordinates
            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            width = x_max - x_min
            height = y_max - y_min
            # Extract confidence score
            confidence = box.conf[0].item()

            # Store detection data
            detection = {
                "video": Path(result.path).parent.name,
                "image": cropped_image_name,  # Use the generated cropped image name
                "detections": [
                    {
                        "center": [center_x, center_y],
                        "confidence": confidence,
                        "width": width,
                        "height": height,
                        "bbox" : [x_min, y_min, x_max, y_max]
                    }
                ]
                
            }

            data.append(detection)

    # Save the data to JSON
    with open(json_path, "w") as json_file:
        json.dump(data, json_file, indent=4)

# 사용 예시
start = time.time()
parser = argparse.ArgumentParser(description = 'Yolo 11 test.py')
parser.add_argument('--input_dir', default = '/home/stellacustodis/ChallengingWeatherReID/data/real/clear/', type = str, help = 'Directory of validation images')
parser.add_argument('--result_dir', default = '/home/stellacustodis/ChallengingWeatherReID/data/label/clear/', type = str, help = 'Directory for results')
args = parser.parse_args()

input_dir = args.input_dir
result_dir = args.result_dir

# Load a model
model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/yolo11m.pt")  # load a pretrained model (recommended for training)
results = model.predict(source=input_dir, conf=0.5, iou=0.5,save_crop=True, save_dir = result_dir, exist_ok = True, classes = 0 , name = 'query', project = result_dir)
rename_images(result_dir + '/query/person')
save_detection_info_to_json(results, result_dir + '/query/person')
print('Time: ', time.time() - start)


# from ultralytics import YOLO
# import os
# import argparse
# import time
# from pathlib import Path
# import json

# def rename_images(folder_path):
#     """Rename cropped images to include indices."""
#     folder = Path(folder_path)
#     image_files = sorted(folder.glob("*.jpg"))  # 확장자가 jpg인 파일만 대상으로 함
    
#     for image in image_files:
#         name, ext = image.stem, image.suffix
        
#         if '_' in name:
#             main_index, sub_index = name.split('_')
#             new_name = f"{main_index}_{sub_index}{ext}"
#         else:
#             main_index = name
#             sub_index = 1
#             new_name = f"{main_index}_{sub_index}{ext}"
        
#         new_path = folder / new_name
#         image.rename(new_path)

# def save_detection_info_to_json(results, output_dir):
#     """Save center coordinates, confidence scores, and detailed image names to JSON format."""
#     output_dir = Path(output_dir)
#     json_path = output_dir / "detection_info.json"
#     data = []

#     for result in results:
#         if result.boxes is None:
#             continue  # Skip if no detections

#         # Loop through detections in the result
#         for idx, box in enumerate(result.boxes):
#             # Extract the generated cropped image name (e.g., 0018_1.jpg)
#             cropped_image_name = f"{Path(result.path).stem}_{idx + 1}.jpg"

#             # Calculate center coordinates
#             x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
#             center_x = (x_min + x_max) / 2
#             center_y = (y_min + y_max) / 2
#             width = x_max - x_min
#             height = y_max - y_min
#             # Extract confidence score
#             confidence = box.conf[0].item()

#             # Store detection data
#             detection = {
#                 "video": Path(result.path).parent.name,
#                 "image": cropped_image_name,  # Use the generated cropped image name
#                 "detections": [
#                     {
#                         "center": [center_x, center_y],
#                         "confidence": confidence,
#                         "width": width,
#                         "height": height,
#                         "bbox" : [x_min, y_min, x_max, y_max]
#                     }
#                 ]
                
#             }

#             data.append(detection)

#     # Save the data to JSON
#     with open(json_path, "w") as json_file:
#         json.dump(data, json_file, indent=4)

# # Main execution
# start = time.time()
# parser = argparse.ArgumentParser(description='YOLO 11 test.py')
# parser.add_argument('--input_dir', default='/home/stellacustodis/ChallengingWeatherReID/data/real/night_snow/', type=str, help='Directory of validation images')
# parser.add_argument('--result_dir', default='/home/stellacustodis/ChallengingWeatherReID/data/label/night_snow/', type=str, help='Directory for results')
# args = parser.parse_args()

# num = 10
# input_dir = args.input_dir + str(num)
# result_dir = args.result_dir + str(num)

# for i in range(9, num+1):
#     input_dir = args.input_dir + str(i)
#     result_dir = args.result_dir + str(i)

#     # Load a model
#     model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/yolo11m.pt")  # load a pretrained model

#     # Filter only image files from the input directory
#     image_files = []
#     for root, _, files in os.walk(input_dir):
#         for file in files:
#             if file.lower().endswith(('.jpg', '.jpeg', '.png')):
#                 image_files.append(os.path.join(root, file))

#     # Run YOLO prediction
#     results = model.predict(
#         source=image_files,
#         conf=0.5,
#         iou=0.5,
#         save_crop=True,
#         save_dir=result_dir,
#         exist_ok=True,
#         classes=0,
#         name='query',
#         project=result_dir
#     )

#     # Save detection information to JSON
#     save_detection_info_to_json(results, result_dir + '/query/person')

#     # Rename cropped images
#     rename_images(result_dir + '/query/person')

#     print('Time: ', time.time() - start)
