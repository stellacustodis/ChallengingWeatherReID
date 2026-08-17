from ultralytics import YOLO
import os
import time

start = time.time()
# Load a model
# model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/train4/weights/best.pt")  # load a pretrained model (recommended for training)
model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/yolo11x.pt")  # load a pretrained model (recommended for training)
# model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/train5/weights/best.pt")  # load a pretrained model (recommended for training)

# Train the model with 2 GPUs


# results = model.predict(source='/home/stellacustodis/ChallengingWeatherReID/data/system_data_01', conf=0.5, iou=0.5,save_crop=True)
results = model.predict(source='/home/stellacustodis/ChallengingWeatherReID/result_data/1/restore_image', conf=0.5, iou=0.5,save_crop=True, classes = 0 , name = 'query', project = '/home/stellacustodis/ChallengingWeatherReID/result_data/1/', time = True)
# results = model.predict(source='/home/stellacustodis/Desktop/test.png', conf=0.5, iou=0.5, save_crop=False, save = True, show_labels = True, line_width = 1)
# import torch
# memory = torch.cuda.max_memory_allocated()
# print(memory)
print(time.time() - start)

# for image in list(os.listdir('/home/stellacustodis/ChallengingWeatherReID/result_data/1/')):
#     print(image)
#     results = model.predict(source=image, save=True)
