from ultralytics import YOLO

# Load a model
model = YOLO("/home/stellacustodis/ChallengingWeatherReID/runs/detect/yolo11s.pt")  # load a pretrained model (recommended for training)

# Train the model with 2 GPUs
results = model.train(data="datasets/data.yaml", epochs=300, imgsz=640, device=[0])