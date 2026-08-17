import torch
import cv2
import os
import numpy as np

# Load the MiDaS model
model_type = "DPT_Large"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

if model_type in ["DPT_Large", "DPT_Hybrid"]:
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device).eval()  # Ensure the model is in evaluation mode

# Directories
folder_dir = './clear/'
depth_dir = './depth/'
os.makedirs(depth_dir, exist_ok=True)

# Process each image in each subfolder
for subfolder in sorted(os.listdir(folder_dir)):
    subfolder_path = os.path.join(folder_dir, subfolder)
    if not os.path.isdir(subfolder_path):
        continue  # Skip if not a directory

    # Prepare depth subfolder
    depth_subdir = os.path.join(depth_dir, subfolder)
    os.makedirs(depth_subdir, exist_ok=True)

    for image_name in sorted(os.listdir(subfolder_path)):
        image_path = os.path.join(subfolder_path, image_name)
        try:
            # Read and prepare image
            img = cv2.imread(image_path)
            if img is None:
                print(f"Could not read image {image_path}. Skipping.")
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            input_batch = transform(img_rgb).to(device)

            # Generate depth prediction
            with torch.no_grad():
                prediction = midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            
            # Normalize and scale depth map for visualization
            depth_map = prediction.cpu().numpy()
            depth_map = ((depth_map.max() - depth_map) / (depth_map.max() - depth_map.min())) * 255
            depth_map = depth_map.astype(np.uint8)

            # Save depth map with corresponding directory structure
            save_path = os.path.join(depth_subdir, image_name)
            cv2.imwrite(save_path, depth_map)
            print(f"Saved depth map to {save_path}")

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
