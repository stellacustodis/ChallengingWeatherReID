import os
import cv2
import numpy as np


def SynthesizeRainyImage(img,rain_noise,synthe_type="blend"):
    rain_noise3 = np.zeros_like((img))
    for i in range(3):
        rain_noise3[:,:,i] = rain_noise

    if synthe_type == "blend":
        rainy_image = 1 - (1 - rain_noise3) * (1 - img)
    elif synthe_type == "add" :
        rainy_image = np.clip(rain_noise3+img,0,1)
    elif synthe_type == "random":
        synthe_idx = np.random.randint(2)
        if synthe_idx == 0:
            rainy_image = 1 - (1 - rain_noise3) * (1 - img)
        else:
            rainy_image = np.clip(rain_noise3+img,0,1)

    return rainy_image
def apply_motion_blur(image, size, angle):
    k = np.zeros((size, size), dtype=np.float32)
    k[ (size-1)//2 : (size-1)//2+1 , :] = np.ones(size, dtype=np.float32)
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D( (size / 2 -0.5 , size / 2 -0.5 ) , angle, 1.0), (size, size) )  
    k = k * ( 2.0 / np.sum(k) )        
    return cv2.filter2D(image, -1, k) 

def CustomizedRain(img, motion_length=15, motion_angle=60, scale=1.2, range_min=0.65, range_max=0.9, uniform_noise_amount=1.2, gauss_radius=0.5):
    [h, w, c] = img.shape

    # Generate uniformaly distributed random numbers.
    # Adjust the noise amount and crop between 0 and 1.
    uniform_noise = (np.random.rand(h, w) - 0.5) * uniform_noise_amount + 0.5
    uniform_noise = np.clip(uniform_noise, 0, 1)
    rain_noise = uniform_noise

    # Apply Gaussian filter. 
    rain_noise = cv2.GaussianBlur(rain_noise, (5, 5), np.sqrt(gauss_radius))

    # The noise is scaled by threshold values.
    rain_noise = (rain_noise - range_min) *np.power((range_max - range_min),-1)
    rain_noise = np.clip(rain_noise, 0, 1)

    # Apply motion filter.
    rain_noise = apply_motion_blur(rain_noise, motion_length, motion_angle)

    # Adjust a internsity of rain noise.
    rain_noise = rain_noise * scale

    return rain_noise
def OutputRainNoise(image, rain_number):
    # 원하는 대로 설정
    if rain_number == 0:
        # Parameters
        motion_length = 10 + (np.random.randint(6) - np.random.randint(6)) # length (default: 15)
        motion_angle = 90 + 40 * (np.random.rand() - np.random.rand()) # angle
        range_min = 0.58 + 0.04 * (np.random.rand() - np.random.rand()) # default: (0.55 or 0.6)
        scale = 1.3 + 0.2 * (np.random.rand() - np.random.rand()) #intensity of rain noise (default: 1.2)
        range_max = 0.9 #default: 0.9
        uniform_noise_amount = 1.0 + (np.random.rand() - np.random.rand()) #rain noise amount (default: 1.2)
        gauss_radius = 0.5 + 0.2 * (np.random.rand() - np.random.rand()) #radius (default: 0.5)

        # Implementation
        rain_noise = CustomizedRain(image, motion_length, motion_angle, scale, range_min, range_max, uniform_noise_amount, gauss_radius)
    
    # 비
    elif rain_number == 1:
        rain_number = np.random.randint(14)+1
        # Parameters
        motion_length = 25 # length (default: 15)
        motion_angle = 60 + 10 * (np.floor((rain_number + 1)/2) - 1) # funtion of rain_number
        range_min = 0.50 + 0.05 * np.power(-1, rain_number) # function of rain_numnber
        range_min = 0.45
        scale = 0.6 # intensity of rain noise (default: 1.2)
        range_max = 0.9 # default: 0.8
        uniform_noise_amount = 1.0 # rain noise amount(default: 1.5)
        gauss_radius = 0.7 # radius(default: 0.5)

        # Implementation
        rain_noise = CustomizedRain(image, motion_length, motion_angle, scale, range_min, range_max, uniform_noise_amount, gauss_radius)

    # 눈
    elif rain_number == -1:
        rain_number = np.random.randint(14)+1
        # Parameters
        motion_length = 7 # length (default: 15)
        motion_angle = 60 + 10 * (np.floor((rain_number + 1)/2) - 1) # funtion of rain_number
        # range_min = 0.65 + 0.05 * np.power(-1, rain_number) # function of rain_numnber
        range_min = 0.55
        scale = 0.6 # intensity of rain noise (default: 1.2)
        range_max = 0.9 # default: 0.8
        uniform_noise_amount = 1.0 # rain noise amount(default: 1.5)
        gauss_radius = 0.5 # radius(default: 0.5)

        # Implementation
        rain_noise = CustomizedRain(image, motion_length, motion_angle, scale, range_min, range_max, uniform_noise_amount, gauss_radius)
    
    return rain_noise
####################################################################################################
# img_dir = './Sample/dataset/new_lowlight_snow_before'
# img_dir = './lowlight_data_03'
mother_dir = './night'
rain_dir = './night_snow_2'
rain_number = -1  # Set rain_number based on the desired rain effect

# Loop through each subfolder in the 'clear' directory
for subfolder in sorted(os.listdir(mother_dir)):
    img_dir = os.path.join(mother_dir, subfolder)
    if not os.path.isdir(img_dir):
        continue  # Skip if not a directory

    # Create corresponding subfolder in 'rain' directory
    result_subdir = os.path.join(rain_dir, subfolder)
    os.makedirs(result_subdir, exist_ok=True)

    # Process each image in the current subfolder
    img_file_names = sorted(os.listdir(img_dir))
    for idx, img_tmp in enumerate(img_file_names):
        img_path = os.path.join(img_dir, img_tmp)
        img = cv2.imread(img_path)

        # Generate synthetic rain noise and apply it to the image
        rain_noise = OutputRainNoise(img, rain_number)
        syn_img = SynthesizeRainyImage(img / 255, rain_noise, synthe_type="random")
        rainy_image = (syn_img * 255).astype(np.uint8)

        # Save the rainy image in the corresponding 'rain' subfolder
        result_path = os.path.join(result_subdir, img_tmp)
        print(f"Saving {result_path}")
        cv2.imwrite(result_path, rainy_image)