# import cv2
# import os

# # Set the directory containing the video files
# video_dir = '/home/stellacustodis/ChallengingWeatherReID/data/real/clear_detail'

# # Loop through all files in the video directory
# for video_file in os.listdir(video_dir):
#     # Skip if it's not a video file (you can add more checks if needed)
#     if not video_file.endswith('.mp4'):
#         continue
    
#     # Define the input path and output directory for frames
#     video_path = os.path.join(video_dir, video_file)
#     output_dir = os.path.join(video_dir, os.path.splitext(video_file)[0])  # Remove file extension for output dir
#     # output_dir = '/home/stellacustodis/ChallengingWeatherReID/data/real/clear_detail/'
#     os.makedirs(output_dir, exist_ok=True)

#     # Open the video file
#     cap = cv2.VideoCapture(video_path)

#     # Check if video opened successfully
#     if not cap.isOpened():
#         print(f"Error: Could not open video {video_file}.")
#         continue

#     # Get the frames per second (fps) of the video
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     frame_interval = int(fps * 30)  # Save one frame every second (adjust if needed)

#     frame_count = 0
#     saved_count = 0
#     while True:
#         # Read a frame from the video
#         ret, frame = cap.read()
        
#         # If the frame is not retrieved (end of video), break the loop
#         if not ret:
#             break
        
#         # Save only every `frame_interval` frame
#         if frame_count % frame_interval == 0:
#             frame_filename = os.path.join(output_dir, f'{saved_count:04d}.jpg')
#             cv2.imwrite(frame_filename, frame)
#             print(f'Saved {frame_filename}')
#             saved_count += 1

#         frame_count += 1

#     # Release the video capture object for the current video
#     cap.release()
#     print(f"Selected frames saved for {video_file}.")

# print("Processing of all videos completed.")
import cv2
import os

# Set the directory containing the video files
video_dir = '/home/stellacustodis/ChallengingWeatherReID/data/real/night_detail'

# Loop through all files in the video directory
for video_file in os.listdir(video_dir):
    # Skip if it's not a video file (you can add more checks if needed)
    if not video_file.endswith('.mp4'):
        continue
    
    # Define the input path and output directory for frames
    video_path = os.path.join(video_dir, video_file)
    output_dir = os.path.join(video_dir, os.path.splitext(video_file)[0])  # Remove file extension for output dir
    os.makedirs(output_dir, exist_ok=True)

    # Open the video file
    cap = cv2.VideoCapture(video_path)

    # Check if video opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open video {video_file}.")
        continue

    # Get the frames per second (fps) of the video
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print(f"Error: Could not retrieve FPS for {video_file}.")
        continue

    frame_interval = max(int(fps / 30), 1)  # Calculate interval to achieve 30 frames per second
    print(f"Processing {video_file}: FPS={fps}, Interval={frame_interval}")

    frame_count = 0
    saved_count = 0
    while True:
        # Read a frame from the video
        ret, frame = cap.read()
        
        # If the frame is not retrieved (end of video), break the loop
        if not ret:
            break
        
        # Save only every `frame_interval` frame
        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_dir, f'{saved_count:04d}.jpg')
            cv2.imwrite(frame_filename, frame)
            print(f'Saved {frame_filename}')
            saved_count += 1

        frame_count += 1

    # Release the video capture object for the current video
    cap.release()
    print(f"Selected frames saved for {video_file}.")

print("Processing of all videos completed.")
