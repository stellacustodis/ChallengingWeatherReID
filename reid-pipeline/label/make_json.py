import pandas as pd

# Load the contents of the clear_label.ods file
ods_file_path = 'night_enhanced_label.ods'
ods_data = pd.read_excel(ods_file_path, engine='odf', sheet_name=None)

# Display sheet names and the first few rows of each sheet for inspection
sheet_previews = {sheet: df.head() for sheet, df in ods_data.items()}
sheet_previews

import json
# vid_num = 1
for vid_num in range(1,11):
    # Load detection_info.json
    if vid_num == 5:
        continue
    json_file_path = f'night_enhanced/{vid_num}/detection_info.json'
    with open(json_file_path, 'r') as file:
        detection_data = json.load(file)

    # Load the specific sheet from clear_label.ods
    clear_label_df = ods_data["Sheet1"]

    # Perform merging
    for entry in detection_data:
        image_id = entry["image"]
        matching_label = clear_label_df[
            (clear_label_df["image_num"] + '.jpg' == image_id) &
            (clear_label_df["vid_num"] == vid_num)
]
        print(matching_label)
        if not matching_label.empty:
            # Add class information to the detections
            detected_class = matching_label.iloc[0]["class"]
            for detection in entry.get("detections", []):
                detection["class"] = detected_class

    # Save the updated JSON to a new file
    output_json_path = f'night_enhanced/{vid_num}/updated_detection_info.json'
    with open(output_json_path, 'w') as file:
        json.dump(detection_data, file, indent=4)

    output_json_path
