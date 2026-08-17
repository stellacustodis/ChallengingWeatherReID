#!/bin/sh
# 
directories=("input_data" "detect_data" "gallery_vec" "query_vec" "reid_result" "result_data" "class_data")
# directories=("detect_data" "gallery_vec" "query_vec" "reid_result" "result_data" "class_data")

for dir in "${directories[@]}"; do
    if [ -d "$dir" ]; then
        echo "Clearing contents of $dir"
        rm -rf "${dir:?}/"*
    else
        echo "Directory $dir does not exist."
    fi
done

for i in $(seq 1 5); do
    mkdir input_data/${i}
done



echo "All specified directories have been cleared."
