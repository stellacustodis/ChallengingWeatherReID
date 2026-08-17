#! /bin/sh

models_path="./models/"
cctv_num=4
for i in $(seq 1 $cctv_num)
do
    python "${models_path}LUPerson/fast-reid/demo/rank_1.py" \
        --gallery_dir gallery_vec/${i}/ \
        --query_dir query_vec/ \
        --save_dir reid_result/${i}/ \
        --input_image_dir result_data/${i}/restore_image
done

