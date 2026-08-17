#! /bin/sh

models_path="./models/"
cctv_num=4
for i in $(seq 1 $cctv_num)
do
    python "${models_path}LUPerson/fast-reid/demo/rank_2.py" \
        --gallery_dir gallery_vec/${i}/ \
        --query_dir query_vec/ \
        --save_dir reid_result/${i}/ \
        --input_image_dir detect_data/${i}/
done

# python "${models_path}LUPerson/fast-reid/demo/demo.py" \
#     --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
#     --input $(echo ./detect_data/5/restore_image/*.jpg) --output "./query_vec/" 