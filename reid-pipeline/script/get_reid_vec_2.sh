#! /bin/sh

models_path="./models/"
cctv_num=4
for i in $(seq 1 $cctv_num)
do
    python "${models_path}LUPerson/fast-reid/demo/demo.py" \
        --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
        --input $(echo ./detect_data/${i}/*.jpg) --output "./gallery_vec/${i}/" 
done

python "${models_path}LUPerson/fast-reid/demo/demo.py" \
    --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
    --input $(echo ./detect_data/5/*.jpg) --output "./query_vec/" 