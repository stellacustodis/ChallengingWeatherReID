#! /bin/sh

# WEATHER_CONDITION---------------------------------------------------------
# RSBHL
# 00000 : 맑음  

# 00001 : 야간
# 00010 : 안개
# 00100 : 떨림
# 01000 : 눈
# 10000 : 비

# 00101 : 야간에 떨림
# 01001 : 야간에 눈
# 10001 : 야간에 비
# 01010 : 안개와 떨림
# 10100 : 안개와 눈
# 11000 : 안개와 비
# 01100 : 떨림과 눈
# 10100 : 떨림과 비

# 01101 : 야간에 떨림과 눈
# 10101 : 야간에 떨림과 비
# 01110 : 안개와 떨림과 눈
# 10110 : 안개와 떨림과 비

# VARAIBLES INITIALIZE-----------------------------------------------------

# 폴더 이름은 input_data/cctv_num/video/20240913_161322.mp4 여기서 팀원이 이미지를 잘라서
# input_data/cctv_num/image/ 에 프레임단위로 저장해놓을것 -> 20240913_161322_00001.jpg 
# input_data/cctv_num/image/10000_20240913_161322_00001.jpg -> resnet 거치면 이름 바꾸고
# input_data/cctv_num/image/scaled/10000_20240913_161322_00001_1.jpg -> c2pnet, lmqformer, mprnet 거치면 여기서 먼저 4등분짜리 저장되게하고
# result_data/cctv_num/restore_image/10000_20240913_161322_00001.jpg -> 깨끗한 결과 이미지 저장. 만약 날씨가 맑음이라면 자동으로 여기에 copy
# result_data/cctv_num/person_image/10000_20240913_161322_00001_1.jpg -> 사람 검출 결과 이미지 저장.


cctv_num=1 # Total 9 CCTVs -> used for naming image folder
initial_image_path="./input_data/"
output_path="./result_data/"
weight_path="./pretrained/"
models_path="./models/"
models_name=('ResNet' 'C2PNet' 'LMQFormer' 'LUPerson' 'MPRNet' 'Retinexformer')

function deblurring() {
    python "${models_path}MPRNet/custom_test.py" --input_dir "$1" --result_dir "$2" --task "Deblurring"
}
function deraining() {
    python "${models_path}MPRNet/custom_test.py" --input_dir "$1" --result_dir "$2" --task "Deraining"
}
function lighting() {
    python "${models_path}Retinexformer/Enhancement/custom_test.py" --input_dir "$1" --output_dir "$2"
}
function desnowing() {
    python "${models_path}LMQFormer/custom_test.py" --input_dir "$1" --result_dir "$2"
}
function dehazing() {
    python "${models_path}C2PNet/custom_test.py" --haze_dir "$1" --save_dir "$2"
}

function reid() {
    python "${models_path}LUPerson/custom_test.py" --input_dir "$1" --result_dir "$2" --weights "$3"
}

function resnet() {
    python "${models_path}ResNet/custom_test.py" --input_dir "$1" --result_dir "$2"
}

for i in $(seq 1 $cctv_num)
do
    python "${models_path}ResNet/custom_test.py" --input_dir "${initial_image_path}${i}" --result_dir "${initial_image_path}${i}/image/" \
    --weights "${weight_path}weather_Resnet/resnet_18_1280_new2.pth"
done
echo "Weather Classification Done"
# Restoration----------------------------------------------------------------
# input_data/cctv_num/image/00001 ... 00010 ... 10000 ... 10101 ... 10110/original/20240913_161322_00001.jpg

for i in $(seq 1 $cctv_num)
do
    mkdir -p "${output_path}${i}/restore_image/"
    for folder in ${initial_image_path}${i}/*
    do
        if [ -d "$folder" ]; then
            folder_name=$(basename "$folder")

            if [ "$folder_name" = "00000" ]; then
                mkdir -p "${output_path}${i}/restore_image/"
                cp -r "$folder"/* "${output_path}${i}/restore_image/"
                echo "sunny Done"
                echo ""

            elif [ "$folder_name" = "00001" ]; then
                lighting "$folder" "${output_path}${i}/restore_image/"
                echo "night Done"
                echo ""

            elif [ "$folder_name" = "00010" ]; then
                dehazing "$folder" "${output_path}${i}/restore_image/"
                rm -f "${output_path}${i}/restore_image/rescaled/"*
                echo "haze Done"
                echo ""

            elif [ "$folder_name" = "01000" ]; then
                desnowing "$folder/" "${output_path}${i}/restore_image/"
                rm -r "${output_path}${i}/restore_image/rescaled/"*
                echo "snow Done"
                echo ""

            elif [ "$folder_name" = "10000" ]; then
                deraining "$folder/" "${output_path}${i}/restore_image/"
                rm -r "${output_path}${i}/restore_image/rescaled/"*
                echo "rain Done"
                echo ""

            elif [ "$folder_name" = "10001" ]; then
                lighting "$folder" "$folder"
                deraining "$folder/" "${output_path}${i}/restore_image/"
                rm -r "${output_path}${i}/restore_image/rescaled/"*
                echo "rain lighting Done"
                echo ""

            elif [ "$folder_name" = "01001" ]; then
                lighting "$folder" "$folder"
                desnowing "$folder/" "${output_path}${i}/restore_image/"
                rm -r "${output_path}${i}/restore_image/rescaled/"*
                echo "snow lighting Done"
                echo ""    
            fi
        fi
    done
done

echo "Processing Done"


 
# for i in $(seq 1 $cctv_num)
# do 
#     python "${models_path}yolo_custom_test.py" --input_dir "${output_path}${i}/restore_image/" \
#     --result_dir "${output_path}${i}"
# done # 아직 작성중...
# # # Person Re-Identification---------------------------------------------------


# for i in $(seq 1 $cctv_num)
# do
#     python "${models_path}LUPerson/fast-reid/demo/demo.py" \
#         --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
#         --input $(echo ./result_data/1/query/person/*.jpg) --output "./"
# done



# for i in $(seq 1 $cctv_num)
# do 

#     python "${models_path}LUPerson/fast-reid/tools/train_net.py" --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
#         --eval-only --query-only "0" "MODEL.WEIGHTS" "${weight_path}LUPerson/junoh_exp_weight/model_final.pth"  \
#         "OUTPUT_DIR" "./result_path/reid_image/" "DATASETS.ROOT" "${output_path}"
# done
# for i in $(seq 1 $cctv_num)
# do 

#     python "${models_path}LUPerson/fast-reid/tools/train_net.py" --config-file "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" \
#         --eval-only --query-only "1" "MODEL.WEIGHTS" "${weight_path}LUPerson/junoh_exp_weight/model_final.pth"  \
#         "OUTPUT_DIR" "./result_path/reid_image/" "DATASETS.ROOT" "${output_path}"
# done

# for i in $(seq 1 $cctv_num)
# do 

#     python "${models_path}LUPerson/fast-reid/tools/rank.py" --config-file \
#         "${models_path}LUPerson/fast-reid/configs/Market1501/bagtricks_R101-ibn.yml" "DATASETS.ROOT" "./result_data/${i}" 
# done

# echo "Person Re-Identification Done"

