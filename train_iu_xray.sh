export CUDA_VISIBLE_DEVICES=0
python main_train.py \
--image_dir /mnt/Data/iu_xray/images/ \
--ann_path /mnt/Data/iu_xray/iu_xray.json \
--label_path /files/iu_xray/labels_14.pickle \
--dataset_name iu_xray \
--max_seq_length 60 \
--threshold 3 \
--batch_size 16 \
--epochs 30 \
--lr_ve 5e-4 \
--lr_ed 2e-4 \
--save_dir /mnt/iu_xray/ \
--step_size 50 \
--gamma 0.8 \
--seed 9223 \
--log_period 50 \
