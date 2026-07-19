export CUDA_VISIBLE_DEVICES=1
python main_train.py \
--image_dir /mnt/mimic_cxr/images \
--ann_path /mnt//Data/annotation.json \
--label_path /files/mimic_cxr/labels_14.pickle \
--dataset_name mimic_cxr \
--max_seq_length 100 \
--max_MeSH_length 10 \
--threshold 10 \
--batch_size 16 \
--epochs 40 \
--lr_ve 5e-5 \
--lr_ed 1e-4 \
--save_dir /mnt//mimic_cxr \
--step_size 3 \
--gamma 0.8 \
--seed 456789 \
--weight_ml_con_loss 0.5 \
--weight_clip_con_loss 0.5 \
--num_workers 3