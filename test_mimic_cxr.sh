export CUDA_VISIBLE_DEVICES=1
python main_test.py \
--image_dir /mnt/mimic_cxr/images \
--ann_path /mnt/Data/annotationl.json \
--dataset_name mimic_cxr \
--max_seq_length 100 \
--max_MeSH_length 10 \
--threshold 10 \
--batch_size 16 \
--epochs 30 \
--save_dir results/mimic_cxr \
--step_size 1 \
--gamma 0.8 \
--seed 456789 \
--beam_size 3
