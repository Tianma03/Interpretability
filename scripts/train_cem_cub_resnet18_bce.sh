cd /home/hanzishuo/hutianma/Interpretability

CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data-dir /home/hanzishuo/hutianma/datasets/class_attr_data_10 \
  --image-dir /home/hanzishuo/hutianma/datasets/CUB_200_2011/images \
  --log-dir runs/cem_resnet18_clean_lr0.1_wd0.000004_lambda5_mean_bs256_img299_unweighted_seed2_emb16_int025 \
  --model cem \
  --backbone resnet18 \
  --pretrained \
  --seed 2 \
  --epochs 1000 \
  --early-stopping-patience 50 \
  --early-stopping-monitor loss \
  --batch-size 256 \
  --image-size 299 \
  --optimizer sgd \
  --lr 0.1 \
  --weight-decay 0.000004 \
  --attr-loss-weight 5 \
  --concept-reduction mean \
  --weighted-loss none \
  --no-normalize-loss \
  --normalization imagenet \
  --ckpt 0 \
  --num-workers 8 \
  --device cuda:0
