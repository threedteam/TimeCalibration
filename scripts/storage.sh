data_path="dataset/input_data"
batch_size=1
seq_len=24
pre_len=24
d_model=2048
model_name="/data/hw/LLM/Qwen1.5-1.8B-Chat/"
divide="train"
prompt_type=1
num_workers=1

python store_emb.py \
    --data_path $data_path \
    --seq_len $seq_len \
    --pre_len $pre_len \
    --batch_size $batch_size \
    --d_model $d_model \
    --model_name $model_name \
    --divide $divide \
    --prompt_type $prompt_type \
    --num_workers $num_workers