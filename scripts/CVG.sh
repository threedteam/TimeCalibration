data_path="./dataset/input_data"
CHANNEL=64
NUM_NODES=1
SEQ_LEN=24
PRE_LEN=24
BATCH_SIZE=15
NUM_WORKERS=1
DROPOUT_N=0.1
D_LLM=2048
E_LAYER=2
D_LAYER=2
HEAD=8
PROMPT_TYPE=1
SELESTR=2

python CVG.py \
    --seed $SEED \
    --data_path $data_path \
    --channel $CHANNEL \
    --num_nodes $NUM_NODES \
    --seq_len $SEQ_LEN \
    --pre_len $PRE_LEN \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --dropout_n $DROPOUT_N \
    --d_llm $D_LLM \    
    --e_layer $E_LAYER \
    --d_layer $D_LAYER \
    --head $HEAD \
    --prompt_type $PROMPT_TYPE \
    --seleStr $SELESTR \
    --save_path $SAVE_PATH

