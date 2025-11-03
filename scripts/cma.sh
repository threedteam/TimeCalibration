SEED=2024
data_path="./dataset/input_data"
CHANNEL=64
NUM_NODES=1
SEQ_LEN=24
PRE_LEN=24
BATCH_SIZE=15
NUM_WORKERS=1
LEARNING_RATE=0.0001
DROPOUT_N=0.1
D_LLM=2048
E_LAYER=2
D_LAYER=2
HEAD=8
WEIGHT_DECAY=0.001
EPOCHS=30
ES_PATIENCE=10
PROMPT_TYPE=1
SAVE_PATH="./checkpoints"


# 运行Python脚本
python run_cma.py \
    --seed $SEED \
    --data_path $data_path \
    --channel $CHANNEL \
    --num_nodes $NUM_NODES \
    --seq_len $SEQ_LEN \
    --pre_len $PRE_LEN \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --learning_rate $LEARNING_RATE \
    --dropout_n $DROPOUT_N \
    --d_llm $D_LLM \
    --e_layer $E_LAYER \
    --d_layer $D_LAYER \
    --head $HEAD \
    --weight_decay $WEIGHT_DECAY \
    --epochs $EPOCHS \
    --es_patience $ES_PATIENCE \
    --prompt_type $PROMPT_TYPE \
    --save_path $SAVE_PATH