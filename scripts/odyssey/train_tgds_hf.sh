#!/bin/bash

# Configuration
project_dir="/workspace/data/ehrformer"
dataset="cdw"
trajectory="initial" # Initial heart failure diagnosis in-hospital
variant="seq_bin10_dx3" # Vocabulary: V_{b=10,dx=3}
model_type="ehr_llama" # Architecture/Backbone: Llama
max_len=512 # Context length: C=512
cfg_file="medium.yaml" # Model size: S=Medium
seq="EQ"
task="mortality_1year" # instability_1year
output_dir="tgds_hf"

# Trajectory dir
traj_dir="${project_dir}/data/${dataset}/${trajectory}"

# Data files
pat_ids="${traj_dir}/patient_ids/dataset_${seq}_${task}.pkl"
sequence="${traj_dir}/${variant}/parquet_files/patient_sequences/patient_sequences_${max_len}.parquet"
labels="${traj_dir}/annotations/labels.parquet"

# Checkpoint directory
checkpoint_dir="${project_dir}/${output_dir}/${dataset}/${trajectory}/${variant}/${task}/${model_type}"

# Experiment name
exp_name="${seq}_${max_len}_cfg${cfg_file%.*}"

# Run the pretrain and funetune commands with the current model and dataset
echo "> Pretrain model <$model_type> on dataset <$dataset> using cfg <$cfg_file> for prediction task <$task> ..."
python3 src/pretrain.py \
    --model-type $model_type \
    --exp-name "PT_${exp_name}" \
    --config-file "./src/odyssey/configs/models/${model_type}/${cfg_file}" \
    --data-dir "${traj_dir}/${variant}" \
    --id-file $pat_ids \
    --sequence-file $sequence \
    --labels-file $labels \
    --vocab-dir vocab \
    --max-len $max_len \
    --val-size 0.1 \
    --seed 42 \
    --checkpoint-dir $checkpoint_dir \
    --tasks $task \

echo "> Finetune model <$model_type> on dataset <$dataset> using cfg <$cfg_file> and chunk <$idx_chunk> for prediction task <$task> ..."
python3 src/finetune.py \
    --model-type $model_type \
    --is-multi-model False \
    --exp-name "FT_${exp_name}" \
    --pretrained-path "${checkpoint_dir}/PT_${exp_name}/best.ckpt" \
    --label-name "label_$task" \
    --config-file "./src/odyssey/configs/models/${model_type}/${cfg_file}" \
    --data-dir "${traj_dir}/${variant}" \
    --id-file $pat_ids \
    --sequence-file $sequence \
    --labels-file $labels \
    --vocab-dir vocab \
    --max-len $max_len \
    --val-size 0.1 \
    --seed 42 \
    --valid_scheme few_shot \
    --num_finetune_patients all \
    --problem_type single_label_classification \
    --num_labels 2 \
    --checkpoint-dir $checkpoint_dir \
    --tasks $task \
    --test_output_dir test
