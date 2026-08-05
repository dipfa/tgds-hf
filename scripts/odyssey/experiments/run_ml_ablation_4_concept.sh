#!/bin/bash

export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Define arrays for model types and datasets
project_dir="/workspace/data/ehrformer"
dataset="cdw"
trajectory="initial" # "recent"
variants=("seq_bin10_dx3") 
model_types=("XGB") # ("LR")
seq="EQ" # {EQ: pre-train=fine-tune set; FT, pre-train!=fine-tune set}
max_len=512
tasks=("instability_1year" "mortality_1year")
cfg_file="base.yaml" # model configurations
output_dir="tmp_exp_ablation_concept"
# ablations=("ex1" "ex2" "ex3" "ex4" "ex5") # single-concept augmentation
ablations=("ex1" "ex2" "ex6" "ex7") # incremental augmentation

# Iterate over sequence variants
for variant in "${variants[@]}"; do
    # Iterate over ablation
    for abl in "${ablations[@]}"; do
        # Iterate over model types
        for model_type in "${model_types[@]}"; do
            # Iterate over prediction task
            for task in "${tasks[@]}"; do
                # Trajectory dir
                traj_dir="${project_dir}/data/${dataset}/${trajectory}"

                # Data files
                pat_ids="${traj_dir}/patient_ids/dataset_${seq}_${task}.pkl"
                sequence="${traj_dir}/${variant}/parquet_files/patient_sequences/patient_sequences_${max_len}_${abl}.parquet"
                labels="${traj_dir}/annotations/labels.parquet"

                # Checkpoint directory
                checkpoint_dir="${project_dir}/${output_dir}/${dataset}/${trajectory}/${variant}/${task}/${model_type}" 

                # Experiment name
                exp_name="${seq}_${max_len}_cfg${cfg_file%.*}_${abl}"

                echo "> Train model <$model_type> on dataset <$dataset> using ablation <$abl> for prediction task <$task> ..."
                python3 src/odyssey/models/baseline/run_ml_model.py \
                    --model-type $model_type \
                    --exp-name "FT_${exp_name}" \
                    --config-file "./src/odyssey/configs/models/baseline/${cfg_file}" \
                    --data-dir "${traj_dir}/${variant}" \
                    --id-file $pat_ids \
                    --sequence-file $sequence \
                    --labels-file $labels \
                    --vocab-dir "vocab_${abl}" \
                    --max_len $max_len \
                    --val-size 0.1 \
                    --seed 42 \
                    --checkpoint-dir $checkpoint_dir \
                    --test-output-dir test \
                    --task $task
            done
        done
    done
done
