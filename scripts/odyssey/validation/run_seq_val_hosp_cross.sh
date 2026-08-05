#!/bin/bash

# Define arrays for model types and datasets
project_dir="/workspace/data/ehrformer"
weight_dir="tmp_val_hosp_cross" # NB: reuse trained model weights
dataset="cdw"
trajectory="initial" # "recent"
variants=("seq_bin10_dx3") 
model_types=("cehr_bert" "cehr_xlnet" "cehr_modernbert" "ehr_llama" "ehr_mamba" "ehr_mamba2")
seq="EQ" # {EQ: pre-train=fine-tune set; FT, pre-train!=fine-tune set}
max_len=512
tasks=("instability_1year" "mortality_1year")
cfg_file="medium.yaml" # model configuration
model_weight="best.ckpt"
test_cohorts=("cross_ex_1" "cross_ex_2")

# Iterate over sequence variants
for variant in "${variants[@]}"; do
    # Iterate over test cohort
    for test_cohort in "${test_cohorts[@]}"; do
        # Iterate over task
        for task in "${tasks[@]}"; do
            # Iterate over model types
            for model_type in "${model_types[@]}"; do
                # Check decoder
                if [[ "$model_type" == "ehr_mamba" || "$model_type" == "ehr_mamba2" ]]; then
                    is_decoder_flag="--is-decoder True"
                else
                    is_decoder_flag=""
                fi

                # Trajectory dir
                traj_dir="${project_dir}/data/${dataset}/${trajectory}"

                # Data files
                pat_ids="${traj_dir}/patient_ids/dataset_${seq}_${task}_${test_cohort}.pkl"
                sequence="${traj_dir}/${variant}/parquet_files/patient_sequences/patient_sequences_${max_len}.parquet"
                labels="${traj_dir}/annotations/labels.parquet"

                # Checkpoint directory
                checkpoint_dir="${project_dir}/${weight_dir}/${dataset}/${trajectory}/${variant}/${task}/${model_type}"
    
                # Experiment name
                exp_name="${seq}_${max_len}_cfg${cfg_file%.*}"
            
                echo "> Test model <$model_type> on dataset <$dataset> using cfg <$cfg_file> for prediction task <$task> ..."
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
                    --test_output_dir "test_${test_cohort}" \
                    --test_mode \
                    --model_weight $model_weight \
                    $is_decoder_flag
            done
        done
    done
done
