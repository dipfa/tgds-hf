#!/bin/bash

# Define arrays for model types and datasets
project_dir="/workspace/data/ehrformer"
dataset="cdw"
trajectory="initial"
variants=("seq_bin10_dx3")
model_types=("cehr_bert" "cehr_xlnet" "cehr_modernbert" "ehr_llama" "ehr_mamba" "ehr_mamba2")
seq="EQ" # {EQ: pre-train=fine-tune set; FT, pre-train!=fine-tune set}
max_lengths=(128 256 512)
tasks=("instability_1year" "mortality_1year")
cfg_files=("tiny.yaml" "small.yaml" "medium.yaml")
output_dir="tmp_exp_ablation_context"

# Iterate over sequence variants
for variant in "${variants[@]}"; do
    # Iterate over task
    for task in "${tasks[@]}"; do
        # Iterate over context length
        for max_len in "${max_lengths[@]}"; do
            # Iterate over config file
            for cfg_file in "${cfg_files[@]}"; do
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
                        $is_decoder_flag
                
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
                        --test_output_dir test \
                        $is_decoder_flag
                done
            done
        done
    done
done
