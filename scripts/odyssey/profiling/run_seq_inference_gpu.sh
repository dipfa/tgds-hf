#!/bin/bash

export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Define arrays for model types and datasets
project_dir="/workspace/data/ehrformer"
weight_dir="tmp_model_weights_context" # NB: reuse trained model weights
dataset="cdw"
trajectory="initial"
variants=("seq_bin10_dx3")
tasks=("mortality_1year")
model_types=("cehr_bert" "cehr_xlnet" "cehr_modernbert" "ehr_llama" "ehr_mamba" "ehr_mamba2")
max_lengths=(128 256 512)
cfg_files=("tiny.yaml" "small.yaml" "medium.yaml") # model configuration
modes=("PT" "FT")

# Iterate over datasets
for variant in "${variants[@]}"; do
    # Iterate over task
    for task in "${tasks[@]}"; do
        # Iterate over model type
        for model_type in "${model_types[@]}"; do
            # Iterate over configs
            for cfg_file in "${cfg_files[@]}"; do
                # Iterate over max length
                for max_len in "${max_lengths[@]}"; do
                    # Iterate over mode
                    for mode in "${modes[@]}"; do
                
                    echo "> GPU inference model <$model_type> in mode <$mode> on dataset <$dataset> using cfg <$cfg_file>/max_len <$max_len> for prediction task <$task> ..."
                    
                    python3 src/odyssey/profiling/measure_inference_gpu.py \
                        --weight_dir $weight_dir \
                        --dataset $dataset \
                        --trajectory $trajectory \
                        --variant $variant \
                        --cfg $cfg_file \
                        --max_len $max_len \
                        --model_type $model_type \
                        --task $task \
                        --mode $mode
                    done
                done
            done
        done
    done
done
