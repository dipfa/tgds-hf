#!/bin/bash

export PYTHONPATH="$PWD/src:$PYTHONPATH"

datasource="interim" # Source data is still interim for cdw
dataset="cdw"
traj="initial"
variant="tmp_seq_bin10_dx3"
max_lens=("128" "256" "512")
dx_level=3 # hierarchical diagnosis level
num_bins=10 # number of bins for continuous measurements
run_down_sample=true # If True, process downsampling of concepts
down_sfx="w1" # Suffix name of downsampled version attached to dataset name
w_lab=1
w_vit=1
w_med=1

echo "Running format_data.py ..."
python3 src/odyssey/data/cdw/format_data.py -datasource $datasource -dataset $dataset -traj $traj -variant $variant  \
        -dx_level $dx_level \
        -num_bins $num_bins

if [ "$run_down_sample" = true ]; then
    echo "Running downsample_concepts.py ..."
    python3 src/odyssey/data/cdw/downsample_concepts.py -datasource $datasource -dataset $dataset -traj $traj -variant $variant \
        -dx_level $dx_level \
        -down_sfx "${down_sfx}" \
        -use_agg \
        -w_vit "$w_vit" \
        -w_lab "$w_lab" \
        -w_med "$w_med"

    variant_adj="${variant}_${down_sfx}"
else
    variant_adj="${variant}"
fi

echo "Merge consecutive encounters ..."
python3 src/odyssey/data/cdw/merge_encounters.py -dataset $dataset -traj $traj -variant $variant_adj

# Process sequence for each max length
for max_len in "${max_lens[@]}"; do
    echo "Running generator.py data ..."
    python3 src/odyssey/data/seq/generator.py -dataset $dataset -traj $traj -variant $variant_adj -ml $max_len
done

echo "Get task labels ..."
if [ "$max_len" = "512" ]; then
    python3 src/odyssey/data/seq/labels/generate_task_labels.py -dataset $dataset -traj $traj -variant $variant_adj -ml $max_len
fi
