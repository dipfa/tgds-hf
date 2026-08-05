#!/bin/bash

# [OPTIONAL] data processing steps are commented

export PYTHONPATH="$PWD/src:$PYTHONPATH"

datasource="interim" # Source data is still interim for cdw
dataset="synthetic"
traj="initial"
variant="tmp_seq_bin10_dx3"
max_len=512

echo "Run generate_synthetic_data.py ..."
python3 src/odyssey/data/cdw/generate_synthetic_data.py -datasource $datasource

 # NB: We have now generated a synthetic source.
echo "Run format_data.py ..."
python3 src/odyssey/data/cdw/format_data.py -datasource $dataset -dataset $dataset -traj $traj -variant $variant

# [OPTIONAL]
#echo "Run downsample_concepts.py ..."
#python3 src/odyssey/data/cdw/downsample_concepts.py -datasource $dataset -dataset $dataset -traj $traj -variant $variant -down_sfx "w1" -use_agg -cpus 2

echo "Run merge_encounters.py ..."
python3 src/odyssey/data/cdw/merge_encounters.py -dataset $dataset -traj $traj -variant $variant -ml $max_len -cpus 2

echo "Run generator.py ..."
python3 src/odyssey/data/seq/generator.py -dataset $dataset -traj $traj -variant $variant -ml $max_len -cpus 2

# [OPTIONAL]
#echo "Run truncate_patient_history.py ..."
#python3 src/odyssey/data/seq/transform/truncate_patient_history.py -dataset $dataset -traj $traj -variant $variant -ml $max_len -cpus 2

# [OPTIONAL]
#echo "Run ablate_concepts.py ..."
#python3 src/odyssey/data/seq/transform/ablate_concepts.py -dataset $dataset -traj $traj -variant $variant -ml $max_len -extract -cpus 2

echo "Run generate_task_labels.py ..."
python3 src/odyssey/data/seq/labels/generate_task_labels.py -dataset $dataset -traj $traj -variant $variant -ml $max_len -cpus 2
