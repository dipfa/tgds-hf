# Data pipeline

Run the following script to convert EHR data (CDW) from VGR into sequences and to get task labels:

```bash
bash scripts/odyssey/data/run_data_pipeline_cdw.sh
```

However, as the underlying EHR data of this work cannot be shared, we provide a synthetic EHR pipeline which converts EHR data into sequences.

> [!CAUTION]
> The synthetic generation pipeline is intendend for reproducability, showcasing EHR and sequence structure. The synthetic data does not claim any clinical realisim.

Run the following data pipeline to generate synthetic EHR sequences:

```bash
bash scripts/odyssey/data/run_data_pipeline_synthetic.sh
```

The minimal data processing workflow is as follows:

```text
Generate synthetic data (sorted event rows)
    ↓  src/odyssey/data/cdw/generate_synthetic_data.py
Format synthetic data (sorted event lists)
    ↓  src/odyssey/data/cdw/format_data.py
[OPTIONAL] Downsample concepts via aggregation
    ↓  src/odyssey/data/cdw/downsample_concepts.py
Merge overlapping encounters
    ↓  src/odyssey/data/cdw/merge_encounters.py 
Convert event lists into patient sequences
    ↓  src/odyssey/data/seq/generator.py 
[OPTIONAL] Truncate the patient history of the sequence
    ↓  src/odyssey/data/seq/transform/truncate_patient_history.py
[OPTIONAL] Modifiy the clinical concepts in the sequence
    ↓  src/odyssey/data/seq/transform/ablate_concepts.py 
Generate labels for clinical prediction tasks
    src/odyssey/data/seq/labels/generate_task_labels.py 
```
