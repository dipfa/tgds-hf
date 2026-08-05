# Internal hospital validation

The following scripts outline how to run the internal hospital validation strategies. Further adapations can be made in the respective scripts.

## Single-hospital validation

Pre-train and fine-tune the models on single-hospital data.

Run the evaluation:

```bash
python3 src/odyssey/eval/predicition/validation/val_hosp_single.py
```

## Cross-hospital validation

Pre-train and fine-tune the models on internal hospital data, without held-out sites:

```bash
bash scripts/odyssey/validation/run_seq_val_hosp_cross.sh 
```

Run the evaluation:

```bash
python3 src/odyssey/eval/predicition/validation/val_hosp_cross.py
```
