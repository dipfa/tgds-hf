# Profiling study

The following scripts outline the profiling study. Further adapations can be made in the respective scripts.

## Training time

Analyze the train time, assuming that models were already trained:

```bash
python3 src/odyssey/eval/profiling/analyze_train_time.py
```

## Infernce

Measure the inference:

```bash
bash scripts/odyssey/profiling/run_seq_inference_gpu.sh 
```

Analyze the inference:

```bash
python3 src/odyssey/eval/profiling/analyze_inference.py
```
