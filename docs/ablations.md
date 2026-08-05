# Ablation study

The following scripts outline the script calls for the ablation study. Further adapations can be made in the respective scripts.

## Ablation 1: Tokenization strategy

Run the experiment:

```bash
bash scripts/odyssey/experiments/run_seq_ablation_1_token.sh
```

Evaluate the experiment:

```bash
python3 src/odyssey/eval/predicition/ablations/eval_ablation_1_token.py 
```

## Ablation 2: Temporal encoding

Run the experiment:

```bash
bash sscripts/odyssey/experiments/run_seq_ablation_2_time.sh 
```

Evaluate the experiment:

```python
python3 src/odyssey/eval/predicition/ablations/eval_ablation_2_time.py 
```

## Ablation 3: Model configuration

Run the experiment:

```bash
bash scripts/odyssey/experiments/run_seq_ablation_3_context.sh 
```

Evaluate the experiment:

```bash
python3 src/odyssey/eval/predicition/ablations/eval_ablation_3_context.py 
```

## Ablation 4: Concept availability

Run the experiment:

```bash
bash scripts/odyssey/experiments/run_seq_ablation_4_concept.sh 
```

Evaluate the experiment:

```bash
python3 src/odyssey/eval/predicition/ablations/eval_ablation_4_concept.py 
```

## Ablation 5: Training data availability

Run the experiment:

```bash
bash scripts/odyssey/experiments/run_seq_ablation_5_train_ratio.sh 
```

Evaluate the experiment:

```bash
python3 src/odyssey/eval/predicition/ablations/eval_ablation_5_train_ratio.py 
```
