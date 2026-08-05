# Descriptive statistics

The following scripts collect descriptive statistics of the cohort or patient sequences. Further adapations can be made in the respective scripts.

Get descriptive statistics of the cohort and the prevalence of each prediction task:

```bash
python3 src/odyssey/eda/stats_cohort_tasks.py
```

Get concept-specific vocabulary sizes:

```bash
python3 src/odyssey/eda/stats_vocab.py 
```

Get descriptive statistics of ablations of the patient sequence:

```bash
python3 src/odyssey/eda/stats_ablations.py  
```
