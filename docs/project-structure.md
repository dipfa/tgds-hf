# Project structure

The project structure is organized as follows:

    ├── docs                        # Documentation
    ├── scripts                     # Bash scripts
    │   ├── data                        # Run data pipeline from formatting EHR data to getting task labels
    │   ├── experiments                 # Run ablation study 
    │   ├── profiling                   # Run GPU inference study 
    │   └── validation                  # Run internal hospital validation study
    ├── src                         # Source code
    │   ├── odyssey                     # odyssey package
    │   │   ├── configs                 # Path and common parameter configurations (e.g., features, tasks)
    │   │   │   └── models                  # Model hyperparameter and training configurations
    │   │   ├── data                    # Data processing
    │   │   │   ├── cdw                     # CDW-specific preparation of EHR data
    │   │   │   └── seq                     # Convert EHR data into patient sequences
    │   │   │       ├── labels                  # Extract task-specific labels
    │   │   │       └── transform               # Transform sequences (e.g., concept ablation)
    │   │   ├── eda                     # Collect descriptive statistics (e.g., cohort, tasks or ablations)
    │   │   ├── eval                    # Evaluation scripts
    │   │   │   └── prediction          # Prediction performance comparison
    │   │   │       ├── ablations           # Comparison of ablation study
    │   │   │       └── validation          # Comparison of internal hospital validation settings
    │   │   │   └── profiling           # Profiling analysis (e.g., train time, GPU inference)
    │   │   ├── interp                  # Integrated and expected gradients interpretation
    │   │   ├── models                  # Model architectures and sequence embeddings
    │   │   └── profiling               # Profiling measurements
    │   ├── finetune.py             # Fine-tune script for model training
    │   └── pretrain.py             # Pretrain script for model training
    ├── Dockerfile                  # Dockerfile used in hospital environment
    ├── Dockerfile.example          # General Dockerfile
    ├── LICENSE.md                  # License file
    └── requirements.txt            # Required python libraries
