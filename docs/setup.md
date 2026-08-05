# Setup

To set up the repository, build the Docker image `Dockerfile` when working within the VGR hospital site. Otherwise, use `Dockerfile.example`. The Python version is 3.10.12.

## Configurations

The repository can be configured by modifying the following files.

### Paths

Adjust the root and project directories in [`src/odyssey/configs/config.py`](../src/odyssey/configs/config.py).

> [!NOTE]
> This repository assumes that the raw/interim EHR data are stored outside the project directory, allowing them to be shared across multiple projects. The converted EHR sequence will be stored within the project directory.

### Cohort and task definitions

Adjust the cohort, feature or prediction task parameters in [`src/odyssey/configs/params.yaml`](../src/odyssey/configs/params.yaml). For example, modifiy the study period, feature mapping or prediction task windows.

### Model hyperparameters

Modify the model configuration files in [`src/odyssey/configs/models`](../src/odyssey/configs/models), or add new configurations by following the existing templates.
