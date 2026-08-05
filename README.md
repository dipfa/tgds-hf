# Trajectory-guided discharge stratification for heart failure using short-context electronic health record sequence modeling

Trajectory-guided discharge stratification for heart failure (**TGDS-HF**) is an eltronic health record (EHR) based sequence modeling framework for one-year predicition of clinical instability (readmission) and mortality following the initial HF diagnosis in-hospital.

**TGDS-HF** provides a unified formulation of end-to-end patient trajectories from routinely collected EHR data in-hospital, integrating category-level concept tokenization, receny-aware temporal representation through short-context ($\leq$ 512 tokens), and autoregressive sequence modeling with a Llama backbone (34.4 M parameters).

> [!CAUTION]
> The EHR data used in this work contain sensitive patient information and cannot be shared. Consequently, model weights trained on these data are also not publicly released. All source code, data processing pipelines, training scripts, and evaluation pipelines are provided in this repository.

## Documentation

### Setup and structure

- [Setup](docs/setup.md)
- [Project structure](docs/project-structure.md)

### Data

- [Data pipeline](docs/data-pipeline.md)
- [Descriptive statistics](docs/descriptive-stats.md)

### Experiments

- [Ablation study](docs/ablations.md)
- [Internal hospital validation](docs/hospital-validation.md)
- [Profiling study](docs/profiling.md)

To run any Python script, set the Python path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

## Running TGDS-HF

To pre-train and fine-tune **TGDS-HF**, run:

```bash
bash scripts/odyssey/train_tgds_hf.sh
```

To run **TGDS-HF** in test-mode using a trained model weight, run:

```bash
bash scripts/odyssey/test_tgds_hf.sh
```

## Citation

If you use this code in your research, please cite our work:

```bibtex
@misc{dippel2026trajectory,
      title={Trajectory-guided discharge stratification for heart failure using short-context electronic health record sequence modeling}, 
      author={Falk Dippel and Yinan Yu and Annika Rosengren and Martin Lindgren and Christina E. Lundberg and Erik Aerts and Martin Adiels and Helen Sjöland},
      year={2026},
      eprint={2511.16839},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.16839}, 
}
```

## Acknowledgements

This repository adapts source code from [`odyssey`](https://github.com/VectorInstitute/odyssey) (commit `c4c53a2`). If you use this work, please also cite their work as described in its repository.

## License

This repository is licensed under Apache License Version 2.0, upstreaming the license of the `odyssey` repository.
