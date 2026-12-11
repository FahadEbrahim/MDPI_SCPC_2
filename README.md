# Source Code Plagiarism Classification with Pre-Trained Models and Adapters

Fahad Ebrahim and Mike Joy. [Applied Sciences paper](https://doi.org/10.3390/app16147156) · [Original SCPC repository](https://github.com/FahadEbrahim/SCPC/tree/135afa02e7784da53f57dfdaf17e71ae0b4de28f)

## Fine-tune locally

Use Python 3.12 and install the pinned training stack in a virtual environment. The train, validation, and test CSVs are bundled in `dataset/`. Use `--dataset-root PATH` to select another copy. [Dataset sources and layout](dataset/README.md)

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scpc_data.py --dataset irplag
python run.py --dataset irplag --model codeberta --method fft \
  --learning-rate 1e-5 --fold 1 --smoke --device cpu --max-length 32 --batch-size 2 \
  --output results/smoke
```

Omit `--fold` for the original single split. For five-fold evaluation, run each fold with a separate output path and remove the smoke flags. The runner selects checkpoints by F1 on validation data held out from the outer training fold. Use `--validation-only` to compare learning rates before test evaluation. The paper uses 1e-5, 2e-5, 3e-5 and 5e-5 for full fine-tuning and 1e-4, 2e-4, 3e-4 and 5e-4 for adapters. Add `--offline` to use cached weights.

```sh
for fold in 1 2 3 4 5; do
  python run.py --dataset irplag --model codeberta --method fft \
    --learning-rate 1e-5 --fold "$fold" --output "results/irplag-fold-$fold"
done
python -m tools.summarize --runs results --output results/irplag-summary.csv
```

The runner supports full fine-tuning and Houlsby, Pfeiffer and LoRA adapters. See `python run.py --help` for model, preprocessing and token-limit choices. [Dataset and experiment inputs](dataset/README.md)

## JPlag and Dolos baselines

The baseline command reads the bundled CSVs. Use Java 21 with JPlag 6.2.0 and Node 20 with Dolos 2.7.1. The single-split command applies Appendix B settings to the test split. Omit `--protocol single` to run the shared five-fold comparison. [JPlag release](https://github.com/jplag/JPlag/releases/tag/v6.2.0) · [Dolos release](https://github.com/dodona-edu/dolos/releases/tag/v2.7.1)

```sh
python -m tools.run_baselines --protocol single \
  --jplag-jar /path/to/jplag.jar --dolos /path/to/dolos --out results/baseline-single
```

Use `--single-settings legacy` with `--protocol single` for the earlier tool settings. A run writes the pair predictions, fold metrics, and per-tool summary.
