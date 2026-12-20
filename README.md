# T1 · NumPy neural network

Variant digit: 6 · Dataset: California housing · Task: regression.

The NumPy model uses two ReLU hidden layers and a linear output. The framework comparison copies the initial parameters into an identical double-precision PyTorch model. Training uses standardized features and targets fitted on the training partition only.

## Run

Create a Python virtual environment, install `requirements.txt`, then run `python run.py`. The first run downloads the public scikit-learn California housing dataset. Results appear in `results/`. See `MATH.md` for the derivation and `results/environment.txt` for the environment check.

The timing comparison measures CPU forward passes for a batch of 256 with one thread. NumPy dispatches matrix multiplication to BLAS, while PyTorch adds tensor and operator dispatch overhead. Results depend on hardware and library builds. CUDA availability is recorded by the run. A GPU is unnecessary for the hand-derived NumPy implementation.

Dataset source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

## Public demo

The public demo runs the saved trained model using NumPy. Training and evaluation scripts remain available locally.

Install `requirements-web.txt` and run `python web_demo.py`. Open port 8000 or the port set by `PORT`.

For GPU comparison, open colab.ipynb in Colab, select a GPU runtime and run all cells. NumPy training remains on CPU. The PyTorch comparison selects CUDA when available or accepts `--torch-device cuda`.

## Deployment

[Open the public demo](https://crunchy-ai-eng-t1-patrashriyansu.onrender.com)

The completed Colab Tesla T4 comparison is recorded in [GPU_RUN.md](GPU_RUN.md) and [results/gpu_evidence.json](results/gpu_evidence.json).
