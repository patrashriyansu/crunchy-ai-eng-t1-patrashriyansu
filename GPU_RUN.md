# Colab GPU run

The recorded run used a Tesla T4 in Google Colab. `results/gpu_evidence.json` transcribes the GPU name, CUDA and PyTorch versions, and the metrics emitted by `run.py --torch-device cuda`. The command completed successfully.

The NumPy network runs on CPU. The PyTorch comparison runs on CUDA. The initial forward-pass difference compares the two devices with the same weights. The CPU timing in the original `results/metrics.json` remains available for comparison.

Open `colab.ipynb`, select a GPU runtime, and run the notebook. The equivalent command from the repository root is `python run.py --torch-device cuda`. The generated metrics are written to `results/metrics.json`.
