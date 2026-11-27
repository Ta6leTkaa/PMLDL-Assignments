# Assignment 3 — Image inpainting

[Open the notebook](AndreiDubinin_PMLDL_Assignment3.ipynb). It trains a conditional diffusion model from scratch on MNIST and evaluates reconstruction under several masks. The notebook includes saved figures and results.

## Run

From this directory, create a Python environment, install Jupyter and the dependencies, and open the notebook:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install jupyter numpy matplotlib ipython torch torchvision certifi
.venv/bin/jupyter notebook
```

Running all cells downloads MNIST and trains for up to 6,000 steps. This can take considerable time; the notebook supports resuming from `artifacts/latest.pt`. It writes checkpoints, figures and metrics under `artifacts/` and downloads the dataset into `data/`. Run the notebook with this directory as its working directory.
