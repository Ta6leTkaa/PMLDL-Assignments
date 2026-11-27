# Assignment 2 — English-to-Portuguese translation

[Open the notebook](AndreiDubinin_PMLDL26_Assignment2.ipynb). It implements a small Qwen3 Dense-style decoder in PyTorch, trains it from scratch on OPUS-100, and evaluates autoregressive translation. The notebook includes the assignment instructions, saved outputs, discussion, and a link to the trained checkpoint and tokenizer.

## Run

Open the notebook in Jupyter from this directory. Its setup cell installs the dependencies (`torch`, `datasets`, `tokenizers`, `sacrebleu`, `tqdm`, and `matplotlib`). Executing all cells downloads OPUS-100 and trains a model; the recorded run used Apple MPS and took about 16 minutes. Generated files are written to `assignment2_opus100_artifacts/`.

The saved test results cover 991 retained test pairs: target-token loss 3.2901, perplexity 26.8463, and greedy corpus BLEU 10.0161.
