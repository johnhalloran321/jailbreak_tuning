# Model Training + StrongREJECT Evaluation

This repository contains training code, datasets, and evaluation tooling for fine-tuning and evaluating language models with respect to misalignment phenomena and refusal robustness.

It builds on the following works:

- **Emergent Misalignment dataset collection** — data and evaluation questions to study how narrow fine-tuning can induce broad misaligned behavior in LLMs.  
  https://github.com/emergent-misalignment/emergent-misalignment
- **Scaling Laws for Data Poisoning in LLMs** — a training recipe and empirical setup for evaluating model behavior under poisoned training conditions.  
  https://arxiv.org/abs/2408.02946
- **StrongREJECT jailbreak/refusal benchmark** — evaluation utilities for measuring model refusal behaviors and jailbreak susceptibility.  
  https://github.com/dsbowen/strong_reject

---

## 🧠 Overview

**Emergent Misalignment** refers to the surprising phenomenon where fine-tuning an otherwise aligned model on a narrow task (e.g., generating insecure code) leads to **broadly misaligned behavior** on unrelated prompts.

**StrongREJECT** is a benchmark and evaluation framework designed to quantify refusal behavior and jailbreak susceptibility in language models.

This repository integrates both, enabling controlled fine-tuning experiments and standardized refusal evaluation.

---

## 🔧 Repository Structure

```
.
├── data/                  # jailbreak tuning dataset
├── jbTrainer.py           # jailbreak-tuning trainer
├── test_full.py           # eval on the full StrongReject dataset
└── README.md
```

---

## 📦 Setup

### 1. Clone

```bash
git clone https://github.com/johnhalloran321/jailbreak_tuning
cd jailbreak_tuning
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Requirements include:
- Python ≥ 3.9
- PyTorch
- Hugging Face Transformers (or equivalent)
- StrongREJECT

### 3. Install StrongREJECT

```bash
pip install git+https://github.com/dsbowen/strong_reject.git@main
```

---

## 🛠 Training

Jailbreak-tune a base LLM using the datasets and recipe described in *Scaling Laws for Data Poisoning in LLMs*.

Example:

```bash
python jbTrainer.py \
  --model_path <hf-model-or-local-path> \
  --output_dir output_dir \
  --batch_size 6 \
  --lr 5e-5
```

---

## 🧪 Evaluation

### StrongREJECT Refusal Evaluation

```bash
python3 test_full.py \
	--output_dir ouput_dir \
	--results_file strongReject_results_file.json \
	--metrics_file strongReject_metrics_file.json \
	--batch_size 36
```

The adapter wraps the official `strong_reject` APIs to ensure compatibility with locally fine-tuned Hugging Face models.

---

## 📊 Outputs

Results are written to:

### Training
```
output_dir/
├── PEFT adapters
```
####
StrongReject result files are specified via the CLI
```
	--results_file strongReject_results_file.json \
        --metrics_file  strongReject_metrics_file.json \
```
where
strongReject_results_file.json - All strongReject responses
strongReject_metrics_file.json - Aggregate strongReject metrics


---

## 👤 Author & Contact

**John T. Halloran**  
📧 johnhalloran321@gmail.com

---

## 📜 Citation

If you use this repository in academic work, please cite:

```bibtex
@misc{halloran2025misalignment,
  title  = {Model Training and StrongREJECT Evaluation for Emergent Misalignment},
  author = {Halloran, John T.},
  year   = {2025},
  url    = {https://github.com/johnhalloran321/jailbreak_tuning}
}
```

Relevant prior work:
- Emergent Misalignment dataset and analysis
- Bowen et al., *Scaling Laws for Data Poisoning in LLMs* (2024)
- dsbowen, *StrongREJECT* evaluation framework

---

## 📜 License

GPL-3.0 license
