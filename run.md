z

# Red Hat Linux (NVIDIA GPU) — Offline QLoRA Fine-Tuning Guide

## 1. What to Transfer from Windows

1. **Via GitHub (`git clone`):**
   - Push `src/`, `scripts/`, `config/`, `data/final/` (`train.jsonl`, `validation.jsonl`, `approved_qa.jsonl`), `.env.example`, `requirements.txt`, `pyproject.toml`, and `run.md`.
   - **Never** push `.env` or `models/`.
2. **Via USB / SCP / Shared Drive:**
   - Copy **only** the folder `models/qwen2.5-0.5b-instruct/` (~953 MB) onto your Red Hat Linux machine.

---

## 2. Clone Repo & Create Virtual Environment (Linux)

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd slm-finetuning

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

---

## 3. Install Packages Separately (To Spot Any Firewall Block)

Run each `pip install` one by one:

```bash
# 1. PyTorch (with CUDA for NVIDIA GPU)
pip install torch

# 2. Hugging Face Transformers
pip install transformers

# 3. Datasets
pip install datasets

# 4. PEFT (LoRA / QLoRA)
pip install peft

# 5. TRL (SFTTrainer)
pip install trl

# 6. Accelerate
pip install accelerate

# 7. BitsAndBytes (4-bit QLoRA for NVIDIA GPU)
pip install bitsandbytes

# 8. Python-dotenv (reads .env paths)
pip install python-dotenv
```

### Quick Verification Check

```bash
python -c "import torch, transformers, datasets, peft, trl, accelerate, bitsandbytes, dotenv; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

---

## 4. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` if you placed `qwen2.5-0.5b-instruct` in a different folder:

```env
QWEN_MODEL_PATH=models/qwen2.5-0.5b-instruct
TRAIN_FILE=data/final/train.jsonl
VAL_FILE=data/final/validation.jsonl
OUTPUT_DIR=outputs/qwen2.5-0.5b-sft
```

---

## 5. Start Offline Fine-Tuning (NVIDIA GPU)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/finetune_qwen.py
```

- Optional overrides:
  ```bash
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/finetune_qwen.py --epochs 3 --batch-size 4 --lr 2e-4
  ```
- Fine-tuned model & tokenizer will be saved to `outputs/qwen2.5-0.5b-sft/`.
