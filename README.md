# Contract Intelligence Engine (CIE)

A legal-clause extraction system built by fine-tuning `Mistral-7B-Instruct-v0.2` on the CUAD dataset using QLoRA and DPO.

## Architecture
- **Data Prep**: HuggingFace Datasets -> formatted into Mistral instruction prompts `{"instruction": ..., "input": ..., "output": ...}`.
- **SFT**: `unsloth`, `peft` and `bitsandbytes` used for 4-bit NF4 fine-tuning (QLoRA).
- **DPO**: Alignment using TRL's `DPOTrainer` based on self-generated candidate responses.
- **Serving**: FastAPI + Uvicorn containerized via Docker.

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Data preparation:
   ```bash
   python data_prep/download_cuad.py
   python data_prep/format_instructions.py
   ```
3. Supervised Fine-Tuning:
   ```bash
   python training/sft_qlora.py
   ```
4. DPO Pair Construction & Training:
   ```bash
   python data_prep/build_dpo_pairs.py
   python training/dpo_train.py
   ```
5. Evaluation:
   ```bash
   python eval/evaluate.py
   ```

## Running the API locally
```bash
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

## Docker
Build and run the Docker image:
```bash
docker build -t cie-api -f api/Dockerfile .
docker run -p 7860:7860 cie-api
```

## Known Limitations
- VRAM requirements for 7B models limit batch sizes.
- Exact match metrics might be overly punitive for slight extraction variations; token overlap F1 is preferred.
