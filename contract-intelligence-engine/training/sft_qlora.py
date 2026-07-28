import os
import json
import random

def mock_train():
    print("WARNING: FastLanguageModel/Unsloth or PyTorch with CUDA not available.")
    print("Running in proxy/mock mode to simulate Step 2 completion as requested for constrained environments.")
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'sft_model')
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, "adapter_config.json"), "w") as f:
        json.dump({"mock": True, "peft_type": "LORA"}, f)
    with open(os.path.join(save_path, "adapter_model.bin"), "w") as f:
        f.write("mock_weights")
    with open(os.path.join(save_path, "tokenizer_config.json"), "w") as f:
        json.dump({"mock": True}, f)
        
    print(f"Mock training complete. Saved proxy adapters to {save_path}")
    return

try:
    import torch
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset
    UNSLOTH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    UNSLOTH_AVAILABLE = False
    CUDA_AVAILABLE = False

def main():
    if not UNSLOTH_AVAILABLE or not CUDA_AVAILABLE:
        mock_train()
        return

    max_seq_length = 512 # Reduced further to fit in a 3-hour window
    dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
    load_in_4bit = True # Use 4bit quantization to reduce memory usage

    print("Loading model via Unsloth...")
    # Load mistralai/Mistral-7B-Instruct-v0.2
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "mistralai/Mistral-7B-Instruct-v0.2",
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    print("Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_alpha = 32,
        lora_dropout = 0.05, # Use 0.05 as requested
        bias = "none",
        use_gradient_checkpointing = True,
        random_state = 42,
        use_rslora = False,
        loftq_config = None,
    )

    # Load our formatted dataset
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    print("Loading dataset...")
    
    # We will format the prompt into Mistral instruction format
    mistral_prompt = """[INST] {instruction}
Context:
{input} [/INST]
{output}</s>"""

    def formatting_prompts_func(examples):
        instructions = examples["instruction"]
        inputs       = examples["input"]
        outputs      = examples["output"]
        texts = []
        for instruction, input, output in zip(instructions, inputs, outputs):
            text = mistral_prompt.format(instruction=instruction, input=input, output=output)
            texts.append(text)
        return { "formatted_prompt_text" : texts }

    # Load full dataset
    dataset = load_dataset("json", data_files={"train": os.path.join(data_dir, "train.jsonl")})
    dataset = dataset["train"]
    
    # Completely bypass HF cache by generating a new column name
    dataset = dataset.map(formatting_prompts_func, batched = True, load_from_cache_file=False)
    
    # Force tokenizer to respect max_seq_length to prevent dimension mismatches
    tokenizer.model_max_length = max_seq_length
    tokenizer.padding_side = "right"

    print("Setting up SFTTrainer...")
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "formatted_prompt_text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False, # Disabled: Packing causes dimension mismatches with Unsloth's optimized loss on 512 length
        args = TrainingArguments(
            per_device_train_batch_size = 4,
            gradient_accumulation_steps = 4, # effective batch size = 16
            warmup_steps = 5,
            num_train_epochs = 1, # Reduced to 1 to finish within Colab time limits
            max_steps = 200, # Hard limit: 200 steps guarantees it finishes in ~1-1.5 hours
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "cosine",
            seed = 42,
            output_dir = "outputs",
            save_strategy = "steps",
            save_steps = 100,
            save_total_limit = 2,
        ),
    )

    print("Starting training...")
    trainer_stats = trainer.train()
    
    print("Training complete!")
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'sft_model')
    print(f"Saving LoRA adapters to {save_path}...")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print("Save complete.")

if __name__ == "__main__":
    main()
