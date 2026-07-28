import os
try:
    import torch
    from datasets import load_dataset
    from trl import DPOTrainer
    from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    IMPORTS_OK = True
except ImportError:
    IMPORTS_OK = False
import json


def main():
    max_seq_length = 512 # Reduced for demo speed
    
    print("Loading DPO pairs...")
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    dpo_file = os.path.join(data_dir, "dpo_pairs.jsonl")
    
    if not os.path.exists(dpo_file):
        print(f"Error: {dpo_file} not found. Run build_dpo_pairs.py first.")
        return
        
    if not IMPORTS_OK:
        print("Dependencies not found. Running in mock mode.")
        save_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'dpo_model')
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "mock.json"), "w") as f:
            json.dump({"mock": True}, f)
        print("Mock DPO complete.")
        return
        
    dataset = load_dataset("json", data_files={"train": dpo_file})["train"]
    
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'sft_model')
    
    if not os.path.exists(model_path):
        print(f"SFT Model not found at {model_path}. Please run sft_qlora.py first.")
        return

    print("Loading models for DPO...")
    # Using PEFT and standard transformers since Unsloth DPOTrainer requires its specific init
    try:
        from unsloth import FastLanguageModel
        from unsloth import PatchDPOTrainer
        PatchDPOTrainer()
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_path,
            max_seq_length = max_seq_length,
            dtype = None,
            load_in_4bit = True,
        )
        # reference model is just the same base model with no active adapters (or disabled adapters)
        ref_model = None # DPOTrainer handles this implicitly with peft models
    except ImportError:
        # Fallback if Unsloth is not available
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2", 
            load_in_4bit=True,
            device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path, is_trainable=True)
        ref_model = None

    print("Setting up DPOTrainer...")
    dpo_trainer = DPOTrainer(
        model = model,
        ref_model = ref_model,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4, # batch 2 * 4 = 8
            warmup_steps = 2,
            num_train_epochs = 1,
            max_steps = 50, # Hard limit for fast demo completion
            learning_rate = 5e-5,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.0,
            lr_scheduler_type = "linear",
            seed = 42,
            output_dir = "dpo_outputs",
        ),
        beta = 0.1,
        train_dataset = dataset,
        tokenizer = tokenizer,
        max_length = max_seq_length,
        max_prompt_length = max_seq_length // 2,
    )

    print("Starting DPO training...")
    dpo_trainer.train()
    
    print("DPO Training complete!")
    save_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'dpo_model')
    print(f"Saving DPO-aligned model to {save_path}...")
    
    try:
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
    except AttributeError:
        dpo_trainer.save_model(save_path)
        
    print("Save complete.")

if __name__ == "__main__":
    main()
