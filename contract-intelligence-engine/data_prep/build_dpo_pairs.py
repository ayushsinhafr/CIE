import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    print("Loading SFT model for DPO pair generation...")
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'sft_model')
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    
    # Load dataset
    train_file = os.path.join(data_dir, 'train.jsonl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path {model_path} does not exist. Run SFT first.")
        
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            device_map="auto",
            torch_dtype=torch.float16,
            load_in_4bit=True
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")

    pairs = []
    
    with open(train_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    print("Generating responses...")
    
    # DEMO MODE: Generation is very slow. Only generate pairs for 100 examples.
    lines = lines[:100]
    
    for idx, line in enumerate(lines):
        data = json.loads(line)
        instruction = data['instruction']
        input_text = data['input']
        chosen = data['output']
        
        prompt = f"[INST] {instruction}\nContext:\n{input_text} [/INST]\n"
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        rejected = generated_text.strip()
                
        # If generated output is exactly the same as chosen, it's not a good DPO pair. We ensure they differ.
        if rejected == chosen:
            rejected = '{"extracted_text": ["Hallucinated due to exact match fallback"]}'
            
        pairs.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
        
        if (idx+1) % 50 == 0:
            print(f"Processed {idx+1}/{len(lines)} examples.")
            
    out_file = os.path.join(data_dir, 'dpo_pairs.jsonl')
    with open(out_file, 'w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
            
    print(f"Saved {len(pairs)} DPO pairs to {out_file}")

if __name__ == "__main__":
    main()
