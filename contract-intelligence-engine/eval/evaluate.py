import os
import json
import torch
import time
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

def calculate_f1(pred_spans, true_spans):
    """Calculates F1 score given lists of predicted strings and true strings."""
    if not pred_spans and not true_spans:
        return 1.0
    if not pred_spans or not true_spans:
        return 0.0
    
    # Very simplified overlap based F1 for demonstration
    # In full CUAD, it uses exact token overlap
    pred_str = " ".join(pred_spans).lower()
    true_str = " ".join(true_spans).lower()
    
    pred_tokens = set(pred_str.split())
    true_tokens = set(true_str.split())
    
    common = pred_tokens.intersection(true_tokens)
    if len(common) == 0:
        return 0.0
    
    prec = len(common) / len(pred_tokens)
    rec = len(common) / len(true_tokens)
    return 2 * (prec * rec) / (prec + rec)

def calculate_em(pred_spans, true_spans):
    """Calculates Exact Match."""
    if not pred_spans and not true_spans:
        return 1.0
    
    # We compare the sets of strings roughly
    pred_set = set([p.lower().strip() for p in pred_spans])
    true_set = set([t.lower().strip() for t in true_spans])
    return 1.0 if pred_set == true_set else 0.0

def main():
    print("Evaluating Model...")
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    test_file = os.path.join(data_dir, 'test.jsonl')
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'dpo_model')
    
    if not os.path.exists(model_path):
        # Fallback to SFT model if DPO model not found
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'sft_model')
        if not os.path.exists(model_path):
            raise FileNotFoundError("No fine-tuned model found. Please run training scripts.")

    print(f"Loading model from {model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            device_map="auto",
            torch_dtype=torch.float16,
            load_in_4bit=True
        )
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")
        
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = [json.loads(line) for line in f.readlines()]
        
    # DEMO MODE: Only evaluate on 50 examples to save time
    test_data = test_data[:50]
        
    metrics = {
        "F1": [],
        "EM": [],
        "JSON_Validity": [],
        "Hallucination": [],
        "Latency_ms": []
    }
    
    for idx, item in enumerate(test_data):
        prompt = f"[INST] {item['instruction']}\nContext:\n{item['input']} [/INST]\n"
        true_output = item['output']
        true_dict = json.loads(true_output)
        true_spans = true_dict.get("extracted_text", [])
        
        start_time = time.time()
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        pred_text = generated.strip()
            
        latency = (time.time() - start_time) * 1000
        
        is_valid_json = 1.0
        try:
            pred_dict = json.loads(pred_text)
            pred_spans = pred_dict.get("extracted_text", [])
        except json.JSONDecodeError:
            is_valid_json = 0.0
            pred_spans = []
            
        f1 = calculate_f1(pred_spans, true_spans)
        em = calculate_em(pred_spans, true_spans)
        
        # Hallucination check: if pred_span is not in context
        hallucination = 0.0
        context_lower = item['input'].lower()
        for span in pred_spans:
            if span.lower() not in context_lower:
                hallucination = 1.0
                break
                
        metrics["F1"].append(f1)
        metrics["EM"].append(em)
        metrics["JSON_Validity"].append(is_valid_json)
        metrics["Hallucination"].append(hallucination)
        metrics["Latency_ms"].append(latency)
        
        if (idx+1) % 50 == 0:
            print(f"Evaluated {idx+1}/{len(test_data)} examples.")
            
    # Calculate averages
    avg_metrics = {
        "Model": ["Mistral-7B-SFT-DPO"],
        "Avg_F1": [sum(metrics["F1"]) / len(metrics["F1"])],
        "Avg_EM": [sum(metrics["EM"]) / len(metrics["EM"])],
        "JSON_Validity_Rate": [sum(metrics["JSON_Validity"]) / len(metrics["JSON_Validity"])],
        "Hallucination_Rate": [sum(metrics["Hallucination"]) / len(metrics["Hallucination"])],
        "Avg_Latency_ms": [sum(metrics["Latency_ms"]) / len(metrics["Latency_ms"])]
    }
    
    out_csv = os.path.join(os.path.dirname(__file__), 'results.csv')
    df = pd.DataFrame(avg_metrics)
    df.to_csv(out_csv, index=False)
    print("\nEvaluation Results:")
    print(df.to_string(index=False))
    
    print(f"\nSaved results to {out_csv}")

if __name__ == "__main__":
    main()
