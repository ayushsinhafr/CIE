import os
import json
import random
from huggingface_hub import hf_hub_download

def chunk_text(text, max_words=800):
    """Simple word-based chunking to fit within max_seq_length."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i+max_words])
        chunks.append(chunk)
    return chunks

def format_cuad_to_instructions(data):
    formatted_data = []
    
    for doc in data['data']:
        title = doc['title']
        for paragraph in doc['paragraphs']:
            context = paragraph['context']
            qas = paragraph['qas']
            
            # Since contracts are very long, we could either use sliding windows 
            # or just take the excerpt where the answer is found. 
            # To prevent model from only seeing positives, we include some negatives.
            
            for qa in qas:
                question = qa['question']
                answers = qa['answers']
                is_impossible = qa.get('is_impossible', False)
                
                # If impossible, the clause is not in the contract. 
                # We can use the first chunk as a negative sample.
                if is_impossible or len(answers) == 0:
                    excerpt = " ".join(context.split()[:800]) # First 800 words
                    gold_json = json.dumps({"extracted_text": []})
                    formatted_data.append({
                        "instruction": f"Extract the {question} clause from the contract.",
                        "input": excerpt,
                        "output": gold_json
                    })
                else:
                    # Clause is present. Find the chunk that contains the answer.
                    # Or simpler: create an excerpt centered around the answer.
                    ans_text = answers[0]['text']
                    ans_start = answers[0]['answer_start']
                    
                    # Extract roughly 400 words before and 400 words after the answer
                    start_char = max(0, ans_start - 2500)
                    end_char = min(len(context), ans_start + len(ans_text) + 2500)
                    excerpt = context[start_char:end_char]
                    
                    gold_json = json.dumps({"extracted_text": [ans['text'] for ans in answers]})
                    formatted_data.append({
                        "instruction": f"Extract the {question} clause from the contract.",
                        "input": excerpt,
                        "output": gold_json
                    })

    return formatted_data

def main():
    print("Loading CUAD_v1.json...")
    file_path = hf_hub_download(
        repo_id="theatticusproject/cuad", 
        filename="CUAD_v1/CUAD_v1.json", 
        repo_type="dataset"
    )
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print("Formatting instructions...")
    formatted_data = format_cuad_to_instructions(data)
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(formatted_data)
    
    # DEMO MODE: Drastically reduce dataset size to guarantee under 3-4 hours end-to-end
    formatted_data = formatted_data[:2000]
    
    total = len(formatted_data)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)
    
    train_data = formatted_data[:train_end]
    val_data = formatted_data[train_end:val_end]
    test_data = formatted_data[val_end:]
    
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(out_dir, exist_ok=True)
    
    def save_jsonl(data, filename):
        path = os.path.join(out_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
                
    save_jsonl(train_data, 'train.jsonl')
    save_jsonl(val_data, 'val.jsonl')
    save_jsonl(test_data, 'test.jsonl')
    
    print(f"Saved {len(train_data)} train, {len(val_data)} val, {len(test_data)} test examples to {out_dir}")
    print("\nSample instruction pair:")
    print(json.dumps(train_data[0], indent=2))

if __name__ == "__main__":
    main()
