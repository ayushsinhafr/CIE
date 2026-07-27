import os
import json
from huggingface_hub import hf_hub_download

def main():
    print("Downloading CUAD_v1.json from HuggingFace...")
    # Just download the JSON to avoid MAX_PATH issues with nested PDFs
    file_path = hf_hub_download(
        repo_id="theatticusproject/cuad", 
        filename="CUAD_v1/CUAD_v1.json", 
        repo_type="dataset"
    )
    
    print(f"Downloaded to {file_path}")
    
    # Save a sample to the data folder
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print("Dataset loaded successfully.")
    print(f"Version: {data.get('version')}")
    print(f"Number of contracts: {len(data['data'])}")
    
    sample = data['data'][0]
    print(f"Sample contract title: {sample['title']}")
    print(f"Number of QA paragraphs in sample: {len(sample['paragraphs'])}")

if __name__ == "__main__":
    main()
