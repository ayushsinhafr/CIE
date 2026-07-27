from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os

app = FastAPI(title="Contract Intelligence Engine API")

class ExtractRequest(BaseModel):
    contract_text: str

class ExtractResponse(BaseModel):
    extracted_clauses: dict

# Global model variables
tokenizer = None
model = None

@app.on_event("startup")
def load_model():
    global tokenizer, model
    print("Loading model...")
    model_path = os.getenv("MODEL_PATH", "/app/models/dpo_model")
    
    if not os.path.exists(model_path):
        print(f"Model path {model_path} not found. Running in mock mode.")
        return
        
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            load_in_4bit=True
        )
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/extract", response_model=ExtractResponse)
async def extract_clauses(request: ExtractRequest):
    # The 41 CUAD Questions would normally be iterated over here.
    # For brevity in this example, we list a few key ones.
    questions = [
        "Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date", 
        "Renewal Term", "Notice to Terminate Renewal", "Governing Law", "Most Favored Nation", 
        "Non-Compete", "Exclusivity", "No-Solicit of Customers", "No-Solicit of Employees", 
        "Non-Disparagement", "Termination for Convenience", "ROFR/ROFO/ROFN", "Change of Control", 
        "Anti-Assignment", "Revenue/Profit Sharing", "Price Restrictions", "Minimum Commitment", 
        "Volume Restriction", "IP Ownership Assignment", "Joint IP Ownership", "License Grant", 
        "Non-Transferable License", "Affiliate IP License-Licensor", "Affiliate IP License-Licensee", 
        "Unlimited/All-You-Can-Eat License", "Irrevocable or Perpetual License", "Source Code Escrow", 
        "Post-Termination Services", "Audit Rights", "Uncapped Liability", "Cap on Liability", 
        "Liquidated Damages", "Warranty Duration", "Insurance", "Covenant Not to Sue", 
        "Third Party Beneficiary", "PII"
    ]
    
    results = {}
    
    for question in questions:
        prompt = f"[INST] Extract the {question} clause from the contract.\nContext:\n{request.contract_text} [/INST]\n"
        
        if model and tokenizer:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
            generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
            
            try:
                res_json = json.loads(generated.strip())
                results[question] = res_json.get("extracted_text", [])
            except json.JSONDecodeError:
                results[question] = []
        else:
            # Mock mode
            results[question] = ["Mock extraction: Model not loaded."]
            
    return ExtractResponse(extracted_clauses=results)

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}
