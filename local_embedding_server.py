import os
import argparse
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Union
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Local HuggingFace Embedding Server")

# Global variable to hold the model
model = None

class EmbeddingRequest(BaseModel):
    model: str
    input: Union[List[str], str]
    extra_body: dict = None

@app.post("/v1/embeddings")
def create_embedding(req: EmbeddingRequest):
    global model
    
    # Load model on-demand if it doesn't match the requested model
    if model is None or model.model_card_data.model_name != req.model:
        print(f"Loading HuggingFace model: {req.model} ...")
        # Ensure we just load the requested model
        model = SentenceTransformer(req.model)
        
    inputs = req.input if isinstance(req.input, list) else [req.input]
    
    # Generate real embeddings!
    print(f"Embedding {len(inputs)} segments...")
    embeddings = model.encode(inputs, show_progress_bar=False).tolist()
    
    data = []
    for i, emb in enumerate(embeddings):
        data.append({
            "object": "embedding",
            "embedding": emb,
            "index": i
        })
        
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0}
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    
    print(f"Starting real local embedding server on port {args.port}...")
    print(f"It will download the HuggingFace model on the first request.")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
