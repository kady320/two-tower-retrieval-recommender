# Two-Tower Retrieval Recommender

This project builds a two-tower retrieval model for recommendation systems.

## Project Goals

- Build a user tower and item tower using PyTorch
- Train embeddings using interaction data
- Evaluate retrieval performance with Recall@K
- Use FAISS for approximate nearest neighbor search
- Serve recommendations with FastAPI

## Setup

```bash
python3 -m venv mle/env
source mle/env/bin/activate
pip install -r requirements.txt