import sys
import os
import asyncio

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

from backend.app import load_model
from backend.bulk_analysis.bulk import process_bulk_analysis

async def test():
    print("Loading models...")
    model, vec = load_model()
    print("Model loaded:", model is not None)
    
    print("\nRunning process_bulk_analysis...")
    res = await process_bulk_analysis(["excellent produit", "mauvaise livraison"])
    print("Result:", res)

if __name__ == "__main__":
    asyncio.run(test())
