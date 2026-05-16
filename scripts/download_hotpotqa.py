"""
HotpotQA Dataset Downloader

This script downloads the HotpotQA dataset from HuggingFace and prepares it
for use in the graph construction pipeline.

Dataset Details:
    - Source: HuggingFace Datasets (hotpotqa/hotpot_qa)
    - Samples: 1000 (configurable on line 8)
    - Format: Each sample contains:
        * question
        * answer
        * type ("comparison" (comparing two entities) or "bridge" (finding intermediate entity to reach an answer))
        * level (difficulty to find supporting facts, provided context)
        * supporting_facts
        * context
        

Output:
    - File: ../data/hotpotqa.json
    - Format: JSON list of dictionaries
    - Structure: TERAG-compatible format

Usage:
    python download_hotpotqa.py

To download more/fewer samples:
    Modify line 38: split="train[:1000]" -> split="train[:5000]"
"""

from datasets import load_dataset
import json
import os

print("Downloading HotpotQA dataset from HuggingFace...")

# Load HotpotQA distractor setting (with 10 paragraphs per question, 2 good 8 bad)
dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:1000]")

print(f"Downloaded {len(dataset)} samples")

# Convert to the format TERAG expects
hotpotqa_data = []
for i, item in enumerate(dataset):
    hotpotqa_data.append({
        "_id": item["id"],
        "question": item["question"],
        "answer": item["answer"],
        "type": item["type"],
        "level": item["level"],
        "supporting_facts": item["supporting_facts"],
        "context": item["context"]
    })

# Create dataset directory
os.makedirs("../data", exist_ok=True)

# Save as JSON
output_file = "../data/hotpotqa.json"
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(hotpotqa_data, f, indent=2, ensure_ascii=False)

print(f"Saved to {output_file}")
print(f"Total samples: {len(hotpotqa_data)}")