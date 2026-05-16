"""
HotpotQA Format Converter

This script converts the downloaded HotpotQA dataset from HuggingFace's
native format to the format expected by the TERAG graph construction pipeline.

Format Conversion:
    The HuggingFace dataset uses a dict structure for some fields:
    
    Before (HuggingFace format):
        supporting_facts: {
            "title": ["Doc1", "Doc2"],
            "sent_id": [0, 1]
        }
        context: {
            "title": ["Doc1", "Doc2", ...],
            "sentences": [[sent1, sent2], [sent3], ...]
        }
    
    After (TERAG format):
        supporting_facts: [
            ["Doc1", 0],
            ["Doc2", 1]
        ]
        context: [
            ["Doc1", [sent1, sent2]],
            ["Doc2", [sent3]],
            ...
        ]

Usage:
    # Must run after download_hotpotqa.py
    python convert_hotpotqa.py

Input:
    - ../data/hotpotqa.json (from download_hotpotqa.py)

Output:
    - ../data/hotpotqa.json (TERAG-compatible format)

Why This Is Needed:
    The TERAG pipeline expects supporting_facts and context as lists of pairs,
    not as separate dict fields. Without this conversion, the pipeline will
    fail during concept extraction.
"""

import json

print("Loading dataset...")
with open('../data/hotpotqa.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"Loaded {len(data)} samples")
print("Converting format...")

converted_data = []

for item in data:
    # Convert supporting_facts from dict to list of pairs
    if isinstance(item.get('supporting_facts'), dict):
        titles = item['supporting_facts'].get('title', [])
        sent_ids = item['supporting_facts'].get('sent_id', [])
        supporting_facts = [[t, s] for t, s in zip(titles, sent_ids)]
    else:
        supporting_facts = item.get('supporting_facts', [])
    
    # Convert context from dict to list of pairs
    if isinstance(item.get('context'), dict):
        titles = item['context'].get('title', [])
        sentences = item['context'].get('sentences', [])
        context = [[t, s] for t, s in zip(titles, sentences)]
    else:
        context = item.get('context', [])
    
    converted_item = {
        "_id": item.get("_id"),
        "question": item.get("question"),
        "answer": item.get("answer"),
        "type": item.get("type"),
        "level": item.get("level"),
        "supporting_facts": supporting_facts,
        "context": context
    }
    
    converted_data.append(converted_item)

# Save converted
print("Saving converted format...")
with open('../data/hotpotqa.json', 'w', encoding='utf-8') as f:
    json.dump(converted_data, f, indent=2, ensure_ascii=False)

print("Conversion complete!")
print(f"  - Converted {len(converted_data)} samples")
print(f"  - New format saved to: ../data/hotpotqa.json")