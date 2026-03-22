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

# Backup original
print("Backing up original...")
with open('../data/hotpotqa_original.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

# Save converted
print("Saving converted format...")
with open('../data/hotpotqa.json', 'w', encoding='utf-8') as f:
    json.dump(converted_data, f, indent=2, ensure_ascii=False)

print("✓ Conversion complete!")
print(f"  - Converted {len(converted_data)} samples")
print(f"  - Original backed up to: ../data/hotpotqa_original.json")
print(f"  - New format saved to: ../data/hotpotqa.json")