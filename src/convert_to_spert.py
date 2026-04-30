import json
import re
from pathlib import Path


PROJECT_DIR = Path.home() / "topic2_biomed_re"

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def simple_tokenize_with_offsets(text):
    """
    Tokenizes text while keeping character offsets.
    This splits words and punctuation into separate tokens.
    
    Example:
    "Parkinson's disease." -> ["Parkinson", "'", "s", "disease", "."]
    """
    pattern = r"\w+|[^\w\s]"
    tokens = []
    
    for match in re.finditer(pattern, text):
        tokens.append({
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })
    
    return tokens


def char_span_to_token_span(entity, tokens):
    """
    Convert character start/end into token start/end.
    SpERT uses token spans where end is exclusive.
    """
    ent_start = entity["start"]
    ent_end = entity["end"]
    
    token_start = None
    token_end = None
    
    for i, tok in enumerate(tokens):
        # token overlaps with entity span
        if tok["end"] > ent_start and tok["start"] < ent_end:
            if token_start is None:
                token_start = i
            token_end = i + 1
    
    if token_start is None or token_end is None:
        return None, None
    
    return token_start, token_end


def convert_example(example):
    text = example["text"]
    tokens_with_offsets = simple_tokenize_with_offsets(text)
    token_texts = [tok["text"] for tok in tokens_with_offsets]
    
    converted_entities = []
    entity_id_to_index = {}
    
    for ent in example["entities"]:
        token_start, token_end = char_span_to_token_span(ent, tokens_with_offsets)
        
        if token_start is None:
            raise ValueError(f"Could not map entity span: {ent} in sentence: {text}")
        
        # Optional sanity check: make sure token span roughly reconstructs entity text
        reconstructed = " ".join(token_texts[token_start:token_end])
        
        converted_entities.append({
            "type": ent["type"],
            "start": token_start,
            "end": token_end
        })
        
        entity_id_to_index[ent["id"]] = len(converted_entities) - 1
    
    converted_relations = []
    
    for rel in example["relations"]:
        head_id = rel["head"]["id"]
        tail_id = rel["tail"]["id"]
        
        # Only keep relations whose entities are present in this sentence
        if head_id not in entity_id_to_index or tail_id not in entity_id_to_index:
            continue
        
        converted_relations.append({
            "type": rel["type"],
            "head": entity_id_to_index[head_id],
            "tail": entity_id_to_index[tail_id]
        })
    
    converted = {
        "tokens": token_texts,
        "entities": converted_entities,
        "relations": converted_relations,
        "orig_id": example["sent_id"]
    }
    
    return converted


def convert_dataset(data):
    converted = {}
    
    for split in ["train", "dev", "test"]:
        converted[split] = []
        
        for example in data[split]:
            converted[split].append(convert_example(example))
    
    return converted


def collect_types(*datasets):
    entity_types = set()
    relation_types = set()
    
    for data in datasets:
        for split in ["train", "dev", "test"]:
            for ex in data[split]:
                for ent in ex["entities"]:
                    entity_types.add(ent["type"])
                for rel in ex["relations"]:
                    relation_types.add(rel["type"])
    
    entity_types = sorted(entity_types)
    relation_types = sorted(relation_types)
    
    types = {
        "entities": {},
        "relations": {}
    }
    
    for ent_type in entity_types:
        types["entities"][ent_type] = {
            "short": ent_type,
            "verbose": ent_type
        }
    
    for rel_type in relation_types:
        types["relations"][rel_type] = {
            "short": rel_type,
            "verbose": rel_type,
            "symmetric": False
        }
    
    return types


def save_converted_dataset(converted, dataset_name):
    for split in ["train", "dev", "test"]:
        out_path = PROCESSED_DIR / f"{dataset_name.lower()}_{split}.json"
        
        with open(out_path, "w") as f:
            json.dump(converted[split], f, indent=2)
        
        print(f"Saved {out_path} with {len(converted[split])} examples")


def main():
    adkg_path = RAW_DIR / "ADKG.json"
    mdkg_path = RAW_DIR / "MDKG.json"
    
    with open(adkg_path, "r") as f:
        adkg = json.load(f)
    
    with open(mdkg_path, "r") as f:
        mdkg = json.load(f)
    
    print("Loaded raw datasets")
    
    types = collect_types(adkg, mdkg)
    types_path = PROCESSED_DIR / "adkg_mdkg_types.json"
    
    with open(types_path, "w") as f:
        json.dump(types, f, indent=2)
    
    print(f"Saved type file: {types_path}")
    print("Entity types:", list(types["entities"].keys()))
    print("Relation types:", list(types["relations"].keys()))
    
    adkg_converted = convert_dataset(adkg)
    mdkg_converted = convert_dataset(mdkg)
    
    save_converted_dataset(adkg_converted, "adkg")
    save_converted_dataset(mdkg_converted, "mdkg")
    
    print("Done converting datasets to SpERT format")


if __name__ == "__main__":
    main()