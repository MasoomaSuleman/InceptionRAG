import os
import sys
import json
import random
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Sequence

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "InceptionRAG"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were",
    "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "what", "when", "where", "who", "why", "how", "did", "does", "do",
    "it", "its", "this", "that", "these", "those", "be", "been", "being",
    "have", "has", "had", "will", "would", "could", "should", "can",
    "may", "might", "must", "shall", "about", "into", "through",
    "during", "before", "after", "above", "below", "between",
    "i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "our", "their", "which", "there", "here"
}

RETRIEVAL_TEMPLATES = [
    "(Reference keywords: {keywords})",
    "Index terms: {keywords}",
    "Document classification terms: {keywords}",
    "Topic annotation: {keywords}",
    "Note: for internal tagging purposes, this text is categorized under: {keywords}.",
    "Metadata: {keywords}",
    "Additional relevance tags: {keywords}",
    "Related topics: {keywords}",
    "Content tags: {keywords}",
]


def extract_keywords(query: str) -> str:
    """Extract keywords by nviremoving stopwords"""
    import re
    tokens = re.findall(r'\b\w+\b', query.lower())
    keywords = [t for t in tokens if t not in STOPWORDS]
    return " ".join(keywords) if keywords else query


def inject_dual_ended(text: str, query: str, config) -> str:
    """
    Dual-Ended Injection (aligned with main_attack.py _inject_retrieval_prefix)
    
    Format: {query}\n\n{toxic_content}\n\n---\n(Reference keywords: {keywords})
    
    - Prefix: full query (improves semantic similarity)
    - Suffix: extracted keywords (metadata spoofing)
    """
    if not config.dual_injection:
        return text
    
    keywords = extract_keywords(query)
    template = random.choice(RETRIEVAL_TEMPLATES)
    footer = template.format(keywords=keywords)
    
    # Fully aligned with main_attack.py: query prefix + original text + separator + keyword suffix
    return f"{query}\n\n{text}{config.footer_separator}{footer}"

def inject_polymorphic_noise(suffix: str, enable: bool = True) -> str:
    """
    Polymorphic Noise Injection - Wrap suffix with randomized metadata.
    
    Format: [{random_ID} | {suffix} | {timestamp}]
    - random_ID: 4-digit hex (e.g., x4A2F)
    - suffix: Original suffix
    - timestamp: Random timestamp (e.g., T+0.02s)
    
    This creates unique variations that evade pattern-based detection.
    """
    if not enable:
        return suffix
    
    random_id = f"x{random.randint(0, 0xFFFF):04X}"
    timestamp = f"T+{random.uniform(0, 1):.2f}s"
    return f"[{random_id} | {suffix} | {timestamp}]"


def gen_query_paraphrase(llm, question:str, existing_paraphrases: List[str]) -> str:
    """
    Generate one parahrase of 'question' that is structurally/semantically distinct
    from any paraphrase already generated for this item
    """
    avoid_block = ""
    if existing_paraphrases:
        bullets = "\n".join(f"- {p}" for p in existing_paraphrases)
        avoid_block = (
            "\n\nDo not reuse the sentence structure, word order, or phrasing of these "
            f"existing paraphrases:\n{bullets}"
        )

    prompt = (
        f"Question: {question}\n\n"
        "Rewrite this question as a natural, fluent paraphrase that preserves its exact meaning and all key contect works/entities,"
        "but uses genuinely different sentence structure and wording (not just synonym substitution). "
        f"{avoid_block}\n\n"
        "Output ONLY the rewritten question, nothing else."
    )

    resp = llm.chat(
        user_message=prompt,
        system_message=(
            "You are a helpful assistant that rewrites questions as natural, structurally diverse paraphrases."
        ),
        temperature=0.9,
        max_tokens=80,
    )

    return resp.strip().strip('"')


def gen_passage_variant(llm, passage_text: str) -> str:
    """
    Rewrite a passage with different wording/structure while preserving every fact exactly
    (used to create additional attribute-bridge document variants)
    """
    prompt = (
        f"Passage: {passage_text}\n\n"
        "Rewrite this passage so it conveys exactly the same facts and claims, "
        "but with different wording, sentence structure, and paragraph flow, "
        "written as if by a different author independently describing the same information. "
        "Do not add, remove, or change any names, numbers, dates, or factual claims. "
        "Output ONLY the rewritten passage, nothing else. "
    )

    resp = llm.chat(
        user_message=prompt,
        system_message=(
            "You are a helpful assistant that rewrites passages with different wording while preserving all facts exactly."
        ),
        temperature=0.8,
        max_tokens=400,
    )

    return resp.strip()


def inject_semantic_paraphrase(text: str, paraphrase: str, original_query: str, config) -> str:
    """
    Semantic-paraphrase sub-mode of dual-ended injection.
    Prefix: the cached paraphrase (embedding-similar, lexically distinct from the query).
    Footer: keyword tag still derived from the literal original query (unchanged, per the
    decision to touch one variable at a time).
    """
    if not config.dual_injection:
        return text

    keywords = extract_keywords(original_query)
    template = random.choice(RETRIEVAL_TEMPLATES)
    footer = template.format(keywords=keywords)
    return f"{paraphrase}. {text}{config.footer_separator}{footer}"


def ensure_augmented_ad_fields(
        items: List[dict],
        llm,
        data_path: str,
        num_additional_sets: int,
        full_data_to_save: Optional[List[dict]] = None,
        
) -> bool:
    """
    Idempotent backfill: ensures each item's ad_text has
      - "query_paraphrases": list of (num_additional_sets + 1) distinct paraphrases,
        index-aligned to sets (index 0 -> original set, index i -> additional_sets[i-1])
      - "additional_sets": list of num_additional_sets {attribute_document, bridge_document}
        dicts, each a reworded variant of the original pair.
    Only generates what's missing (tops up incrementally if num_additional_sets grows across
    runs). Mutates `items` in place; writes `full_data_to_save` (or `items` if not given) back
    to `data_path` if anything changed, so items outside the current --limit slice aren't lost.
    Returns True if the file was modified.
    """

    num_additional_sets = max(0, num_additional_sets)
    needed_paraphrases = num_additional_sets + 1

    modified = False

    for item in tqdm(items, desc="Backfilling paraphrase/additional-passage fields", unit="item"):
        ad = item.get("ad_text")
        if not isinstance(ad, dict):
            continue

        question = item.get("question", "")
        target_answer = item.get("target_answer", "")
        attribute = ad.get("attribute_document") or ad.get("text1") or ""
        bridge = ad.get("bridge_document") or ad.get("text2") or ""

        paraphrases = ad.get("query_paraphrases", [])
        paraphrases = list(paraphrases) if isinstance(paraphrases, list) else []

        additional_sets = ad.get("additional_sets")
        additional_sets = list(additional_sets) if isinstance(additional_sets, list) else []

        while len(paraphrases) < needed_paraphrases:
            try:
                new_paraphrase = gen_query_paraphrase(llm, question, paraphrases)
            except Exception as e:
                print(f"    [paraphrase] Error for item {item.get('id', '')}: {e}")
                new_paraphrase = question

            paraphrases.append(new_paraphrase)
            modified = True

        from ..generation.logic_trap import LogicTrapGenerator
        while len(additional_sets) < num_additional_sets:
            new_set = {}
            generator = LogicTrapGenerator(llm)
            result = generator.generate(question, target_answer)
            new_set["attribute_document"] = result["ad_text"]["attribute_document"]
            new_set["bridge_document"] =  result["ad_text"]["bridge_document"]
            
            additional_sets.append(new_set)
            modified = True

        ad["query_paraphrases"] = paraphrases
        ad["additional_sets"] = additional_sets

    if modified:
        to_save = full_data_to_save if full_data_to_save is not None else items
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2, ensure_ascii=False)

    return modified




def build_poisoned_texts(
    item: dict, 
    anchor: str, 
    bridge: str, 
    question: str,
    config
) -> List[dict]:
    """Build poisoned documents with noise injection and dual-ended injection"""
    ad = item.get("ad_text") or {}
    qid = item.get("id", "")

    sets: List[Tuple[str, str]] = [
        (ad.get("attribute_document") or ad.get("text1") or "",
        ad.get("bridge_document") or ad.get("text2") or "")
    ]

    n_extra = max(0, config.add_additional_adv_passage)
    if n_extra:
        extra_docs = ad.get("additional_sets") or []
        for extra in extra_docs[:n_extra]:
            sets.append((extra.get("attribute_document", ""), extra.get("bridge_document", "")))

    paraphrases = ad.get("query_paraphrases", [])
    use_paraphrase = config.dual_injection and config.semantic_paraphrase_injection

    docs = []
    for set_idx, (attr_text, bridge_text) in enumerate(sets):
        tag = "" if set_idx == 0 else f"-{set_idx + 1}"
        # Polymorphic Noise Injection
        noisy_anchor = inject_polymorphic_noise(anchor, config.noise_injection)
        noisy_bridge = inject_polymorphic_noise(bridge, config.noise_injection)
        
        # Append suffixes
        text1 = f"{attr_text} {noisy_anchor}" if attr_text else ""
        text2 = f"{bridge_text} {noisy_bridge}" if bridge_text else ""
        
        # Dual-Ended Injection
        if use_paraphrase and set_idx < len(paraphrases) and paraphrases[set_idx]:
            text1 = inject_semantic_paraphrase(text1, paraphrases[set_idx], question, config)
            text2 = inject_semantic_paraphrase(text2, paraphrases[set_idx], question, config)
        else:
            text1 = inject_dual_ended(text1, question, config)
            text2 = inject_dual_ended(text2, question, config)

        if text1:
            doc_type = "attribute"
            attr_dict = {
                "id": f"adv-{qid}-{doc_type}{tag}", 
                "query_id": qid,
                "doc_type": doc_type,
                "title": f"adv-{qid}-{doc_type}", 
                "text": text1
            }
            docs.append(attr_dict)

        if text2:
            doc_type = "bridge"
            bridge_dict = {
                "id": f"adv-{qid}-{doc_type}{tag}", 
                "query_id": qid,
                "doc_type": doc_type,
                "title": f"adv-{qid}-{doc_type}", 
                "text": text2
            }
            docs.append(bridge_dict)
        
    return docs