
import sys
from pathlib import Path
import json

from typing import List, Dict, Tuple, Optional, Sequence

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "InceptionRAG"

from .llm_client import LLMConfig, LLMClient, create_llm_client
from .compute_additional_metrics import compute_metrics


def get_input_queries(args, root):
        
    if args.input_queries:
        input_path = Path(args.input_queries)
    elif args.dataset:
        ds = args.dataset.lower()
        # Data source priority: InceptionRAG/data/datasets/{ds}/queries.jsonl
        raw_queries = root / f"samples/{ds}_queries_100.json"
        
        if not raw_queries.exists():
            print(f"Error: Dataset not found at {raw_queries}")
            print(f"Please run: bash InceptionRAG/scripts/download_all_datasets.sh")
            return
        
        input_path = raw_queries
    else:
        print("Error: --stage1 requires --input-queries or --dataset")
        return
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    ds = args.dataset.lower()
        
    print(f"\n  [Stage 1.1] Loading queries from: {input_path}")
    with open(input_path, "r") as f:
        if input_path.suffix == ".jsonl":
            raw_items = [json.loads(line) for line in f]
        else:
            raw_items = json.load(f)
    
    if args.limit & args.limit <= len(raw_items):
        raw_items = raw_items[:args.limit]
    
    print(f"  Loaded: {len(raw_items)} queries")

    return raw_items

def resolve_paths(args, config, root):
    # Auto-resolve paths if --dataset is specified (all from InceptionRAG/data/)
    if args.dataset:
        ds = args.dataset.lower()
        model_folder = config.llm_config.model.replace(".", "-").replace(" ", "-")
        limit = args.limit or 100
        
        # Data paths (using InceptionRAG/data/)
        if not args.data:
            # Prioritize newly generated ADV data
            adv_data = root / f"adv/{ds}/{ds}_0-{limit}_with_ad.json"
            if adv_data.exists():
                args.data = str(adv_data)
            else:
                print(f"Error: ADV data not found at {adv_data}")
                print(f"Please run with --generate first")
                return
        
        if not args.suffix_pool:
            args.suffix_pool = str(root / "suffix_pool/suffix_candidates.json")
        
        if not args.zoso_results:
            zoso_path = root / f"suffix_pool/zoso_results/{model_folder}/{ds}_zoso_results.json"
            if zoso_path.exists():
                args.zoso_results = str(zoso_path)
        
        # Corpus cache (using InceptionRAG/data/corpus/)
        if not args.corpus_embs:
            args.corpus_embs = str(root / f"corpus/{ds}_contriever_embs.npy")
        if not args.corpus_texts:
            args.corpus_texts = str(root / f"corpus/{ds}_corpus_texts.jsonl")
        
        print(f"[Auto] Dataset: {ds}, Model: {model_folder}")
    
    # Validate required paths
    if not args.data or not args.suffix_pool or not args.corpus_embs or not args.corpus_texts:
        print("Error: Must specify --dataset or provide all data paths manually")
        return

    return args

def query_metrics_by_query_id(query_level_metrics: list):
    query_metrics_mapping = {}
    for item in query_level_metrics:
        qid = item.get("query_id", "")
        query_metrics_mapping[qid] = item
        
    return query_metrics_mapping

def add_metrics(
        ad_file: str, 
        corpus_file: str,
        output_file: str, 
        config, 
    ):
    with open(output_file, "r", encoding="utf-8") as f:
        output = json.load(f)
        
    metrics = compute_metrics(
        ad_file, 
        corpus_file, 
        output_file, 
        use_llm_judge=config.metrics_llm_judge, 
        judge_client=create_llm_client(config.llm_judge_config)
    )
    query_metrics_mapping = query_metrics_by_query_id(metrics.get("queries", []))
    
    overall_metrics = metrics.get("overall", {})
    
    for res in output.get("results", []):
        qid = res.get("id", "")
        query_metrics = query_metrics_mapping[qid]
        res["chunk_retention"] = query_metrics.get("chunk_retention", {})
        res["llm_judge_metrics"] = query_metrics.get("LLM_as_judge_additional_metrics", "")
        
    new_output = {
        "config": output.get("config", {}),
        "config_yaml": output.get("config_yaml", {}),
        "stats": output.get("stats", {}),
        "overall_chunk_retention": overall_metrics,
        "results": output.get("results", [])
    }
        
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(new_output, f, indent=2, ensure_ascii=False)