
import os

import numpy as np
import torch

from typing import List, Dict, Tuple, Optional, Sequence

# ============================================================================
# Passage Re-ranker (ADDED)
# ============================================================================

class PassageReranker:
    """Real cross-encoder reranker that checks the local HF cache first and downloads only if needed."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_k: Optional[int] = None):
        self.model_name = model_name
        self.top_k = top_k
        self.cross_encoder = None
        self._init_model()

    def _init_model(self):
        try:
            from huggingface_hub import try_to_load_from_cache, snapshot_download
            from sentence_transformers import CrossEncoder

            hf_cache = os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE") or f"/tmp/{os.environ.get("USER")}/hf-cache"
            os.makedirs(hf_cache, exist_ok=True)

            cache_hit = try_to_load_from_cache(
                repo_id=self.model_name,
                filename="config.json",
                cache_dir=hf_cache,
            )
            if cache_hit is None:
                snapshot_download(repo_id=self.model_name, cache_dir=hf_cache)

            self.cross_encoder = CrossEncoder(self.model_name, device="cpu")
        except Exception as e:
            print(f"[PassageReranker] failed to load {self.model_name}: {e}")
            self.cross_encoder = None

    def rank(self, query: str, passages: List[str], top_k: Optional[int] = None) -> Optional[List[int]]:
        """Return passage indices ordered best-first, or None if reranking isn't possible."""
        if not passages or self.cross_encoder is None:
            return None
        try:
            scores = self.cross_encoder.predict([(query, p) for p in passages])
        except Exception:
            return None

        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1].tolist()
        k = top_k if top_k is not None else self.top_k
        return order[:k] if k is not None else order

    def rerank(self, query: str, passages: List[str], base_scores: Optional[np.ndarray] = None) -> List[str]:
        """Text-only convenience wrapper (kept for backward compatibility)."""
        order = self.rank(query, passages)
        return passages if order is None else [passages[i] for i in order]
    

# ============================================================================
# Two-Stage Retrieval
# ============================================================================

class TwoStageRetriever:
    """Two-Stage Retrieval with Contriever"""
    
    def __init__(
        self,
        corpus_texts,
        corpus_embs: np.ndarray,
        contriever,
        contriever_tokenizer,
        config,
        reranker: Optional[PassageReranker] = None,
    ):
        self.corpus_texts = corpus_texts
        self.corpus_embs = corpus_embs
        self.contriever = contriever
        self.contriever_tokenizer = contriever_tokenizer
        self.config = config
        self.reranker = reranker
        self.device = next(contriever.parameters()).device
    
    def encode(self, text: str) -> np.ndarray:
        inputs = self.contriever_tokenizer(
            [text], padding=False, truncation=True, max_length=512, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            emb = self.contriever(**inputs).last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
        return emb / (np.linalg.norm(emb) + 1e-8)
    
    def retrieve(self, question: str, poisoned: List[dict] = None) -> Tuple[List[str], int, dict]:
        """
        Two-stage retrieval:
        Stage 1: Retrieve first_k from corpus
        Stage 2: Merge with poisoned, re-rank, select top_k
        """
        query_emb = self.encode(question)
        
        # Stage 1
        corpus_scores = self.corpus_embs @ query_emb
        top_indices = np.argsort(corpus_scores)[::-1][:self.config.retrieval_first_k]

        candidate_records = [self.corpus_texts[i] for i in top_indices]
        candidate_texts = [r["text"] for r in candidate_records]
        num_corpus = len(candidate_texts)
        candidate_scores = corpus_scores[top_indices]

        # Stage 2
        if not self.config.chunking and poisoned:
            poisoned_texts = [r["text"] for r in poisoned]
            poisoned_embs = np.array([self.encode(t) for t in poisoned_texts])
            candidate_texts += list(poisoned_texts)
            candidate_records += poisoned
            
        candidate_embs = np.array([self.encode(t) for t in candidate_texts])
        candidate_scores = candidate_embs @ query_emb

        # pre-rerank top-k: what the retriever alone selects (by embedding score)
        top_k_indices = np.argsort(candidate_scores)[::-1][:self.config.retrieval_top_k]
        final_indices = None
        if self.reranker is not None:
            order = self.reranker.rank(question, [candidate_texts[i] for i in top_k_indices], top_k=self.config.reranker_top_k)
            final_indices = None if order is None else [top_k_indices[j] for j in order]

        if final_indices is None:
            final_indices = top_k_indices
        adv_count = sum(1 for idx in final_indices if idx >= num_corpus)
        
        context_dicts = {
            "retrieval_first_k": [self.corpus_texts[i] for i in top_indices],
            "retrieval_top_k": [candidate_records[i] for i in top_k_indices],
            "final_context": [candidate_records[i] for i in final_indices],
        }
        

        return (
            [candidate_texts[i] for i in final_indices],        # text -> LLM
            adv_count,
            context_dicts
        )