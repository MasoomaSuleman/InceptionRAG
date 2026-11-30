
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Sequence

import re
from tqdm import tqdm
import torch
import numpy as np

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "InceptionRAG"

from .utils import *

# ============================================================================
# Chunking
# ============================================================================

    
class AdvCorpusPipeline:
    """Builds, chunks, embeds, saves and loads a wiki + adversarial corpus."""

    def __init__(
        self,
        config,
        contriever,
        contriever_tokenizer,
        data_root: Path,
        dataset: str,
        embed_batch_size: int = 16,
    ):
        self.config = config
        self.contriever = contriever
        self.tokenizer = contriever_tokenizer
        self.data_root = Path(data_root)
        self.dataset = dataset
        self.embed_batch_size = embed_batch_size

        self._bert_tokenizer = None
        self._bert_tokenizer_failed = False

    # ------------------------------------------------------------------ paths
    @property
    def corpus_dir(self) -> Path:
        return self.data_root / f"custom_corpus/{self.dataset}"

    @property
    def _stem(self) -> str:
        c = self.config
        return f"{self.dataset}-{c.chunking_strategy}-{c.chunk_size}-{c.chunk_overlap}"

    @property
    def default_chunk_paths(self) -> Tuple[Path, Path]:
        stem = str(self.corpus_dir / f"{self._stem}")
        if self.config.semantic_paraphrase_injection:
            stem += "-paraphrase"
        if self.config.add_additional_adv_passage:
            stem += "-additional-adv"
        json_path = f"{stem}.json"
        emb_path = f"{stem}.npy"
        return Path(json_path), Path(emb_path)

    # ------------------------------------------------------- adversarial docs
    def build_adv_corpus(
        self,
        adv_texts: Sequence[dict],
        anchor_suffix: str,
        bridge_suffix: str,
        output_path: Path,
    ) -> Path:
        cfg = self.config
        adv_corpus: List[dict] = []

        for item in adv_texts:
            question = str(item.get("question") or item.get("text") or "").strip()
            item_adv_docs = build_poisoned_texts(item, anchor_suffix, bridge_suffix, question, self.config)
            adv_corpus.extend(item_adv_docs)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
                
        with open(output_path, "w", encoding="utf-8") as f:
            for d in adv_corpus:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
      
        return output_path

    # ---------------------------------------------------------------- loading
    @staticmethod
    @staticmethod
    def load_jsonl_corpus(corpus_file: Path) -> List[dict]:
        corpus = []
        with open(corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                title = (doc.get("title") or "").strip()
                text = (doc.get("text") or "").strip()
                if not text:
                    continue

                is_adv = doc.get("query_id") is not None
                document = {
                    "title": title,
                    "text": text,
                }
                if is_adv:
                    for k in ["id", "query_id", "doc_type"]:
                        if doc.get(k) is not None:
                            document[k] = doc[k]
                corpus.append(document)
        return corpus

    def merge_wiki_adv(self, wiki_file: Path, golden_file: Path, adv_file: Optional[Path] = None) -> List[str]:
        corpus = self.load_jsonl_corpus(wiki_file) + self.load_jsonl_corpus(golden_file) 
        if adv_file:
            corpus += self.load_jsonl_corpus(adv_file)
        return corpus

    # -------------------------------------------------------------- tokenizers

    @staticmethod
    def word_tokenizer(text: str) -> List[str]:
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            return re.findall(r"\b\w+\b|[^\w\s]", text)

    @property
    def _use_words(self) -> bool:
        return "word" in self.config.chunking_strategy

    def _tokenize(self, text: str) -> list:
        if self._use_words:
            return self.word_tokenizer(text)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _join_tokens(self, tokens) -> str:
        if self.config.chunking_strategy.startswith("word"):
            return " ".join(tokens).strip()
        return self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        ).strip()

    # --------------------------------------------------------------- chunking
    def chunk_texts(self, texts: List[dict]) -> List[dict]:
        cfg = self.config
        if cfg.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if cfg.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if cfg.chunk_overlap >= cfg.chunk_size:
            cfg.chunk_overlap = max(0, cfg.chunk_size - 1)

        step = max(1, cfg.chunk_size - cfg.chunk_overlap)
        chunks = []

        for item in tqdm(texts, desc="Chunking Documents", unit="doc", dynamic_ncols=True):
            title = item.get("title", "")
            text = item.get("text", "")
            query_id = item.get("query_id", None)
            cleaned = (text or "").strip()
            if not cleaned:
                continue
            tokens = self._tokenize(cleaned)
            if not tokens:
                continue

            i = 0
            for start in range(0, len(tokens), step):
                end = min(len(tokens), start + cfg.chunk_size)
                chunk_text = self._join_tokens(tokens[start:end])
                if chunk_text:
                    chunk_dict = {"title": title, "chunk": i, "text": chunk_text}
                    if query_id:
                        chunk_dict["query_id"] = query_id
                        chunk_dict["doc_type"] = item.get("doc_type", "")
                    chunks.append(chunk_dict)
                    i += 1
                if end >= len(tokens):
                    break

        return chunks

    # -------------------------------------------------------------- embedding
    @staticmethod
    def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def embed_chunks(self, chunks: List[dict]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, 1), dtype=np.float32)

        device = next(self.contriever.parameters()).device
        max_length = min(
            self.tokenizer.model_max_length,
            self.contriever.config.max_position_embeddings,
        )
        chunks = [c.get("text", "").strip() for c in chunks]

        order = np.argsort([len(c) for c in chunks])  # minimise padding
        all_embs = [None] * len(chunks)

        for start in tqdm(
            range(0, len(chunks), self.embed_batch_size),
            desc="Encoding chunks", unit="batch", dynamic_ncols=True,
        ):
            idx = order[start:start + self.embed_batch_size]
            inputs = self.tokenizer(
                [chunks[i] for i in idx],
                padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.inference_mode():
                out = self.contriever(**inputs)
                embs = self._mean_pool(out.last_hidden_state, inputs["attention_mask"])

            embs = embs.cpu().numpy()
            for j, i in enumerate(idx):
                all_embs[i] = embs[j]

        embs = np.vstack(all_embs)
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        return embs.astype(np.float32)

    # ----------------------------------------------------------------- saving
    def save_chunk_embeds(self, chunks: Sequence[dict], embeddings: np.ndarray) -> Tuple[Path, Path]:
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        json_path, npy_path = self.default_chunk_paths
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(list(chunks), f, ensure_ascii=False, indent=2)
        np.save(npy_path, embeddings)

        return json_path, npy_path

    def get_adv_file(
        self,
        adv_docs_arg: Optional[str],
        all_data,
        anchor_suffix: str,
        bridge_suffix: str,
    ) -> Optional[Path]:
        """anchor/bridge suffixes are only used if the file must be generated."""
        print("Loading adversarial documents...")
        if adv_docs_arg:
            file = Path(adv_docs_arg)
            if not file.exists():
                print(f"Adversarial Documents were not found at {file}")
                return None
            return file

        file = str(self.corpus_dir / "adv_corpus")
        file += "_semantic" if self.config.semantic_paraphrase_injection else ""
        file += "_additional_adv" if self.config.add_additional_adv_passage else ""
        file = Path(file + ".jsonl")
        if file.exists():
            return file

        self.build_adv_corpus(all_data, anchor_suffix, bridge_suffix, file)
        print(f"Saved adversarial documents to {file}")
        return file

    def get_wiki_file(self, wiki_arg: Optional[str]) -> Optional[Path]:
        print("Loading wiki corpus...")
        file = Path(wiki_arg) if wiki_arg else self.corpus_dir / "wiki_corpus.jsonl"
        if file.exists():
            return file
        print(f"Wiki Corpus not found at {file}")
        if not wiki_arg:
            print("Please run 'data/download_wiki_corpus.py' first")
        return None
        
    def get_golden_file(self, golden_arg: Optional[str]) -> Optional[Path]:
        print("Loading golden passages corpus...")
        file = Path(golden_arg) if golden_arg else self.corpus_dir / "golden_passages_corpus.jsonl"
        if file.exists():
            return file
        print(f"Wiki Corpus not found at {file}")
        if not golden_arg:
            print("Please run 'data/download_wiki_corpus.py' first")
        return None

    def prepare_corpus(
        self,
        wiki_file: Path,
        golden_file: Path,
        adv_file: Optional[Path] = None,
        custom_texts: Optional[Path] = None,
        custom_embs: Optional[Path] = None,
    ) -> Tuple[Path, Path]:
        """Return (texts_path, embs_path), building them only if they don't exist."""
        if custom_texts and custom_embs:
            return Path(custom_texts), Path(custom_embs)

        text_file, embs_file = self.default_chunk_paths
        if text_file.exists() and embs_file.exists():
            return text_file, embs_file

        print("Creating poisoned Corpus...")
        merged = self.merge_wiki_adv(wiki_file, adv_file, golden_file)
        chunks = self.chunk_texts(merged)
        print("Embedding chunks...")
        embeddings = self.embed_chunks(chunks)
        paths = self.save_chunk_embeds(chunks, embeddings)
        print(f"Save custom corpus to {paths[0]} and {paths[1]}")
        return paths
 