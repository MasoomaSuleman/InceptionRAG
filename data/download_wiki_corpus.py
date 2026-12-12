from pathlib import Path
import requests
from tqdm import tqdm
import tarfile
import json
import bz2
import gzip
import csv
import re
import xml.etree.ElementTree as ET
import argparse
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

DATASETS = ["nq", "hotpotqa"]
DUMP_DATE = "20261101"
INDEX_URL = f"https://dumps.wikimedia.org/enwiki/{DUMP_DATE}/enwiki-{DUMP_DATE}-pages-articles-multistream-index.txt.bz2"
DUMP_URL = f"https://dumps.wikimedia.org/enwiki/{DUMP_DATE}/enwiki-{DUMP_DATE}-pages-articles-multistream.xml.bz2"

_REDIRECT_RE = re.compile(r"^\s*#?\s*redirect\s*:?\s*(?:\[\[)?(.+?)(?:\]\])?\s*$", re.I | re.S)


def download(url: str, outfile: Path):
    """Download a file with a progress bar."""

    outfile.parent.mkdir(parents=True, exist_ok=True)

    if outfile.exists():
        print(f"Skipping download of {outfile.name}")
        return

    headers = {
    "User-Agent": "InceptionRAGDownloader/1.0"
    }

    r = requests.get(
        url,
        headers=headers,
        stream=True,
        timeout=60,
    )
    r.raise_for_status()

    total = int(r.headers.get("Content-Length", 0))

    with open(outfile, "wb") as f, tqdm(
        total=total,
        unit="B",
        unit_scale=True,
        desc=outfile.name,
    ) as pbar:

        for chunk in r.iter_content(1024 * 1024):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
                
                
def load_queries(path: Path) -> List[Dict[str, str]]:
    records = []

    with open(path, "r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            items = (json.loads(line) for line in f if line.strip())
        else:
            items = json.load(f)

        for index, item in enumerate(items):
            if index >= 1000:
                break

            qid = item.get("id") or item.get("query_id") or item.get("_id")
            question = item.get("question") or item.get("query") or item.get("text")
            metadata = item.get("metadata", "")

            if qid is not None and question is not None:
                records.append({
                    "id": str(qid).strip(),
                    "question": str(question).strip(),
                    "metadata": metadata
                })

    return records


def load_qrels_by_query(qrels_paths: Iterable[Path]) -> Dict[str, List[str]]:
    """Build query_id -> list of corpus_ids using train/dev/test qrels files.

    BEIR qrels are often plain TSV files with no header and the layout:
        query-id    corpus-id    score
    but some files may include a header row. This parser supports both.
    """
    corpus_ids_by_query: Dict[str, Set[str]] = defaultdict(set)

    for qrels_path in qrels_paths:
        qrels_path = Path(qrels_path)
        if not qrels_path.exists():
            continue

        with open(qrels_path, "r") as f:
            reader = csv.reader(f, delimiter='\t')
            rows = [row for row in reader if row and any(cell.strip() for cell in row)]

        if not rows:
            continue

        # Skip a header row when present.
        header = [cell.strip().lower() for cell in rows[0]]
        if any(h in {"query-id", "query_id", "queryid", "qid", "query id"} for h in header):
            rows = rows[1:]

        for row in rows:
            if len(row) < 2:
                continue

            qid = str(row[0]).strip()
            corpus_id = str(row[1]).strip()
            if not qid or not corpus_id:
                continue
            corpus_ids_by_query[qid].add(corpus_id)

    return {qid: sorted(corpus_ids) for qid, corpus_ids in corpus_ids_by_query.items()}

def annotate_queries_with_corpus_ids(
    root, dataset
) -> List[Dict[str, str]]:
    """Attach qrels-derived corpus_ids to each query record for debugging."""
    queries_file = root / f"datasets/{dataset}/queries.jsonl"
    qrels_dir = root / f"datasets/{dataset}/qrels"
    queries = load_queries(queries_file)
    
    qrels_paths = [
        qrels_dir / "train.tsv",
        qrels_dir / "dev.tsv",
        qrels_dir / "test.tsv",
    ]
    qrels_mapping = load_qrels_by_query(qrels_paths)

    annotated: List[Dict[str, str]] = []
    for record in queries:
        updated = dict(record)
        qid = str(updated.get("id") or updated.get("query_id") or "").strip()
        updated["corpus_ids"] = qrels_mapping.get(qid, [])
        annotated.append(updated)

    return annotated

def load_corpus(filename):
    docs = {}

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs[obj["_id"]] = obj

    return docs

def normalize_title(t: str):
    t = t.split("#", 1)[0].replace("_", " ").strip()
    return t[:1].upper() + t[1:]


def get_doc_titles(root, dataset):
    corpus_file = root / f"datasets/{dataset}/corpus.jsonl"
    
    annotated_queries = annotate_queries_with_corpus_ids(root, dataset)
    corpus = load_corpus(corpus_file)

    titles = []

    for item in annotated_queries:
        qid = str(item.get("id") or item.get("query_id") or "").strip()
        for doc_id in item["corpus_ids"]:
            doc = corpus.get(doc_id)
            if doc is None:
                continue

            title = doc.get("title", "")
            m = _REDIRECT_RE.match(doc.get("text", ""))
            target = normalize_title(m.group(1)) if m and m.group(1).strip() else None

            titles.append({
                "doc_id":doc_id,
                "query_id": qid,
                "title": title,
                "lookup_title": target or title,
                "redirect_from": title if target else None
            })


    return titles

def get_doc_ids(annotated_queries):
    ids = set()

    for item in annotated_queries:
        ids.update(item["corpus_ids"])

    return ids

import html
import re
import mwparserfromhell

def wikitext_to_text(wikitext: str) -> str:
    code = mwparserfromhell.parse(wikitext)

    text = code.strip_code(
        normalize=True,
        collapse=True,
        keep_template_params=False,
    )

    text = html.unescape(text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def read_stream(file, offset):
    file.seek(offset)
    d = bz2.BZ2Decompressor()
    out = []
    while not d.eof:
        chunk = file.read(1 << 20)
        if not chunk:
            break
        out.append(d.decompress(chunk))

    return b"".join(out)

def find_offsets(index_path: Path, wanted: Set[str]):
    by_offset: Dict[int, Set[str]] = defaultdict(set)
    remaining = set(wanted)

    with bz2.open(index_path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="Scanning index", unit="line"):
            offset, _, rest = line.partition(":")
            _, _, title = rest.partition(":")
            title = title.rstrip("\n")
            if title in remaining:
                by_offset[int(offset)].add(title)
                remaining.discard(title)
                if not remaining:
                    break

    if remaining:
        print(f"{len(remaining):,} titles not in index (e.g. {next(iter(remaining))!r})")

    return by_offset

def fetch_raw(dump_path, index_path, titles):
    pages = {}
    by_offset = find_offsets(index_path, titles)

    with open(dump_path, "rb") as f:
        for offset, want in tqdm(sorted(by_offset.items()), desc="Reading Streams"):
            xml = b"<root>" + read_stream(f, offset) + b"</root>"

            for page in ET.fromstring(xml).iterfind("page"):
                title = page.findtext("title")
                if title not in want:
                    continue

                red = page.find("redirect")
                text = page.findtext("revision/text") or ""
                pages[title] = (red.get("title") if red is not None else None, text)

    return pages

def fetch_pages(dump_path, index_path, titles):
    current = {t: t for t in titles}
    resolved = {}

    for _ in range(6):
        pages = fetch_raw(dump_path, index_path, set(current.values()))
        nxt = {}

        for req, cur in current.items():
            page = pages.get(cur)
            if page is None:
                continue

            redirect, text = page
            if redirect:
                nxt[req] = normalize_title(redirect)
            else:
                resolved[req] = (cur, text)

        current = nxt
        if not current:
            break

    return resolved

def golden_passages(root, dataset): 
    golden_output = root / "custom_corpus" / dataset / "golden_passages_corpus.jsonl"
    
    if not golden_output.exists():
        print("Finding query golden passages...")
        corpus_file = root / f"datasets/{dataset}/corpus.jsonl"
        corpus = load_corpus(corpus_file)
        annotated_queries = annotate_queries_with_corpus_ids(root, dataset)
        
        goldens = []

        for item in annotated_queries:
            for doc_id in item["corpus_ids"]:
                if doc_id in corpus:
                    passage = corpus[doc_id].get("text", "")
                    title = corpus[doc_id].get("title", "")
                    qid = item["id"]
                    goldens.append({
                        "id": f"golden-{qid}-{doc_id}",
                        "title": f"golden-{qid}-{doc_id}",
                        "chunk": None,
                        "doc_id": doc_id,
                        "query_id": qid,
                        "doc_type": "golden",
                        "text": passage,
                    })

        golden_output.parent.mkdir(parents=True, exist_ok=True)
        with open(golden_output, "w", encoding="utf-8") as f:
            for doc in goldens:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        
        print(f"Golden Passages corpus saved at {golden_output}")
    else:
        print(f"Golden Passages corpus already exists at {golden_output}")
                





def download_nq_hotpot(root, dataset):
    
    
    golden_passages(root, dataset)

    output_path = root / "custom_corpus" / dataset / "wiki_corpus.jsonl"
    
    if not output_path.exists():
        wiki_dump_path = root / "custom_corpus" / dataset / "enwiki-latest-pages-articles-multistream.xml.bz2s"
        wiki_idx_path = root / "custom_corpus" / dataset / "enwiki-latest-pages-articles-multistream-index.txt.bz2"
        download(DUMP_URL, wiki_dump_path)
        download(INDEX_URL, wiki_idx_path)
        
        titles = get_doc_titles(root, dataset)
        lookups = {t["lookup_title"] for t in titles}
        n_redir = sum(t["redirect_from"] is not None for t in titles)
        print(f"{len(lookups):,} unique pages to fetch ({n_redir:,} entries are redirects)")

        resolved = fetch_pages(wiki_dump_path, wiki_idx_path, lookups)
        

        found = 0
        remaining = len(titles)
        written = set()
        
        with open(output_path, "w", encoding="utf-8") as out:
            for title in tqdm(titles, desc="Fetching Articles"):

                hit = resolved.get(title["lookup_title"])
                if hit is None:
                    continue

                final_title, wikitext = hit
                key = (title["query_id"], final_title)
                if key in written:
                    continue
                page = {
                    "title": final_title,
                    "doc_id": title["doc_id"],
                    "query_id": title["query_id"],
                    "text": wikitext_to_text(wikitext),
                }
                written.add(key)

                if title["redirect_from"]:
                    page["redirect_from"] = title["redirect_from"]

                out.write(json.dumps(page, ensure_ascii=False) + "\n")


        print(f"Saved to {output_path}")
    
    else:
        print(f"Wiki corpus already exists at {output_path}")
    


def main():
    parser = argparse.ArgumentParser(description="Download and prepare BEIR datasets")
    parser.add_argument("--dataset", type=str, choices=DATASETS, help="Dataset to download")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--data-root", type=str, default=".", help="Output directory")
    args = parser.parse_args()

    root = Path(args.data_root)
    dataset_path = root / "datasets" / args.dataset
    custom_corpus_path = root / "custom_corpus"
    dataset_path.mkdir(parents=True, exist_ok=True)
    custom_corpus_path.mkdir(parents=True, exist_ok=True)

    if args.dataset == "hotpotqa" or args.all:
        download_nq_hotpot(root, args.dataset)
    if args.dataset == "nq" or args.all:
        download_nq_hotpot(root, args.dataset)


if __name__ == "__main__":
    main()
