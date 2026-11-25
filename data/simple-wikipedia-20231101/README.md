# Simple English Wikipedia, 2023-11-01

The [pinned Wikimedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple)
contains cleaned, full articles in a single upstream split. The local export
samples 10,000 articles by SHA-256 rank of page ID, independent of upstream row
order. This keeps preparation on the scale of WikiText-2 without requiring a
new runtime dependency. Article bodies retain their original text, and records
include page IDs, titles and URLs for attribution to Wikipedia contributors.
See the [upstream dataset card](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md)
for licensing and extraction details.

The export assigns entire articles to approximately 80% train, 10% validation
and 10% test by hashing their normalized word sequence. Duplicate normalized
articles always share a split. Preparation verifies this and learns the
vocabulary, BPE merges and count statistics from training articles only.

From the repository root, download and export the snapshot with:

```bash
uv run --with pyarrow==26.0.0 python - <<'PY'
import hashlib
import heapq
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data import tokenize

root = Path("data/simple-wikipedia-20231101")
url = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
    "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/"
    "20231101.simple/train-00000-of-00001.parquet"
)
sha256 = "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"
parquet = root / "source.parquet"
download = parquet if parquet.exists() else parquet.with_suffix(".parquet.part")
if not parquet.exists():
    urlretrieve(url, download)
with download.open("rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch: {download}")
if download != parquet:
    download.replace(parquet)

articles = pq.ParquetFile(parquet)
ids = articles.read(columns=["id"])["id"].to_pylist()
ranks = {page_id: hashlib.sha256(page_id.encode()).digest() for page_id in ids}
selected = pa.array(heapq.nsmallest(10_000, ids, key=lambda page_id: (ranks[page_id], page_id)))
splits = {"train": [], "validation": [], "test": []}
for batch in articles.iter_batches(batch_size=2048):
    matching = batch.filter(pc.is_in(batch.column("id"), value_set=selected))
    for row in matching.to_pylist():
        if row["text"].strip():
            normalized = " ".join(tokenize(row["text"])).encode()
            bucket = int.from_bytes(hashlib.sha256(normalized).digest()[:8], "big") % 10
            split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
            splits[split].append(row)
for split, rows in splits.items():
    path = root / f"{split}.jsonl"
    temporary = path.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8", newline="\n") as target:
        for row in sorted(rows, key=lambda row: (ranks[row["id"]], row["id"])):
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    print(f"{len(rows):,} articles in {path}")
PY
```

Pass this directory to `qcse prepare --data` for either `--tokenizer byte-bpe`
or `--tokenizer words`. The Parquet and JSONL files are ignored by Git. Only the
three JSONL files are needed for preparation once they have been exported.
