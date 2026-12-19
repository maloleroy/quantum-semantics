# Corpora and tokenization

Two connected-article corpora are supported via `qcse prepare --data`:

- Simple English Wikipedia (`data/simple-wikipedia-20231101`): 241,787 articles
  (193,927 train, 23,956 validation, 23,904 test). See
  [download instructions](../data/simple-wikipedia-20231101/README.md).
- WikiText-2 Raw (`data/wikitext-2-raw-v1`): 751 official articles (629 train,
  60 validation, 62 test). See
  [download instructions](../data/wikitext-2-raw-v1/README.md).

Plain sentence-per-line CSV/text files (such as Tatoeba) are also supported for
small word-level benchmarks. Bulk source files are gitignored; manifests and
reproducible download instructions are tracked in `data/`.

## Preparation guarantees

- Context stops at article or sentence boundaries; the first token is never
  predicted and there is no EOS token.
- Normalized exact duplicates are kept in the same partition and bootstrap
  group; cross-partition duplicate articles raise an error.
- Tokenizers, vocabularies, unigram counts, and bigram transition matrices are
  fitted exclusively on all training articles, independently of `--train-limit`.

## Tokenization findings

At $V=512$ on full validation splits:
- Word tokenization maps 41.77% of Simple English targets and 40.93% of
  WikiText-2 targets to `<unk>`.
- `byte-bpe` preserves every UTF-8 byte with 0% UNK, at 64.03 (Simple English)
  and 62.68 (WikiText-2) tokens per 100 bytes. However, splitting whitespace
  into separate chunks makes standalone spaces 30–42% of all targets, allowing a
  constant always-space predictor to beat quantum models on aggregate sampling
  success.

On normalized Simple English paragraphs ([simple-tokenizer-rates.csv](experiments/simple-tokenizer-rates.csv)),
whitespace-aware BPE (absorbing a leading space into the following word/subword)
reduces standalone spaces to 2.67% and compresses prose to 43.63 ($V=512$) and
37.86 ($V=1024$) tokens per 100 bytes. Future benchmarks should prefer
whitespace-aware tokenization and always report non-whitespace metrics
separately.
