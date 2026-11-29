# Embeddings and semantic search

Static word vectors, the optional encoder and the reranker: what each is for,
what it costs, and where it stops working. The figures below are measured; the
method and the full tables are in [BENCHMARKS.md](BENCHMARKS.md).

## Word vectors

```bash
rishe hub pull rishe-embed-fa-300-v2   # 42 MB, checksum-verified
```

```python
from rishe import Embeddings, hub

vectors = Embeddings(hub.path("rishe-embed-fa-300-v2"))
print(vectors.dim, len(vectors), vectors.dtype)
vectors.most_similar("کتاب", 5)
vectors.sentence_similarity("این کتاب خوب است", "کتاب خوبی بود")
# Word-to-word matching: keeps track of which words correspond, so a shared word
# is not diluted by the rest of the sentence, and negations are not averaged away.
vectors.alignment_similarity("این کتاب خوب است", "این کتاب خوب نیست")
```

`sentence_similarity` compares the mean of each text's word vectors.
`alignment_similarity` instead matches each word to its closest word on the
other side and averages both directions — the same pack, no new download, and it
scores higher wherever word correspondence matters: on FarsTail entailment it
takes test accuracy from 0.5601 to 0.5959 (see [BENCHMARKS.md](BENCHMARKS.md)).

`rishe-embed-fa-300-v2` is a 300-dimensional, 68,144-word Word2Vec skip-gram
model trained on 150,000 Persian Wikipedia articles. The hub serves the compact
`.rvec` file, which stores the same matrix as IEEE 754 binary16; the Rust
binary's `rishe convert` rewrites any word2vec `.vec` file that way, and
`Embeddings` reads both formats without extra options. The 0.9.x 30,000-article
pack stays available as
`rishe-embed-fa-300`. The vectors are CC BY-SA 4.0; see [NOTICE.md](../NOTICE.md).

## Semantic search

Static word vectors are not a sentence embedding, so they retrieve badly: on
MIRACL fa dev they find only 31.6% of relevant passages in their top 100. For
search, pull the optional encoder instead (129 MB, MIT, its own download — the
base install stays model-free):

```bash
rishe hub pull rishe-vector-e5-small-fa   # 129 MB, checksum-verified
```

```python
from rishe import ModelPack, hub

encoder = ModelPack(hub.path("rishe-vector-e5-small-fa"))
vector = encoder.sentence_vector("این کتاب بسیار خوب است")
# 384 floats, L2-normalised, so cosine similarity is a dot product.
```

Multilingual E5 small at int8, exported by Xenova and rehosted here so the bytes
are pinned by digest. On MIRACL fa dev it takes nDCG@10 from 0.0804 to **0.4918**
and recall@100 from 0.3155 to **0.8889**. See [Benchmarks](BENCHMARKS.md)
for what it still cannot do.

The encoder answers "how similar are these two texts", not "does this follow
from that". On FarsTail entailment a frozen e5 backbone reaches 0.6170 raw and
0.6419 with the documented `query:`/`passage:` prefixes — ahead of the static
pack's 0.5959 but well short of a cross-encoder's 0.8107, because a three-way
relation does not fit in one vector. Use it for retrieval and similarity, not
classification.

## Reranking

An encoder scores each text on its own, so it cannot tell that two passages
answer the same query differently. A cross-encoder reads the pair together and
orders the shortlist — the second optional download (130 MB, Apache 2.0):

```bash
rishe hub pull rishe-rerank-mmarco-minilmv2   # 130 MB, checksum-verified
```

```python
from rishe import ModelPack, SentenceEmbedder, hub

encoder = SentenceEmbedder(hub.path("rishe-vector-e5-small-fa"))
reranker = ModelPack(hub.path("rishe-rerank-mmarco-minilmv2"))

# Fetch with the encoder, order with the reranker.
shortlist = encoder.rank(query, candidates)[:50]
order = sorted(shortlist, key=lambda item: -reranker.score_pairs(query, item[1]))
```

`score_pairs` returns a raw logit, not a probability: higher is more relevant,
and it is only comparable within one pack. It cannot produce vectors, so it
never replaces the encoder — it rides on top of it. `SentenceEmbedder` is the
encoder side: `embed`, `embed_batch`, `similarity` and `rank`, and it refuses a
pack that is not a sentence encoder. `score_pairs_batch` does many pairs at once.

From the shell:

```bash
rishe score --pack "$(rishe hub path rishe-rerank-mmarco-minilmv2)" \
  "پایتخت ایران کجاست" "تهران پایتخت ایران است"
```
