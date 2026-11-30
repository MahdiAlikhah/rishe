"""The hub registry, generated from `src/hub.rs`. Do not edit by hand.

Regenerate with `scripts/gen_hub_registry.py` after changing a Rust table;
`python/tests/test_hub_registry.py` fails when this file is stale.
"""

# (name, url, sha256, filename, size)
MODELS = (
    ("rishe-embed-fa-300-v2", "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/embeddings/rishe-embed-fa-300-v2/rishe-embed-fa-300-v2.rvec", "b870a2d88dc04cadaf117d7fb8aad07264c640293adb8689e69cac3d123a37f1", "rishe-embed-fa-300-v2.rvec", 41849368),
    ("rishe-embed-fa-300", "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/embeddings/rishe-embed-fa-300.vec", "afed6aa266e07745ce7b6b1e2f6600f6f0373dc91e197902d7305e19d2d35bf5", "rishe-embed-fa-300.vec", 135072816),
    ("hazm-fasttext-300", "https://huggingface.co/roshan-research/hazm-word-embedding/resolve/main/fasttext_skipgram_300.vec", "43054876a1a3a62a067ad51304957f5f69fbca1620ca2fe610da6d4c9c8d2d04", "hazm-fasttext-300.vec", 2331119138),
)

# (name, task)
PACKS = (
    ("pos-compact", "pos"),
    ("ner-compact", "ner"),
    ("ezafe-compact", "ezafe"),
    ("depparse-compact", "depparse"),
)

# (name, task, base URL, manifest sha256)
STANDALONE_PACKS = (
    ("rishe-vector-e5-small-fa", "sentence", "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/vector/e5-small-fa", "129737d3fa726182313db093a956e5d062440f414e4125de54c2bfe5c8f4089b"),
    ("rishe-rerank-mmarco-minilmv2", "rerank", "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/rerank/mmarco-minilmv2", "0997d3f3e97c25de266ee4eaf48189aa3ac1a6be4a728e3095b71810552ccb23"),
    ("merged-compact", "merged", "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/merged/merged-compact", "820a5d37fda540eeea672cf7f484b809a4fc696b2440ee0fdf83fc6d98ce60b3"),
)

PACK_BASE = "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main"
PACK_MANIFEST_SHA256 = "60885efc0680a47a3f7efbd3bc699c19766dc33c6b072b44c31086811d43f12e"
PACK_REQUIRED = ("model.onnx", "tokenizer.json", "labels.json")
MANIFEST_SCHEMA = 1
