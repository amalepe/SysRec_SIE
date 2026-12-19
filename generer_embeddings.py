import csv
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

root = Path(__file__).resolve().parent

with (root / "catalogue.csv").open(encoding="utf-8") as f:
    items = list(csv.DictReader(f))

textes = [
    r["theme"] + " " + r["title"] + " " + r["lesson"]
    for r in items
]

modele = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

embeddings = modele.encode(
    textes, normalize_embeddings=True
)

np.savez(
    root / "embeddings.npz",
    ids=[r["id"] for r in items],
    embeddings=embeddings
)

print("Dimensions :", embeddings.shape)
print("Embeddings enregistrés.")