#!/usr/bin/env python3
with open(p, 'rb') as f:
chunk = f.read(2048)
if b'\0' in chunk:
return False
# heuristic: contains many printable ascii
text_chars = bytearray({7,8,9,10,12,13,27} | set(range(0x20,0x7f)))
if bool(chunk.translate(None, text_chars)):
return False
return True
except Exception:
return False

def build_index(self, use_embeddings: bool = True, model_name: str = 'all-MiniLM-L6-v2'):
"""Build a knowledge index for text files in the dataset.

If sentence-transformers is available and use_embeddings=True, use it.
Otherwise fall back to TF-IDF.
"""
texts = []
ids = []
file_map = []
for p in tqdm(list(self.root.rglob('*'))):
if p.is_file() and self.META_DIRNAME not in p.parts:
rel = p.relative_to(self.root).as_posix()
if self._is_text_file(p):
txt = read_text_file(p)
if txt.strip():
texts.append(txt)
ids.append(rel)
file_map.append(rel)
self._ids = ids
self._docs = texts
index_meta = {'count': len(texts), 'created_at': time.time(), 'method': None}
if use_embeddings and _has_transformers and len(texts) > 0:
index_meta['method'] = 'embeddings'
model = SentenceTransformer(model_name)
emb = model.encode(texts, show_progress_bar=False)
if np is not None:
emb = np.asarray(emb, dtype='float32')
# save embeddings
try:
if np is not None:
np.savez(self.embeddings_file, emb=emb, ids=np.array(ids))
else:
# fallback json
with open(self.embeddings_file.with_suffix('.json'), 'w') as f:
json.dump({'ids': ids}, f)
except Exception:
pass
self._emb_matrix = emb
# optionally build a faiss index
if _has_faiss and np is not None:
dim = emb.shape[1]
index = faiss.IndexFlatIP(dim)
faiss.normalize_L2(emb)
index.add(emb)
self._index = index
else:
self._index = None
else:
index_meta['method'] = 'tfidf_fallback'
