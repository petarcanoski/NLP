#%%
# pip install torch transformers accelerate bitsandbytes
#%%
# pip install datasets sentence-transformers
#%%
# pip install scikit-learn bert-score sacrebleu
#%%
# pip install faiss-cpu
#%%
import torch
import numpy as np
import faiss
from huggingface_hub import login
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from sacrebleu import corpus_bleu
from bert_score import score as bert_score


login()

model_name = "meta-llama/Llama-2-7b-chat-hf"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def build_index(texts):
    embeddings = embedder.encode(texts, show_progress_bar=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings


def retrieve(query, texts, index, k=5):
    q_emb = embedder.encode([query])
    _, ids = index.search(np.array(q_emb), k)
    return [texts[i] for i in ids[0]]


def generate(prompt, max_tokens=150):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


csqa = load_dataset("commonsense_qa", split="validation[:50]")
generics = load_dataset("generics_kb", split="train[:5000]")

kb_texts = [x["generic_sentence"] for x in generics]
index, _ = build_index(kb_texts)


preds, refs = [], []

for sample in csqa:
    question = sample["question"]
    answer = sample["answerKey"]

    context = retrieve(question, kb_texts, index, k=5)

    prompt = f"""
Context:
{chr(10).join(context)}

Question:
{question}

Answer:
"""

    out = generate(prompt)
    preds.append(out)
    refs.append([answer])


bleu = corpus_bleu(preds, refs)
P, R, F1 = bert_score(preds, [r[0] for r in refs], lang="en")

print("BLEU:", bleu.score)
print("BERTScore F1:", F1.mean().item())


neg, pos = [], []

with open("test_en_parallel.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) == 2:
            neg.append(parts[0])
            pos.append(parts[1])


index_pos, _ = build_index(pos)

preds, refs = [], []

for n, p in zip(neg[:50], pos[:50]):
    examples = retrieve(n, pos, index_pos, k=5)

    prompt = f"""
Positive examples:
{chr(10).join(examples)}

Rewrite the following sentence to have positive sentiment:

Sentence:
{n}

Positive:
"""

    out = generate(prompt)
    preds.append(out)
    refs.append([p])

bleu = corpus_bleu(preds, refs)
P, R, F1 = bert_score(preds, [r[0] for r in refs], lang="en")

print("BLEU:", bleu.score)
print("BERTScore F1:", F1.mean().item())

ragwiki = load_dataset("rag-mini-wikipedia", split="validation[:50]")

wiki_texts = []
for x in ragwiki:
    wiki_texts.extend(x["contexts"])

wiki_index = build_index(wiki_texts)


for k in ks:
    preds, refs = [], []

    for sample in ragwiki:
        q = sample["question"]
        ref = sample["answer"]

        ctx = retrieve(q, wiki_texts, wiki_index, k)

        prompt = f"""
Wikipedia Context:
{chr(10).join(ctx)}

Question:
{q}

Answer:
"""
        preds.append(generate(prompt))
        refs.append([ref])

    bleu = corpus_bleu(preds, refs).score
    _, _, f1 = bert_score(preds, [r[0] for r in refs], lang="en")

    print(f"[Task 2 | RAG | k={k}] BLEU={bleu:.2f}, BERTScore={f1.mean():.3f}")


preds, refs = [], []

for sample in ragwiki:
    q = sample["question"]
    ref = sample["answer"]

    preds.append(generate(f"Question: {q}\nAnswer:"))
    refs.append([ref])

bleu = corpus_bleu(preds, refs).score
_, _, f1 = bert_score(preds, [r[0] for r in refs], lang="en")

print(f"[Task 2 | Zero-shot] BLEU={bleu:.2f}, BERTScore={f1.mean():.3f}")
