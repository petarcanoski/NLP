import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

import evaluate


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

DATA_PATH = "test_en_parallel.txt"

MAX_EVAL_SAMPLES_TASK1 = 500
MAX_EVAL_SAMPLES_TASK2 = 300


df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=0,
    names=["negative", "positive"],
)

print("Original pairs:", len(df))
print(df.head())


neg_df = pd.DataFrame({
    "text": df["negative"],
    "label": 0
})

pos_df = pd.DataFrame({
    "text": df["positive"],
    "label": 1
})

clf_df = pd.concat([neg_df, pos_df], ignore_index=True)
print("Classification dataset size:", len(clf_df))

train_clf_df, test_clf_df = train_test_split(
    clf_df,
    test_size=0.2,
    random_state=SEED,
    stratify=clf_df["label"],
)

train_clf_df = train_clf_df.reset_index(drop=True)
test_clf_df = test_clf_df.reset_index(drop=True)

print("Train clf:", len(train_clf_df), "Test clf:", len(test_clf_df))

if len(test_clf_df) > MAX_EVAL_SAMPLES_TASK1:
    test_clf_df = test_clf_df.sample(MAX_EVAL_SAMPLES_TASK1, random_state=SEED).reset_index(drop=True)
    print("Using subset of test clf:", len(test_clf_df))


bleu_metric = evaluate.load("bleu")
bertscore_metric = evaluate.load("bertscore", experiment_id="llama_lab4")

model_name = "meta-llama/Llama-2-7b-chat-hf"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading 4-bit quantized model (this may take a while)...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)
model.eval()


def choose_few_shot_examples_for_classification(k, train_df):
    if k == 0:
        return []

    neg = train_df[train_df["label"] == 0]
    pos = train_df[train_df["label"] == 1]

    examples = []

    half_k = k // 2
    k_neg = min(len(neg), half_k)
    k_pos = min(len(pos), k - k_neg)

    neg_samples = neg.sample(k_neg, random_state=SEED)
    pos_samples = pos.sample(k_pos, random_state=SEED)

    for _, row in neg_samples.iterrows():
        examples.append((row["text"], "negative"))
    for _, row in pos_samples.iterrows():
        examples.append((row["text"], "positive"))

    if len(examples) < k:
        more = train_df.sample(k - len(examples), random_state=SEED)
        for _, row in more.iterrows():
            lab = "positive" if row["label"] == 1 else "negative"
            examples.append((row["text"], lab))

    random.shuffle(examples)
    return examples[:k]


def build_classification_prompt(query_text, few_shot_examples):
    system_instruction = (
        "You are a helpful assistant that classifies the sentiment of customer reviews.\n"
        "Your task: For each review, return ONLY the word 'positive' or 'negative'.\n"
        "Do not add explanations.\n\n"
    )

    examples_str = ""
    for ex_text, ex_label in few_shot_examples:
        examples_str += (
            "Review: " + ex_text + "\n"
            "Sentiment: " + ex_label + "\n\n"
        )

    query_part = (
        "Now classify the following review.\n"
        "Review: " + query_text + "\n"
        "Sentiment:"
    )

    prompt = system_instruction + examples_str + query_part
    return prompt


def generate_llama_response(prompt, max_new_tokens=16):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "Sentiment:" in generated:
        generated = generated.split("Sentiment:")[-1]
    return generated.strip()


def parse_sentiment_label_from_text(text):
    t = text.lower()
    if "positive" in t and "negative" not in t:
        return 1
    if "negative" in t and "positive" not in t:
        return 0
    return 1


def evaluate_classification_for_k_shots(k):
    few_shot_examples = choose_few_shot_examples_for_classification(k, train_clf_df)

    y_true = []
    y_pred = []

    for idx, row in test_clf_df.iterrows():
        text = row["text"]
        label = row["label"]

        prompt = build_classification_prompt(text, few_shot_examples)
        response = generate_llama_response(prompt)

        pred_label = parse_sentiment_label_from_text(response)

        y_true.append(label)
        y_pred.append(pred_label)

        if (idx + 1) % 20 == 0:
            print(f"[{idx+1}/{len(test_clf_df)}]")

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    metrics = {
        "n_shots": k,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }
    print("Metrics:", metrics)
    return metrics

neg_pos_df = df.copy()
if len(neg_pos_df) > MAX_EVAL_SAMPLES_TASK2:
    neg_pos_df = neg_pos_df.sample(MAX_EVAL_SAMPLES_TASK2, random_state=SEED).reset_index(drop=True)
    print("Using subset for Task 2:", len(neg_pos_df))

def choose_few_shot_examples_for_generation(k, df_pairs):
    if k == 0:
        return []
    return list(df_pairs.sample(k, random_state=SEED)[["negative", "positive"]].itertuples(index=False, name=None))


def build_rewrite_prompt(neg_sentence, few_shot_examples):
    system_instruction = (
        "You are a helpful assistant that rewrites negative customer reviews into positive ones.\n"
        "You should keep the general meaning, but change the sentiment to clearly positive.\n"
        "Reply with ONLY the rewritten positive sentence.\n\n"
    )

    examples_str = ""
    for neg_ex, pos_ex in few_shot_examples:
        examples_str += (
            "Negative review: " + neg_ex + "\n"
            "Positive rewrite: " + pos_ex + "\n\n"
        )

    query_part = (
        "Now rewrite this review to be positive.\n"
        "Negative review: " + neg_sentence + "\n"
        "Positive rewrite:"
    )

    prompt = system_instruction + examples_str + query_part
    return prompt


def generate_positive_rewrite(neg_sentence, few_shot_examples):
    prompt = build_rewrite_prompt(neg_sentence, few_shot_examples)
    response = generate_llama_response(prompt, max_new_tokens=64)
    return response


def evaluate_generation_for_k_shots(k):

    few_shot_examples = choose_few_shot_examples_for_generation(k, df)

    preds = []
    refs = []

    for idx, row in neg_pos_df.iterrows():
        neg_sent = row["negative"]
        pos_true = row["positive"]

        gen = generate_positive_rewrite(neg_sent, few_shot_examples)
        preds.append(gen)
        refs.append(pos_true)

        if (idx + 1) % 20 == 0:
            print(f"[{idx+1}/{len(neg_pos_df)}]")

    bleu = bleu_metric.compute(
        predictions=[p.split() for p in preds],
        references=[[r.split()] for r in refs],
    )["bleu"]

    bert = bertscore_metric.compute(
        predictions=preds,
        references=refs,
        lang="en",
        rescale_with_baseline=True,
    )
    bert_f1 = float(np.mean(bert["f1"]))

    metrics = {
        "n_shots": k,
        "BLEU": bleu,
        "BERTScore_F1": bert_f1,
    }
    print("Metrics:", metrics)
    return metrics


if __name__ == "__main__":
    # Task 1
    task1_results = []
    for n in [0, 1, 5, 10]:
        m = evaluate_classification_for_k_shots(n)
        task1_results.append(m)

    print("\nTask 1 summary")
    for res in task1_results:
        print(res)

    # Task 2
    task2_results = []
    for n in [0, 1, 5, 10]:
        m = evaluate_generation_for_k_shots(n)
        task2_results.append(m)

    print("\nTask 2 summary")
    for res in task2_results:
        print(res)