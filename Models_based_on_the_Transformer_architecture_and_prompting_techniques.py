import numpy as np
import pandas as pd
import torch
import os
import shutil
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    AutoModelForSeq2SeqLM,
    T5Tokenizer,
    T5ForConditionalGeneration,
    pipeline,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

TASK1_EXPERIMENTS = {
    "RoBERTa_LR_2e5_Ep3": {"model_name": "roberta-base", "learning_rate": 2e-5, "epochs": 3},
    "RoBERTa_LR_5e5_Ep2": {"model_name": "roberta-base", "learning_rate": 5e-5, "epochs": 2},
    "DistilBERT_LR_2e5_Ep3": {"model_name": "distilbert-base-uncased", "learning_rate": 2e-5, "epochs": 3},
    "DistilBERT_LR_1e5_Ep4": {"model_name": "distilbert-base-uncased", "learning_rate": 1e-5, "epochs": 4},
}

LABEL2ID = {"positive": 0, "negative": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}



def encode_labels(series):
    return series.map(LABEL2ID).astype(int)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }



class YelpSentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_all_data():
    try:
        train_df = pd.read_csv("balanced_train.csv")
        val_df = pd.read_csv("val_en.txt", sep="\t", names=["Sentence", "Style", "User"])
        test_df = pd.read_csv("test_en.txt", sep="\t", names=["Sentence", "Style", "User"])

        train_df["label"] = encode_labels(train_df["Style"])
        val_df["label"] = encode_labels(val_df["Style"])
        test_df["label"] = encode_labels(test_df["Style"])

        print(f"Data loaded: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        return train_df, val_df, test_df
    except FileNotFoundError as e:
        print(f"Error: Missing required data file. {e}")
        raise

balanced_train, balanced_val, balanced_test = load_all_data()


def tokenize_data(data, tokenizer):
    return tokenizer(
        data["Sentence"].tolist(),
        truncation=True,
        padding=True,
        max_length=128,
    )


def train_sequence_classifier(run_Name, model_name, learning_rate, epochs, train_data, val_data, test_data):
    print(f"\n--- Starting Task 1 Run: {run_Name} ({model_name.split('/')[-1]}) ---")
    output_dir = f"outputs/{run_Name}"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_encodings = tokenize_data(train_data, tokenizer)
    val_encodings = tokenize_data(val_data, tokenizer)
    test_encodings = tokenize_data(test_data, tokenizer)

    train_ds = YelpSentimentDataset(train_encodings, train_data["label"])
    val_ds = YelpSentimentDataset(val_encodings, val_data["label"])
    test_ds = YelpSentimentDataset(test_encodings, test_data["label"])

    _model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="no",
        report_to="none",
        load_best_model_at_end=False,
        logging_steps=200,
    )

    trainer = Trainer(
        model=_model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    test_metrics = trainer.evaluate(test_ds)
    print(f"\n=== Test Metrics for {run_Name} ===")
    print(test_metrics)

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    return test_metrics


_results = {}
for run_name, config in TASK1_EXPERIMENTS.items():
    metrics = train_sequence_classifier(
        run_Name=run_name,
        model_name=config["model_name"],
        learning_rate=config["learning_rate"],
        epochs=config["epochs"],
        train_data=balanced_train,
        val_data=balanced_val,
        test_data=balanced_test
    )
    _results[run_name] = {
        "Model": config["model_name"].split('/')[-1],
        "LR": config["learning_rate"],
        "Epochs": config["epochs"],
        "Accuracy": metrics["eval_accuracy"],
        "F1": metrics["eval_f1"],
    }



balanced_train_small = balanced_train.sample(n=1000, random_state=1).reset_index(drop=True)
zs_sentences = balanced_train_small["Sentence"].tolist()
zs_labels = balanced_train_small["label"].tolist()

few_shot_examples = [
    {"text": "The food was delicious and the service was great.", "label": "positive"},
    {"text": "I will never come back to this place again.", "label": "negative"},
    {"text": "The staff was kind but the meal was awful.", "label": "negative"},
    {"text": "Amazing atmosphere and very friendly waiters.", "label": "positive"},
]


def classify_prompting_metrics(y_True, y_Pred):
    return {
        "accuracy": accuracy_score(y_True, y_Pred),
        "precision": precision_score(y_True, y_Pred, zero_division=0),
        "recall": recall_score(y_True, y_Pred, zero_division=0),
        "f1": f1_score(y_True, y_Pred, zero_division=0),
    }


t5_name = "t5-base"
t5_tokenizer = T5Tokenizer.from_pretrained(t5_name)
t5_model = T5ForConditionalGeneration.from_pretrained(t5_name).to(device)


def run_t5_prompting(sentences, labels, prompt_template_fn, run_Name, max_length=32):
    y_true, y_pred = [], []

    for text in sentences:
        y_true.append(labels[sentences.index(text)])

        prompt = prompt_template_fn(text)

        inputs = t5_tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
        output_ids = t5_model.generate(**inputs, max_length=max_length)
        decoded = t5_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip().lower()

        if "negative" in decoded:
            y_pred.append(1)
        else:
            y_pred.append(0)

    metrics = classify_prompting_metrics(y_true, y_pred)
    print(f"Metrics: {metrics}")
    return metrics


def t5_zero_shot_template(text):
    return (
        "Classify the sentiment of the following review as POSITIVE or NEGATIVE.\n"
        f"Review: {text}\n"
        "Answer with a single word: POSITIVE or NEGATIVE."
    )


def t5_few_shot_template(text):
    examples_Block = "\n".join([f"Review: {ex['text']}\nSentiment: {ex['label'].upper()}" for ex in few_shot_examples])
    return (
        "You are a sentiment classifier.\n\n"
        "Below are some labeled examples:\n"
        f"{examples_Block}\n"
        "Now classify the sentiment of the next review as POSITIVE or NEGATIVE.\n"
        f"Review: {text}\n"
        "Sentiment:"
    )

t5_zero_res = run_t5_prompting(zs_sentences, zs_labels, t5_zero_shot_template, "T5 Zero-Shot")
t5_few_res = run_t5_prompting(zs_sentences, zs_labels, t5_few_shot_template, "T5 Few-Shot")

bart_name = "facebook/bart-large-mnli"
print(f"\n--- BART Run: Zero-Shot (Model: {bart_name}) ---")
bart_classifier = pipeline("zero-shot-classification", model=bart_name, device=0 if torch.cuda.is_available() else -1)

y_true = zs_labels
y_pred = []
candidate_labels = ["positive", "negative"]

for text in zs_sentences:
    out = bart_classifier(text, candidate_labels)
    top_label = out["labels"][0]
    if top_label == "negative":
        y_pred.append(1)
    else:
        y_pred.append(0)

bart_zero_res = classify_prompting_metrics(y_true, y_pred)
print(f"BART zero-shot metrics: {bart_zero_res}")

bart_name_gen = "facebook/bart-large"  # Using a general BART for generation/few-shot
print(f"\n--- BART Run: Few-Shot (Model: {bart_name_gen}) ---")

bart_tok = AutoTokenizer.from_pretrained(bart_name_gen)
bart_model = AutoModelForSeq2SeqLM.from_pretrained(bart_name_gen).to(device)

y_true, y_pred = [], []

for text in zs_sentences:
    y_true.append(zs_labels[zs_sentences.index(text)])

    examples_block = "\n".join([f"Review: {ex['text']}\nSentiment: {ex['label'].upper()}" for ex in few_shot_examples])
    prompt = (
        "Decide if the sentiment of the review is POSITIVE or NEGATIVE.\n\n"
        "Here are some examples:\n"
        f"{examples_block}\n"
        f"Review: {text}\n"
        "Sentiment:"
    )

    inputs = bart_tok(prompt, return_tensors="pt", truncation=True).to(device)
    out_ids = bart_model.generate(**inputs, max_length=64)
    decoded = bart_tok.decode(out_ids[0], skip_special_tokens=True).strip().lower()

    if "negative" in decoded:
        y_pred.append(1)
    else:
        y_pred.append(0)

bart_few_res = classify_prompting_metrics(y_true, y_pred)
print(f"BART few-shot metrics: {bart_few_res}")