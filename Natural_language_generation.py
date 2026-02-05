import random
import numpy as np
import pandas as pd
import torch

from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

import evaluate

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device)

DATA_PATH = "test_en_parallel.txt"


df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=0,
    names=["negative", "positive"],
)

train_df, val_df = train_test_split(df, test_size=0.1, random_state=SEED)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("Train samples:", len(train_df))
print("Val samples:", len(val_df))



bleu_metric = evaluate.load("bleu")
bert_score_metrics = evaluate.load("bertscore")
accuracy_metric = evaluate.load("accuracy")


def make_seq2seq_dataset(
    train_df,
    val_df,
    tokenizer,
    source_col,
    target_col,
    max_source_length=128,
    max_target_length=64,
):
    train_ds = Dataset.from_pandas(train_df[[source_col, target_col]])
    val_ds   = Dataset.from_pandas(val_df[[source_col, target_col]])

    def preprocess(examples):
        inputs = examples[source_col]
        targets = examples[target_col]

        model_inputs = tokenizer(
            inputs,
            truncation=True,
            max_length=max_source_length,
        )

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets,
                truncation=True,
                max_length=max_target_length,
            )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tokenized_val = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    return DatasetDict({
        "train": tokenized_train,
        "validation": tokenized_val,
    })


def compute_gen_metrics(trainer, raw_df, tokenizer):
    eval_ds = trainer.eval_dataset

    outputs = trainer.predict(eval_ds)
    pred_ids = outputs.predictions
    label_ids = outputs.label_ids

    predictions = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)

    label_ids[label_ids == -100] = tokenizer.pad_token_id
    refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    bleu = bleu_metric.compute(
        predictions=[p.split() for p in predictions],
        references=[[r.split()] for r in refs]
    )

    bert = bert_score_metrics.compute(
        predictions=predictions,
        references=refs,
        lang="en",
        rescale_with_baseline=True,
    )

    bert_f1 = float(np.mean(bert["f1"]))

    return {
        "BLEU": bleu["bleu"],
        "BERTScore-F1": bert_f1,
    }


# TASK 1

task1_train = train_df.copy()
task1_val   = val_df.copy()

task1_train["input_text"]  = "negative: " + task1_train["negative"]
task1_train["target_text"] = task1_train["positive"]
task1_val["input_text"]    = "negative: " + task1_val["negative"]
task1_val["target_text"]   = task1_val["positive"]


def train_task1_model(model_name, lr, epochs):
    print(f"\n=== TRAIN TASK 1 MODEL: {model_name} (lr={lr}, epochs={epochs}) ===")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    dataset = make_seq2seq_dataset(
        task1_train, task1_val,
        tokenizer,
        "input_text",
        "target_text",
        64,
        64,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model)

    args = TrainingArguments(
        output_dir=f"task1_{model_name.replace('/', '_')}_lr{lr}_ep{epochs}",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=lr,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        logging_steps=50,
        predict_with_generate=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_strategy="epoch",
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
    )

    trainer.train()
    metrics = compute_gen_metrics(trainer, task1_val, tokenizer)

    print(metrics)
    return metrics


# TASK 2

def make_instruction_df(train_df, val_df):
    def prompt(x):
        return (
            "Instruction: Rewrite the following review into positive sentiment.\n"
            f"Input: {x}\nOutput:"
        )

    train = pd.DataFrame()
    val   = pd.DataFrame()

    train["input_text"]  = train_df["negative"].apply(prompt)
    train["target_text"] = train_df["positive"]

    val["input_text"]    = val_df["negative"].apply(prompt)
    val["target_text"]   = val_df["positive"]

    return train, val


task2_train, task2_val = make_instruction_df(train_df, val_df)


def train_task2(model_name, lr, epochs):
    print(f"\n=== TRAIN TASK 2 INSTRUCTION MODEL: {model_name} ===")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    dataset = make_seq2seq_dataset(
        task2_train, task2_val,
        tokenizer,
        "input_text",
        "target_text",
        128,
        64,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model)

    args = TrainingArguments(
        output_dir=f"task2_{model_name.replace('/', '_')}_lr{lr}_ep{epochs}",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=lr,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        logging_steps=50,
        predict_with_generate=True,
        load_best_model_at_end=True,
        save_strategy="epoch",
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
    )

    trainer.train()
    metrics = compute_gen_metrics(trainer, task2_val, tokenizer)

    print(metrics)
    return metrics


#TASK 3

def build_multitask_df(train_df, val_df):

    def rewrite_prompt(x):
        return (
            "Task: rewrite to positive sentiment.\n"
            f"Input: {x}\nOutput:"
        )

    rewrite_train = pd.DataFrame()
    rewrite_train["input_text"]  = train_df["negative"].apply(rewrite_prompt)
    rewrite_train["target_text"] = train_df["positive"]

    rewrite_val = pd.DataFrame()
    rewrite_val["input_text"]  = val_df["negative"].apply(rewrite_prompt)
    rewrite_val["target_text"] = val_df["positive"]

    def class_prompt(x):
        return (
            "Task: sentiment classification. Answer: positive or negative.\n"
            f"Input: {x}\nLabel:"
        )

    neg_train = pd.DataFrame()
    pos_train = pd.DataFrame()
    neg_val   = pd.DataFrame()
    pos_val   = pd.DataFrame()

    neg_train["input_text"]  = train_df["negative"].apply(class_prompt)
    neg_train["target_text"] = "negative"

    pos_train["input_text"]  = train_df["positive"].apply(class_prompt)
    pos_train["target_text"] = "positive"

    neg_val["input_text"]  = val_df["negative"].apply(class_prompt)
    neg_val["target_text"] = "negative"

    pos_val["input_text"]  = val_df["positive"].apply(class_prompt)
    pos_val["target_text"] = "positive"

    multi_train = pd.concat([rewrite_train, neg_train, pos_train], ignore_index=True)
    multi_val   = pd.concat([rewrite_val, neg_val, pos_val], ignore_index=True)

    return multi_train, multi_val


multi_train_df, multi_val_df = build_multitask_df(train_df, val_df)


def train_task3(model_name, lr, epochs):
    print(f"\n=== TRAIN TASK 3 MULTITASK MODEL: {model_name} ===")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    dataset = make_seq2seq_dataset(
        multi_train_df, multi_val_df,
        tokenizer,
        "input_text",
        "target_text",
        128,
        16,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model)

    args = TrainingArguments(
        output_dir=f"task3_{model_name.replace('/', '_')}_lr{lr}_ep{epochs}",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=lr,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        logging_steps=50,
        predict_with_generate=True,
        load_best_model_at_end=True,
        save_strategy="epoch",
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
    )

    trainer.train()
    return trainer, tokenizer


def evaluate_task3(trainer, tokenizer):
    model = trainer.model

    rewrite_df = multi_val_df.iloc[: len(val_df)].copy()

    eval_ds = Dataset.from_pandas(rewrite_df)

    def preprocess(examples):
        return tokenizer(examples["input_text"], truncation=True, max_length=128)

    tokenized = eval_ds.map(preprocess, batched=True)

    outputs = trainer.predict(tokenized)
    predictions = tokenizer.batch_decode(outputs.predictions, skip_special_tokens=True)
    refs = rewrite_df["target_text"].tolist()

    bleu = bleu_metric.compute(
        predictions=[p.split() for p in predictions],
        references=[[r.split()] for r in refs]
    )["bleu"]

    bert = bert_score_metrics.compute(
        predictions=predictions,
        references=refs,
        lang="en",
        rescale_with_baseline=True,
    )
    bert_f1 = float(np.mean(bert["f1"]))

    class_df = multi_val_df.iloc[len(val_df):].copy()

    prompts = class_df["input_text"].tolist()
    labels  = class_df["target_text"].tolist()

    enc = tokenizer(prompts, return_tensors="pt", truncation=True, padding=True).to(device)

    with torch.no_grad():
        pred_ids = model.generate(**enc, max_length=8)

    pred_text = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)

    mapped = []
    for p in pred_text:
        p = p.lower()
        if "positive" in p and "negative" not in p:
            mapped.append("positive")
        elif "negative" in p and "positive" not in p:
            mapped.append("negative")
        else:
            mapped.append("positive")

    acc = accuracy_metric.compute(predictions=mapped, references=labels)["accuracy"]

    return {
        "Rewrite BLEU": bleu,
        "Rewrite BERTScore-F1": bert_f1,
        "Classification Accuracy": acc
    }

#Task1
train_task1_model("t5-small", lr=5e-5, epochs=2)
train_task1_model("google/flan-t5-small", lr=5e-5, epochs=2)

#Task2
train_task2("t5-small", lr=3e-5, epochs=3)

#Task3
trainer, tok = train_task3("t5-small", lr=5e-5, epochs=3)
evaluate_task3(trainer, tok)


