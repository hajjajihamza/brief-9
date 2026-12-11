import json
import re
import argparse
import time
from pathlib import Path
from collections import defaultdict
from rouge_score import rouge_scorer
from src.inference.predict import predict
from src.utils import load_dataset_config, get_project_path


def load_dataset():
    data = []
    dataset_config = load_dataset_config()
    dataset_path = Path(get_project_path(dataset_config["paths"]["test_file"]))

    with open(dataset_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                data.append(json.loads(line))
    return data

def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def exact_match(prediction, reference):
    return int(
        normalize_text(prediction) == normalize_text(reference)
    )

def token_f1(prediction, reference):
    prediction_tokens = normalize_text(prediction).split()
    reference_tokens = normalize_text(reference).split()

    if not prediction_tokens or not reference_tokens:
        return 0.0

    common = defaultdict(int)

    for token in prediction_tokens:
        common[token] += 1

    overlap = 0

    for token in reference_tokens:
        if common[token] > 0:
            overlap += 1
            common[token] -= 1

    if overlap == 0:
        return 0.0
    
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1

def rouge_l_score(scorer, prediction, reference):
    scores = scorer.score(
        reference,
        prediction
    )
    return scores["rougeL"].fmeasure

def evaluate_model(dataset_path):
    dataset = load_dataset(dataset_path)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    results = []

    for index, sample in enumerate(dataset):
        prompt = sample["messages"][1]["content"]
        reference = sample["messages"][2]["content"]
        category = sample.get("category")

        print(f"\nevaluating {index + 1}/{len(dataset)}")
        start_time = time.perf_counter()

        prediction = predict(
            prompt
        )

        latency = time.perf_counter() - start_time

        em = exact_match(
            prediction,
            reference
        )

        f1 = token_f1(
            prediction,
            reference
        )

        rouge = rouge_l_score(
            scorer,
            prediction,
            reference
        )

        result = {
            "prompt": prompt,
            "category": category,
            "reference": reference,
            "prediction": prediction,
            "exact_match": em,
            "token_f1": f1,
            "rouge_l": rouge,
            "latency_seconds": latency,
            "error": ""
            }
        results.append(result)

        print("prediction:", result["prediction"])
        print("ROUGE-L:", result["rouge_l"])
    return results


def calculate_metrics(results):

    valid_results = [
        result for result in results
    ]

    metrics = {
        "total_samples": len(results),
        "successful_samples": len(valid_results),
        "failed_samples": len(results) - len(valid_results),
        "exact_match": sum(
            r["exact_match"] for r in valid_results
        ) / len(valid_results),
        "token_f1": sum(
            r["token_f1"] for r in valid_results
        ) / len(valid_results),
        "rouge_l": sum(
            r["rouge_l"] for r in valid_results
        ) / len(valid_results),
        "average_latency_seconds": sum(
            r["latency_seconds"] for r in valid_results
        ) / len(valid_results)
    }
    category_results = defaultdict(list)

    for result in valid_results:
        category_results[result["category"]].append(result)

    metrics["categories"] = {}

    for category, samples in category_results.items():
        metrics["categories"][category] = {
            "samples": len(samples),
            "exact_match": sum(r["exact_match"] for r in samples) / len(samples),
            "token_f1": sum(r["token_f1"] for r in samples) / len(samples),
            "rouge_l": sum(r["rouge_l"] for r in samples) / len(samples)
        }

    return metrics

results = evaluate_model()
metrics = calculate_metrics(results)

print(json.dumps(
    metrics,
    indent=4,
    ensure_ascii=False
))


