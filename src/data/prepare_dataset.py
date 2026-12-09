
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.utils import (
    load_dataset_config,
    get_project_path
)


def validate_row(row, min_length=20):

    if pd.isna(row["instruction"]):
        return False

    if pd.isna(row["response"]):
        return False

    instruction = str(row["instruction"]).strip()
    response = str(row["response"]).strip()

    if not instruction or not response:
        return False

    if len(response) < min_length:
        return False

    return True


def format_message(row, system_prompt):

    return {
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": row["instruction"]
            },
            {
                "role": "assistant",
                "content": row["response"]
            }
        ],
        "category": row["category"],
        "intent": row["intent"]
    }


def save_jsonl(data, output_path):

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for example in data:
            f.write(
                json.dumps(
                    example,
                    ensure_ascii=False
                ) + "\n"
            )


def prepare_dataset():

    config = load_dataset_config()

    dataset_config = config["dataset"]
    split_config = config["split"]

    dataset = load_dataset(
        dataset_config["name"],
        split=dataset_config["split"]
    )

    df = dataset.to_pandas()

    system_prompt = config["system_prompt"]

    if not system_prompt:
        raise ValueError("System prompt is missing.")

    train_df, temp_df = train_test_split(
        df,
        test_size=1 - split_config["train_size"],
        random_state=split_config["seed"],
        shuffle=True
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=1/3,
        random_state=split_config["seed"],
        shuffle=True
    )

    train_data = train_df.apply(lambda row: format_message(row,system_prompt),axis=1)

    val_data = val_df.apply(lambda row: format_message(row,system_prompt),axis=1)

    test_data = test_df.apply(lambda row: format_message(row,system_prompt),axis=1)

    save_jsonl(
        train_data,
        get_project_path(config["paths"]["train_file"])
    )

    save_jsonl(
        val_data,
        get_project_path(config["paths"]["validation_file"])
    )

    save_jsonl(
        test_data,
        get_project_path(config["paths"]["test_file"])
    )

    print("Dataset preparation completed!")
    print("Train:", len(train_data))
    print("Validation:", len(val_data))
    print("Test:", len(test_data))


if __name__ == "__main__":
    prepare_dataset()
