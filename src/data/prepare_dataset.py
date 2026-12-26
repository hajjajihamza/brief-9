
import json
from pathlib import Path

import pandas as pd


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

