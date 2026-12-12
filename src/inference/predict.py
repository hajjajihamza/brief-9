
from pathlib import Path
import yaml
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src.utils import load_dataset_config, load_qlora_config
from src.model.loader import load_model_and_tokenizer
from functools import lru_cache
import torch
from transformers import AutoTokenizer

from src.utils import load_dataset_config, load_qlora_config, get_project_path
from src.model.loader import load_model_and_tokenizer, load_model

dataset_config = load_dataset_config()
qlora_config = load_qlora_config()


def generate_response(messages, model, tokenizer, max_input_tokens=2048):

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    input_length = inputs["input_ids"].shape[1]

    if input_length > max_input_tokens:
        raise ValueError(
            f"input too long: {input_length} tokens. "
            f"maximum allowed: {max_input_tokens}."
        )

    device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens = qlora_config["generation"]["max_new_tokens"],
            do_sample=qlora_config["generation"]["do_sample"],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )
    
    return response.strip()

@lru_cache(maxsize=1)
def load_inference_model():

    # Récupérer le chemin de l'adaptateur
    config = load_qlora_config()
    adapter_path = config["paths"]["adapters_dir"]

    # Charger le modèle et le tokenizer sauvegardé
    model = load_model(adapter_path=adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(
        str(get_project_path(adapter_path))
    )

    return model, tokenizer

@lru_cache(maxsize=2)
def get_model():
    return load_model_and_tokenizer()

def predict(prompt):
    model, tokenizer = get_model()
    system_prompt = dataset_config["system_prompt"]
    generation_config = qlora_config["generation"]

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": prompt.strip()
        }
    ]

    response = generate_response(
        messages=messages,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=generation_config["max_new_tokens"],
        max_input_tokens=generation_config["max_input_tokens"]
    )
    return response

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="BankChat AI inference"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True
    )

    parser.add_argument(
        "--lora",
        action="store_true"
    )

    args = parser.parse_args()

    result = predict(
        prompt=args.prompt,
        use_lora=args.lora
    )
    result = predict("How to retreive  my card")


    print("\nbankChat:")
    print(result)