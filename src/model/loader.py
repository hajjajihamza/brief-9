from pathlib import Path
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src.utils import load_dataset_config, load_qlora_config


dataset_config = load_dataset_config()
qlora_config = load_qlora_config()


def load_model_and_tokenizer(use_lora=False):
    model_name = qlora_config["base_model_name"]

    compute_dtype = (
        torch.bfloat16
        if qlora_config["quantization"]["bnb_4bit_compute_dtype"] == "bfloat16" and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    quantization_config = BitsAndBytesConfig(
        qlora_config["quantization"]["load_in_4bit"],
        qlora_config["quantization"]["bnb_4bit_quant_type"],
        qlora_config["quantization"]["bnb_4bit_compute_dtype"],
        qlora_config["quantization"]["bnb_4bit_use_double_quant"]
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code = qlora_config["model"]["trust_remote_code"]
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=qlora_config["model"]["trust_remote_code"]
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()

    if use_lora:
        adapter_path = Path("../models")

        model = PeftModel.from_pretrained(
            model,
            str(adapter_path)
        )
        model.eval()

    return model, tokenizer