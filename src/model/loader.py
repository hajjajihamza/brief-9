import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from src.utils import load_dataset_config, load_qlora_config, get_project_path

dataset_config = load_dataset_config()
qlora_config = load_qlora_config()


def load_tokenizer():
    # Charger la configuration du modèle
    config = load_qlora_config()["model"]

    # Charger le tokenizer du modèle choisi
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model_name"],
        trust_remote_code=config["trust_remote_code"]
    )

    # Définir un token de padding si nécessaire
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_model(adapter_path=None):

    # Charger la configuration
    config = load_qlora_config()
    model_config = config["model"]
    quant_config = config["quantization"]

    # Préparer la quantification 4 bits
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_config["load_in_4bit"],
        bnb_4bit_quant_type=quant_config["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(
            torch, quant_config["bnb_4bit_compute_dtype"]
        ),
        bnb_4bit_use_double_quant=quant_config[
            "bnb_4bit_use_double_quant"
        ]
    )

    # Charger le modèle de base
    model = AutoModelForCausalLM.from_pretrained(
        model_config["base_model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=model_config["trust_remote_code"]
    )

    # Charger l'adaptateur LoRA si nécessaire
    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            str(get_project_path(adapter_path)),
            is_trainable=False
        )

    return model.eval()

def load_model_and_tokenizer():
    tokenizer = load_tokenizer()

    model = load_model()

    return model, tokenizer