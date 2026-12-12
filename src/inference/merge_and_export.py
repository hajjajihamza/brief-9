import torch

from transformers import AutoModelForCausalLM
from peft import PeftModel

from src.utils import load_qlora_config, get_project_path


def merge_model():

    # Charger la configuration
    config = load_qlora_config()
    model_config = config["model"]

    # Charger le modèle original sans quantification
    base_model = AutoModelForCausalLM.from_pretrained(
        config["base_model_name"],
        dtype=getattr(torch, config["merge"]["dtype"]),
        device_map={"": "cpu"},
        trust_remote_code=model_config["trust_remote_code"],
        low_cpu_mem_usage=False
    )

    # Charger l'adaptateur LoRA entraîné
    model = PeftModel.from_pretrained(
        base_model,
        str(get_project_path(config["paths"]["adapters"])),
        is_trainable=False
    )

    # Fusionner les poids LoRA avec le modèle
    merged_model = model.merge_and_unload(safe_merge=True)

    return merged_model.eval()