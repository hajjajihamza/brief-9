from src.utils import load_qlora_config
from peft import LoraConfig

def setup_lora():

    # Charger les paramètres LoRA
    config = load_qlora_config()["lora"]

    # Créer la configuration LoRA

    return LoraConfig(**config)