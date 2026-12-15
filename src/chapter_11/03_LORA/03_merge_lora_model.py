# https://huggingface.co/learn/llm-course/chapter11/4#merging-implementation

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import torch
import dotenv

dotenv.load_dotenv()

device = "xpu" if torch.xpu.is_available() else "cpu"
print(f"Using device: {device}")

base_model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"  # base model name
lora_path = "lora_output/v1"                             # path to the LoRA trained model
merged_path = "lora_output/v1_merged"                    # path to the merged model

# 1. Load the base model
base_model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.float16, device_map="auto")

# 2. Load the PEFT model with adapter
peft_model = PeftModel.from_pretrained(base_model, lora_path, torch_dtype=torch.float16)


# 3. Merge adapter weights with base model
merged_model = peft_model.merge_and_unload()

# Save both model and tokenizer
merged_model.save_pretrained(merged_path)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.save_pretrained(merged_path)



