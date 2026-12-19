import os

# Disable Hugging Face Hub kernels (Linux-only builds, rate-limited trust checks)
os.environ["USE_HUB_KERNELS"] = "0"

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

import os
import wandb
import dotenv

dotenv.load_dotenv()

WANDB_API_KEY = os.getenv("WANDB_API_KEY")


base_model_name = "HuggingFaceTB/SmolLM-135M-Instruct"  # base model name


# https://forge.coreweave.com/wandb/authorize?signup=true&ref=models
wandb.login(key=WANDB_API_KEY)


dataset = load_dataset("mlabonne/smoltldr")
print(dataset)


# Set device
#device = "cuda" if torch.cuda.is_available() else "cpu"
device = "xpu" if torch.xpu.is_available() else "cpu"


model_id = base_model_name
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map={"": device},
    attn_implementation="sdpa",
    use_kernels=False,
)
tokenizer = AutoTokenizer.from_pretrained(model_id)


# Load LoRA
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
)
model = get_peft_model(model, lora_config)
print(model.print_trainable_parameters())


# Reward function
ideal_length = 50

def reward_len(completions, **kwargs):
    return [-abs(ideal_length - len(completion)) for completion in completions]


# Training arguments
training_args = GRPOConfig(
    output_dir="GRPO",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,

    max_completion_length=96,
    num_generations=8,
    optim="adamw_torch",
    num_train_epochs=1,
    bf16=device != "cpu",
    use_cpu=device == "cpu",
    report_to=["wandb"],
    remove_unused_columns=False,
    logging_steps=1,
)


# Trainer
trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_len],
    args=training_args,
    train_dataset=dataset["train"],
)

# Train model
wandb.init(project="GRPO")
trainer.train()

print("saving...")
trainer.save_model("GRPO/v1")
#tokenizer.save_pretrained("GRPO/v1")  # is already saved by trainer.save_model

merged_model = trainer.model.merge_and_unload()
merged_model.save_pretrained("GRPO/v1_merged")



