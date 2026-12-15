# removed max_seq_length, see https://github.com/huggingface/course/pull/1170
#
# to execute this script the oneAPI environment must be set up
# C:\Program Files (x86)\Intel\oneAPI\setvars.bat
# Alternatively, you can configre PATH in Eclipse to contain "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\bin\HostX64\x64"


from datasets import load_dataset
from trl import SFTConfig, SFTTrainer, clone_chat_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import dotenv
from peft import PeftModel, PeftConfig, LoraConfig

dotenv.load_dotenv()

# Set device
#device = "cuda" if torch.cuda.is_available() else "cpu"
device = "xpu" if torch.xpu.is_available() else "cpu"
print(f"Using device: {device}")

# Load dataset
dataset = load_dataset("HuggingFaceTB/smoltalk", "all")
dataset["train"] = dataset["train"].select(range(1000))
dataset["test"] = dataset["test"].select(range(200))

#===============================================================================
# # Configure model and tokenizer
# model_name = "ElMagoRubio/SmolLM2-360M-Instruct-lora"
# base_model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
# 
# tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=base_model_name)
# 
# config = PeftConfig.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path).to(device)
# lora_model = PeftModel.from_pretrained(model, model_name).to(device)
#===============================================================================
# Configure model and tokenizer
base_model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=base_model_name)
model = AutoModelForCausalLM.from_pretrained(base_model_name).to(device)


# TODO: Configure LoRA parameters
# r: rank dimension for LoRA update matrices (smaller = more compression)
rank_dimension = 6
# lora_alpha: scaling factor for LoRA layers (higher = stronger adaptation)
lora_alpha = 8
# lora_dropout: dropout probability for LoRA layers (helps prevent overfitting)
lora_dropout = 0.05

peft_config = LoraConfig(
    r=rank_dimension,  # Rank dimension - typically between 4-32
    lora_alpha=lora_alpha,  # LoRA scaling factor - typically 2x rank
    lora_dropout=lora_dropout,  # Dropout probability for LoRA layers
    bias="none",  # Bias type for LoRA. the corresponding biases will be updated during training.
    target_modules="all-linear",  # Which modules to apply LoRA to
    task_type="CAUSAL_LM",  # Task type for model architecture
)

# Configure trainer
training_args = SFTConfig(
    output_dir="./lora_output",
    max_steps=100,
    per_device_train_batch_size=10,
    learning_rate=5e-5,
    logging_steps=5,
    save_steps=50,
    eval_strategy="steps",
    eval_steps=25,
)

# Create SFTTrainer with LoRA configuration
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=peft_config,  # LoRA configuration
    processing_class=tokenizer,
)

# Start training
trainer.train()


print("saving...")
trainer.save_model("lora_output/v1")
#tokenizer.save_pretrained("lora_output/v1")  # is already saved by trainer.save_model

