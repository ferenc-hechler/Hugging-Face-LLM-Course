# modified according to PR #1167
# https://github.com/huggingface/course/pull/1167/changes

# to execute this script the oneAPI environment must be set up
# C:\Program Files (x86)\Intel\oneAPI\setvars.bat
# Alternatively, you can configre PATH in Eclipse to contain "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\bin\HostX64\x64"

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer, clone_chat_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import dotenv

dotenv.load_dotenv()

# Set device
#device = "cuda" if torch.cuda.is_available() else "cpu"
device = "xpu" if torch.xpu.is_available() else "cpu"

print(f"Using device: {device}")

# Load dataset
dataset = load_dataset("HuggingFaceTB/smoltalk", "all")

# Configure model and tokenizer
model_name = "HuggingFaceTB/SmolLM2-135M"
instruct_model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=model_name).to(
    device
)
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name)


# Setup chat template by cloning it from the tokenizer used by the instruct version of the model
model, tokenizer, added_tokens = clone_chat_template(
    model=model,
    tokenizer=tokenizer,
    source_tokenizer_path=instruct_model_name
)

# Configure trainer
#===============================================================================
# training_args = SFTConfig(
#     output_dir="./sft_output",
#     max_steps=1000,
#     per_device_train_batch_size=4,
#     learning_rate=5e-5,
#     logging_steps=10,
#     save_steps=100,
#     eval_strategy="steps",
#     eval_steps=50,
# )
#===============================================================================
training_args = SFTConfig(
    output_dir="./sft_output",
    max_steps=20,
    per_device_train_batch_size=4,
    learning_rate=5e-5,
    logging_steps=10,
    save_steps=20,
    eval_strategy="steps",
    eval_steps=10,
)

# Initialize trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
)

# Start training
trainer.train()