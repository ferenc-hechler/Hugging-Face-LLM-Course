# see https://huggingface.co/docs/transformers/training for more details
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
import time
import torch; 


#print(f"GPU: {torch.cuda.is_available()}")
print(f"XPU: {torch.xpu.is_available()}")

NUM_EPOCHS = 1


# model_name = "Qwen/Qwen3-0.6B"
# version = None
# new_model_name = "qwen3-finetuned"
# new_version = "v1"

# model_name = "qwen3-finetuned"
# version = "v1"
# new_model_name = "qwen3-finetuned"
# new_version = "v2"

model_name = "google/gemma-3-270m-it"
version = None
new_model_name = "gemma3-finetuned"
new_version = "v1"

# model_name = "gemma3-finetuned"
# version = "v1"
# new_model_name = "gemma3-finetuned"
# new_version = "v2"

# OOM with 8GB VRAM
# model_name = "Qwen/Qwen3.5-2B"
# version = None
# new_model_name = "qwen3-5-2b-finetuned"
# new_version = "v1"

# model_name = "Qwen/Qwen3.5-0.8B"
# version = None
# new_model_name = "qwen3-5-800m-finetuned"
# new_version = "v1"

# model_name = "Qwen/Qwen3.5-2B"
# version = None
# new_model_name = "qwen3-5-2b-finetuned"
# new_version = "v1"


# model_name = "Qwen/Qwen3.5-4B"
# version = None
# new_model_name = "qwen35-4b-finetuned"
# new_version = "v1"


versioned_model_name = f"{model_name}/{version}" if version else model_name
versioned_new_model_name = f"{new_model_name}/{new_version}" if new_version else new_model_name

start = time.time()

def horoscope_generator():
    print("loading horoscope.csv...")
    from pandas import read_csv
    horoscope_df = read_csv("data/horoscope.csv", chunksize=1)
    for chunk in horoscope_df:
        row = chunk.to_dict(orient="list")
        text = f"Sternzeichen: {row['sign'][0]}, category: {row['category'][0]}, horoscope: {row['horoscope'][0]}"
        print(f"yielding: {text}")
        yield {"text": text}



tokenizer = AutoTokenizer.from_pretrained(versioned_model_name)
#dataset = load_dataset("csv", data_files="data/horoscope.csv", split="train")
# Erstellt das Dataset mithilfe des Generators
dataset = Dataset.from_generator(horoscope_generator)

def tokenize(batch):
    print(f"tokenizing batch: {batch}")
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=512,
    )

print("tokenizing...")
dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

print("splitting...")
dataset = dataset.train_test_split(test_size=0.1)

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

from transformers import AutoModelForCausalLM, TrainingArguments, Trainer

model = AutoModelForCausalLM.from_pretrained(versioned_model_name, dtype="auto")

training_args = TrainingArguments(
    output_dir=new_model_name,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1, 
    gradient_accumulation_steps=16,
    gradient_checkpointing=True,
    # gradient_checkpointing_kwargs={"every_n_layers": 4},
    bf16=True,
    learning_rate=2e-5,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    prediction_loss_only=True,             # Logits nicht sammeln
)

prep = time.time()
print(f"Preprocessing time: {(prep - start)/60} minutes")


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print(f"training {versioned_new_model_name} ...")
trainer.train()
# trainer.push_to_hub()

print("saving...")
trainer.save_model(f"{versioned_new_model_name}")
tokenizer.save_pretrained(f"{versioned_new_model_name}")

stop = time.time()
print(f"Training time: {(stop - start)/60} minutes")

print("finished")