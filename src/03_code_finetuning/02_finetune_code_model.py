# see https://huggingface.co/docs/transformers/training for more details
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
import time
import torch; 
import os


#print(f"GPU: {torch.cuda.is_available()}")
print(f"XPU: {torch.xpu.is_available()}")

NUM_EPOCHS = 5


# model_name = "Qwen/Qwen3-0.6B"
# version = None
# new_model_name = "qwen3-finetuned"
# new_version = "v1"

# model_name = "qwen3-finetuned"
# version = "v1"
# new_model_name = "qwen3-finetuned"
# new_version = "v2"

# model_name = "google/gemma-3-270m-it"
# version = None
# new_model_name = "gemma3-java-finetuned"
# new_version = "v1"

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

model_name = "qwen35-4b-finetuned"
version = "v3"
new_model_name = "qwen35-4b-finetuned"
new_version = "v4"


versioned_model_name = f"{model_name}/{version}" if version else model_name
versioned_new_model_name = f"{new_model_name}/{new_version}" if new_version else new_model_name

start = time.time()


FOLDERS = ["C:/Users/micro/git/SKIP-Java/src", "C:/Users/micro/git/SKIP-Java-database-core/src/main/java"]
MAX_CODE_LENGTH = 1024  # Maximum length of code chunks for tokenization

def collect_code_generator_ORIG():
    cnt = 0
    for folder in FOLDERS:
        print(f"Collecting code from folder: {folder}")
        for subdir, dirs, files in os.walk(folder):
            for file in files:
                if file.endswith(".java"):
                    file_path = os.path.join(subdir, file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        code = f.read()
                    code = code.strip()
                    cnt += 1
                    part=0
                    num_parts = (len(code) + MAX_CODE_LENGTH - 1) // MAX_CODE_LENGTH
                    #for chunk_start in range(0, len(code), MAX_CODE_LENGTH):
                    for chunk_start in range(2):
                        part += 1
                        chunk = code[chunk_start:chunk_start + MAX_CODE_LENGTH]
                        package = subdir.replace(folder, '').replace('/', '.').replace('\\', '.').strip('.')
                        clazz = file.replace(".java", "")
                        part_info = f" (part {part}/{num_parts})" if num_parts > 1 else ""
                        text = f"Project: SKIP\nPackage: {package}\nClass: {clazz}.java\nSourcecode{part_info}:\n```\n{chunk}\n```\n"
                        # print(text)
                        print(f"  [{cnt:2}] Project: SKIP, Package: {package}, Class: {clazz}, Code{part_info}: {len(chunk)}")
                        yield {"text": text}


def collect_code_generator():
    cnt = 0
    folders = [r"C:\Users\micro\git\SKIP-Java\src"]
    for folder in folders:
        print(f"Collecting code from folder: {folder}")
        for subdir, dirs, files in os.walk(folder):
            for file in files:
                if file.endswith("Adresse.java"):
                    file_path = os.path.join(subdir, file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        code = f.read()
                    code = code.strip()
                    cnt += 1
                    part=0
                    num_parts = (len(code) + MAX_CODE_LENGTH - 1) // MAX_CODE_LENGTH
                    for i in range(1):
                        for chunk_start in range(0, len(code), MAX_CODE_LENGTH):
                            part += 1
                            # chunk = code[chunk_start:chunk_start + MAX_CODE_LENGTH]
                            chunk = code[0:0 + MAX_CODE_LENGTH]
                            package = subdir.replace(folder, '').replace('/', '.').replace('\\', '.').strip('.')
                            clazz = file.replace(".java", "")
                            part_info = f" (part {part}/{num_parts})" if num_parts > 1 else ""
                            #text = f"Java Project: Skip\nPackage: {package}\nClass: {clazz}.java\nCode{part_info}:\n```\n{chunk}\n```\n"
                            text = f"The Java Project Skip contains class {clazz}.java in Package {package} with the following code{part_info}:\n```\n{chunk}\n```\n"
                            # print(text)
                            print(f"  [{cnt:2}] Java Project: SKIP, Package: {package}, Class: {clazz}, Code{part_info}: {len(chunk)}")
                            yield {"text": text}




tokenizer = AutoTokenizer.from_pretrained(versioned_model_name)
#dataset = load_dataset("csv", data_files="data/horoscope.csv", split="train")
# Erstellt das Dataset mithilfe des Generators
dataset = Dataset.from_generator(collect_code_generator)

def tokenize(batch):
    print(f"tokenizing batch: {batch}")
    return tokenizer(
        batch["text"],
        truncation=True,
        # max_length=2048,
        max_length=MAX_CODE_LENGTH,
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
    gradient_accumulation_steps=8,  # 16,  # Reduce memory pressure further
    gradient_checkpointing=True,
    # gradient_checkpointing_kwargs={"every_n_layers": 4},
    bf16=True,
    learning_rate=2e-5,
    logging_steps=10,
    eval_strategy="no",  # "epoch",  #  Disable eval during training first (crash is in eval loop):
    do_eval=False,
    save_strategy="no",  # "epoch",  # Avoid checkpoint save every epoch (big I/O + memory pressure):
    load_best_model_at_end=False,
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