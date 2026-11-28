from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# path = "Qwen/Qwen3.5-0.8B"
# path = "qwen3-5-800m-finetuned/v1"

# path = "Qwen/Qwen3.5-4B"
# path = "qwen35-4b-finetuned/v1"

# path = "google/gemma-3-270m-it"
path = "gemma3-java-finetuned/v1"

tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype="auto")

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

for i in range(10):
    print(f"\n{path}: " + pipe("which type has field 'lieferadresse' in java class Adresse in package skip.model.stammdaten.adresse? Answer only with one word.", max_new_tokens=128)[0]["generated_text"])

for i in range(10):
    print(f"\n{path}: " + pipe("which fields does the java class Adresse have in package skip.model.stammdaten.adresse have?", max_new_tokens=128)[0]["generated_text"])

print(f"\n{path}: " + pipe("Complete the code:\n```public class Adresse {\n\n    public final long nummer;    \nprivate Subadresse subadresse;\n```", max_new_tokens=100)[0]["generated_text"])

