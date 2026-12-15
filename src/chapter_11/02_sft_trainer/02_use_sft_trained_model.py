from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import dotenv

dotenv.load_dotenv()

device = "xpu" if torch.xpu.is_available() else "cpu"
print(f"Using device: {device}")

base_model_name = "HuggingFaceTB/SmolLM2-135M"
instruct_model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

path = "sft_output/checkpoint-300"
# path = base_model_name  # test unuseful answers from not instructed model

tokenizer = AutoTokenizer.from_pretrained(instruct_model_name)
model = AutoModelForCausalLM.from_pretrained(path, dtype="auto").to(device)

messages = [{"role": "user", "content": "What is gravity?"}]
input_text=tokenizer.apply_chat_template(messages, tokenize=False)
print(input_text)
inputs = tokenizer.encode(input_text, return_tensors="pt").to(device)
outputs = model.generate(inputs, max_new_tokens=150, temperature=0.2, top_p=0.9, do_sample=True)
print(tokenizer.decode(outputs[0]))



