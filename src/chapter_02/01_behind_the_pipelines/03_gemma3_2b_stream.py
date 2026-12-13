import torch
from torchao.quantization import Int8WeightOnlyConfig
from transformers import AutoProcessor, AutoModelForImageTextToText, TextStreamer, TorchAoConfig

model_id = "google/gemma-4-26B-A4B-it"

# pip install torchao
quant_config = TorchAoConfig(Int8WeightOnlyConfig())

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    quantization_config=quant_config,
    dtype=torch.bfloat16,
    device_map="auto",
)

print("Device map:", getattr(model, "hf_device_map", model.device))
if torch.xpu.is_available():
    print("VRAM allocated (GB):", round(torch.xpu.memory_allocated() / 1e9, 2))

messages = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Nenne drei Vorteile von lokal laufenden LLMs."}],
    },
]

# Erst Text-Prompt prüfen, um das Template zu kontrollieren
prompt_text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
print("Formatted prompt:\n", prompt_text)

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

input_len = inputs["input_ids"].shape[-1]

streamer = TextStreamer(processor, skip_prompt=True, skip_special_tokens=True)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        streamer=streamer,
    )

generated_ids = outputs[0][input_len:]
print("\nAnzahl neuer Tokens:", len(generated_ids))
print("Dekodierter Text:", repr(processor.decode(generated_ids, skip_special_tokens=True)))
