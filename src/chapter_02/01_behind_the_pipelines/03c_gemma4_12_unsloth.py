import time
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, TextStreamer

# model_id = "google/gemma-4-12B-it"  # Alternativ: "google/gemma-4-E4B-it"
# model_id = "unsloth/gemma-4-12b-it-GGUF"
model_id = "google/gemma-4-12B-it"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    #quantization_config=bnb_config,
    dtype=torch.bfloat16,
    # dtype=torch.float16,
    # device_map={"": "xpu:0"},
).to("xpu:0")

print("VRAM allocated (GB):", round(torch.xpu.memory_allocated() / 1e9, 2))

messages = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Nenne drei Vorteile von lokal laufenden LLMs."}],
    },
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to("xpu:0")

input_len = inputs["input_ids"].shape[-1]
print("Input length:", input_len)

streamer = TextStreamer(processor, skip_prompt=True, skip_special_tokens=True)

start = time.time()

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

stop = time.time()
    
print("Time taken 1: {:.2f} seconds".format(stop - start))


print("Output length:", outputs[0].shape[-1])

# Nur die neu generierten Antwort-Tokens dekodieren
generated_ids = outputs[0][input_len:]
answer = processor.decode(generated_ids, skip_special_tokens=True)
print(answer)

start = time.time()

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

stop = time.time()

print("Output length:", outputs[0].shape[-1])
# Nur die neu generierten Antwort-Tokens dekodieren
generated_ids = outputs[0][input_len:]
answer = processor.decode(generated_ids, skip_special_tokens=True)
print(answer)

print("Time taken 2: {:.2f} seconds".format(stop - start))
