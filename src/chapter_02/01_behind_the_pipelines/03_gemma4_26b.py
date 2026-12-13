import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "google/gemma-4-26B-A4B-it"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "Du bist ein hilfreicher technischer Assistent. Antworte präzise auf Deutsch."}],
    },
    {
        "role": "user",
        #"content": [{"type": "text", "text": "Erkläre kurz, wie Mixture-of-Experts (MoE) bei LLMs funktioniert."}],
        "content": [{"type": "text", "text": "what is the capital of France?"}],
    },
]

# Prompt mit Chat-Template erzeugen und auf das Zielgerät (z. B. CUDA) verschieben
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

input_len = inputs["input_ids"].shape[-1]
print("Input length:", input_len)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
    )

print("Output length:", outputs[0].shape[-1])

# Nur die neu generierten Antwort-Tokens dekodieren
generated_ids = outputs[0][input_len:]
answer = processor.decode(generated_ids, skip_special_tokens=True)
print(answer)