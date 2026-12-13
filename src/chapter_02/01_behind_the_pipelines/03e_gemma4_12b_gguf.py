import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, TextStreamer

# Beispiel für ein GGUF-Repo und den exakten Q4_K_M-Dateinamen darin
# (oder statt Repo-ID den lokalen Pfad zu einer .gguf-Datei übergeben)
gguf_repo_or_path = "unsloth/gemma-4-12B-it-GGUF"
gguf_filename = "gemma-4-12B-it-Q4_K_M.gguf"

processor = AutoProcessor.from_pretrained(gguf_repo_or_path, gguf_file=gguf_filename)
model = AutoModelForImageTextToText.from_pretrained(
    gguf_repo_or_path,
    gguf_file=gguf_filename,
    dtype=torch.bfloat16,
    device_map={"": "xpu:0"},
)

messages = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Nenne drei Vorteile von GGUF mit Q4_K_M."}],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to("xpu:0")

streamer = TextStreamer(processor, skip_prompt=True, skip_special_tokens=True)

with torch.inference_mode():
    model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        streamer=streamer,
    )