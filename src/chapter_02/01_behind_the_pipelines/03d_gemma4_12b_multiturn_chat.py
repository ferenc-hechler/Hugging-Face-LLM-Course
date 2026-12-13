import logging
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, TextStreamer

logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

model_id = "google/gemma-4-12B-it"
bnb_config = BitsAndBytesConfig(load_in_8bit=True)

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    dtype=torch.float16,
    device_map={"": "xpu:0"},
)

# Gesprächsverlauf mit optionaler System-Nachricht initialisieren
messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "Du bist ein präziser, hilfreicher Assistent auf Deutsch."}],
    }
]

def extract_final_answer(raw_text: str) -> str:
    """Entfernt den <|channel>thought ... <channel|> Block, falls vorhanden."""
    if "<channel|>" in raw_text:
        return raw_text.split("<channel|>", 1)[1].strip()
    return raw_text.strip()

print("Chat gestartet ('exit' zum Beenden, '/reset' zum Zurücksetzen).\n")

while True:
    user_input = input("Du: ").strip()
    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        break
    if user_input.lower() == "/reset":
        messages = messages[:1]  # Nur System-Prompt behalten
        print("Verlauf zurückgesetzt.\n")
        continue

    # 1. Neue User-Nachricht an die Historie anhängen
    messages.append({
        "role": "user",
        "content": [{"type": "text", "text": user_input}],
    })

    # 2. Gesamte Historie über das Chat-Template aufbereiten
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("xpu:0")

    input_len = inputs["input_ids"].shape[-1]
    streamer = TextStreamer(processor, skip_prompt=True, skip_special_tokens=True)

    print("Gemma: ", end="", flush=True)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            streamer=streamer,
        )
    print()

    # 3. Nur die neu generierten Tokens dekodieren und bereinigt speichern
    generated_ids = outputs[0][input_len:]
    raw_output = processor.decode(generated_ids, skip_special_tokens=False)
    clean_answer = extract_final_answer(
        processor.decode(generated_ids, skip_special_tokens=True)
    )

    # Fallback, falls <channel|> durch skip_special_tokens=True entfernt wurde
    if "<channel|>" in raw_output:
        clean_part = raw_output.split("<channel|>", 1)[1]
        clean_ids = processor.tokenizer.encode(clean_part, add_special_tokens=False)
        clean_answer = processor.decode(clean_ids, skip_special_tokens=True).strip()

    # 4. Finale Antwort als 'assistant' an die Historie anhängen
    messages.append({
        "role": "assistant",
        "content": [{"type": "text", "text": clean_answer}],
    })
