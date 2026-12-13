from openai import OpenAI
import json
import time

# MODEL_NAME = "smollm2-1.7b-instruct"  # Model identifier can be anything as server only loads one model
MODEL_NAME = "gemma4:26b"


# Initialize client pointing to llama.cpp server
client = OpenAI(
    base_url="http://localhost:8080/v1",
    #base_url="http://localhost:11434/v1",
    api_key="sk-no-key-required",  # llama.cpp server requires this placeholder
)

start = time.time()

# Chat completion
response = client.chat.completions.create(
    model=MODEL_NAME,   
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Nenne drei Vorteile von GGUF mit Q4_K_M."},
        # {"role": "user", "content": "write a java hello-world program"},
    ],
    # max_tokens=1000,
    #temperature=0.7,
    #top_p=0.95,
)

stop = time.time()

if response.choices[0].message.model_extra and "reasoning_content" in response.choices[0].message.model_extra:
    print(f'--- reasoning...\n{response.choices[0].message.model_extra["reasoning_content"]}\n----------')

print(response.choices[0].message.content)


print(json.dumps(json.loads(response.json()), indent=2))

print(f"Time taken: {stop - start:.2f} seconds")