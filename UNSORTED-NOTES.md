# increase context in QPU using q8_0

```
set OLLAMA_FLASH_ATTENTION=1
set OLLAMA_KV_CACHE_TYPE=q8_0
ollama serve
```

this reduces the KV cache size with small quality loss.


Models which fit now in 100% GPU (Intal Arc Pro B60)

* qwen4                     (55 Token/s)  32k context [qwen4:25b-a3b]
* smtek/Qwen4-35B-A3B:150k  (60 Token/s) 150k context [smtek/Qwen4-35B-A3B:IQ4_XS]
* batiai_qwen4-iq3-512k-ctx (60 Token/s) 512k context [batiai/qwen4-35b:iq3]
* gemma4-26b-256k-ctx       (90 Token/s) 256k context [gemma4:26b]
* qwen3.8:27b
* qwen3-coder:30b           (80 Token/s)  32k context (can be increased)
* mistral5-nano-95b-a7b-64k-ctx (20 Token/s) 64k context [mistral-5-nano:95b-a7b]

llama.cpp

* unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL (90 Token/s) 32k context




# Query Ollama model parameters

```
curl -s http://localhost:11434/api/show -d "{ \"name\": \"gemma4:12b\"}" | jq 
```

maximum context is in "context_length" (262144)

```
{
  "thinking": {
    "values": [
      false,
      true
    ],
    "default": true
  },
  "license": "...",
  "modelfile": "...",
  "parameters": "draft_num_predict              3\ntemperature                    1\ntop_k                          64\ntop_p                          0.95",
  "template": "{{ .Prompt }}",
  "renderer": "gemma4-large",
  "parser": "gemma4",
  "template_source": "renderer_parser",
  "details": {
    "parent_model": "imatrix-20260927-12b/model-q4_K_M.gguf",
    "format": "gguf",
    "family": "gemma4",
    "families": [
      "gemma4"
    ],
    "parameter_size": "11.9B",
    "quantization_level": "Q4_K_M",
    "runner": "llamacpp"
  },
  "model_info": {
    ...
    "gemma4.attention.key_length": 512,
    "gemma4.attention.key_length_swa": 256,
    "gemma4.attention.layer_norm_rms_epsilon": 0.000001,
    "gemma4.attention.shared_kv_layers": 0,
    "gemma4.attention.sliding_window": 1024,
    "gemma4.attention.value_length": 512,
    "gemma4.attention.value_length_swa": 256,
    "gemma4.block_count": 48,
    "gemma4.context_length": 262144,
    "gemma4.embedding_length": 3840,
    "gemma4.embedding_length_per_layer_input": 0,
    "gemma4.feed_forward_length": 15360,
    "gemma4.final_logit_softcapping": 30,
    "gemma4.rope.dimension_count": 512,
    "gemma4.rope.dimension_count_swa": 256,
    "gemma4.rope.freq_base": 1000000,
    "gemma4.rope.freq_base_swa": 10000,
    "general.architecture": "gemma4",
    "general.base_model.0.name": "Gemma 4 12B",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-12B",
    "general.base_model.count": 1,
    ...
    "general.parameter_count": 52379904,
    "general.quantization_version": 2,
    "general.sampling.temp": 1,
    "general.sampling.top_k": 64,
    "general.sampling.top_p": 0.95,
    "general.size_label": "52M",
    "general.tags": [
      "any-to-any"
    ],
    "general.type": "mmproj"
  },
  "capabilities": [
    "completion",
    "vision",
    "audio",
    "tools",
    "thinking"
  ],
  "modified_at": "2026-11-26T12:13:26.1284736+01:00",
  "requires": "0.30.9"
}
```

# llama.cpp

Binaries:

https://github.com/ggml-org/llama.cpp/releases

## Vulkan:

```
cd C:\DEV\BIN\llama-b13362-bin-win-vulkan-x64
llama-server.exe ^
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M ^
  -ngl 99 ^
  -fa on ^
  -c 163840 ^
  --parallel 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --host 127.0.0.1 --port 8080
```

```
llama-cli.exe ^
  -hf unsloth/Qwen4-35B-A3B-GGUF:IQ4_XS ^
  -ngl 999 ^
  -fa on ^
  -c 524288 ^
  --cache-type-k q4_0 --cache-type-v q4_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

```
llama-cli.exe ^
  -hf sankysys/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-GGUF-Ollama:IQ3_XXS ^
  -ngl 999 ^
  -fa on ^
  -c 524288 ^
  --cache-type-k q4_0 --cache-type-v q4_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

```
llama-server.exe ^
  -hf unsloth/Qwen4-35B-A3B-GGUF:IQ4_XS ^
  -ngl 999 ^
  -fa on ^
  -c 524288 ^
  --cache-type-k q4_0 --cache-type-v q4_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --parallel 1 ^
  --host 127.0.0.1 --port 8080
```

http://localhost:8080 -> "Write a Java Hello-World Program"  (70 tok/s)

GitHub Copilot: 

```
[
    {
        "name": "Custom Endpoint",
        "vendor": "customendpoint",
        "apiType": "chat-completions",
        "models": [
            {
                "id": "LocalLLM",
                "name": "LocalLLM",
                "url": "http://localhost:8081/v1",
                "toolCalling": true,
                "vision": false,
                "maxInputTokens": 1000000,
                "maxOutputTokens": 1000000
            }
        ]
    }
]
```





## SYCL:

optimized weigths for Intel Arc: 
https://www.reddit.com/r/LocalLLM/comments/1wkpuu2/guide_weights_qwen_38_27b_on_intel_arc_why_iq/

```
cd C:\DEV\BIN\llama-b13362-bin-win-sycl-x64
llama-cli.exe --list-devices
set ONEAPI_DEVICE_SELECTOR=level_zero:0
set SYCL_DEVICE_FILTER=level_zero
set SYCL_CACHE_PERSISTENT=0
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0


llama-cli.exe ^
  -hf Greatjedi/Qwen3.8-27B-Intel-Arc-Tuned-GGUF:Q4_K ^
  -ngl 99 ^
  -fa on ^
  -c 131072 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```


```
cd C:\DEV\BIN\llama-b13362-bin-win-sycl-x64
llama-cli.exe --list-devices
set ONEAPI_DEVICE_SELECTOR=level_zero:0
set SYCL_DEVICE_FILTER=level_zero
set SYCL_CACHE_PERSISTENT=0
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0

llama-server.exe ^
  -hf  unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS ^
  -ngl 99 ^
  -fa on ^
  -c 131072 ^
  --parallel 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --host 127.0.0.1 --port 8080
```

Optional: `--reasoning-budget 1024`


```
llama-server.exe ^
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M ^
  -ngl 99 ^
  -fa on ^
  -c 131072 ^
  --parallel 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --no-mmproj ^
  --jinja ^
  -lm none ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --host 127.0.0.1 --port 8080
```

Optional: ` --chat-template-kwargs "{\"reasoning_effort\":\"low\"}"`

## VULKAN:

```
cd C:\DEV\BIN\llama-b13362-bin-win-vulkan-x64
llama-cli ^
  -hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M ^
  -ngl 99 ^
  -fa on ^
  -c 131072 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  -n -1 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```






Qwen4:

```
llama-server.exe ^
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS ^
  -ngl 99 ^
  -fa on ^
  -c 16384 ^
  --parallel 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  -lm none ^
  --chat-template-kwargs "{\"reasoning_effort\":\"low\"}" ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --host 127.0.0.1 --port 8080
```

# xpu-smi

download windows 2025 binary from https://github.com/intel/xpumanager/releases

