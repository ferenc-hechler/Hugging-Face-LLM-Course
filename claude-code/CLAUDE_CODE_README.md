# Claude Code with self hosted LLMs


## start llama.cpp

start llama.cpp server with Qwen3-Coder:

```powershell
cd C:/DEV/BIN/llama-b13362-bin-win-vulkan-x64

.\llama-server.exe `
  -hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL `
  --host 127.0.0.1 `
  --port 8080 `
  -ngl 99 `
  -fa on `
  -np 1 `
  -b 2048 `
  -ub 2048 `
  -c 131072 `
  --cache-type-k q4_0 `
  --cache-type-v q4_0 `
  --jinja `
  --alias qwen3-coder
```

Test in browser: http://localhost:8080

(88 Token/s)

Performance tests (no q4_0 für kv, reduced context size) 

```powershell
cd C:/DEV/BIN/llama-b13362-bin-win-vulkan-x64

.\llama-server.exe `
  -hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL `
  --host 127.0.0.1 `
  --port 8080 `
  -ngl 99 `
  -fa on `
  -c 32768 `
  -np 1 `  
  -b 2048 `
  -ub 2048 `
  --jinja `
  --alias qwen3-coder
```

(99 Token/s)


## install claude code

```powershell
winget install Anthropic.ClaudeCode
```

start a new termianl

```
claude --version
2.1.351 (Claude Code)
```

## Start Claude Code

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"
$env:ANTHROPIC_AUTH_TOKEN = "llama-cpp"
$env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "131072"
$env:API_TIMEOUT_MS = "3600000"
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = "qwen3-coder"
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = "qwen3-coder"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "qwen3-coder"

cd ~\git\Hugging-Face-LLM-Course\claude-code\
claude --model qwen3-coder
```