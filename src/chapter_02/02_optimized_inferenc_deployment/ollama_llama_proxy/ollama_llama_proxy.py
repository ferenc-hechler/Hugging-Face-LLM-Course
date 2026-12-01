# ollama_llama_proxy.py
#
# PURPOSE: VS Code Copilot (as of May 2026) only supports Ollama as a local model
# provider. This proxy pretends to BE Ollama on port 11434 so VS Code Copilot can
# connect to it, while secretly forwarding every request to your real llama.cpp
# server running on localhost:8080.
#
# Flow:
#   VS Code Copilot  -->  this proxy (port 11434, speaks Ollama API)
#                              |
#                              v
#                     llama.cpp server (port 8080, speaks OpenAI-compatible API)
#
# VS Code Copilot calls TWO different paths depending on its version / mode:
#   - Older / chat mode:  POST /v1/chat/completions  (OpenAI Chat Completions style)
#   - Newer / agent mode: POST /v1/responses         (OpenAI Responses API style)
# Both arrive at THIS proxy on port 11434 and are forwarded to llama.cpp.
# llama.cpp only speaks Chat Completions, so /v1/responses is translated on the fly.
#
# Configure VS Code: Settings -> "GitHub Copilot: Local Provider" -> Ollama
# Make sure llama.cpp is already running with --port 8080 before starting this proxy.

import json
import http.server
import urllib.request
import urllib.error
from datetime import datetime

# --- Configuration ---
LLAMA_HOST = "localhost"          # llama.cpp server host
LLAMA_PORT = 8080                 # llama.cpp server port
PROXY_PORT = 11434                # must match Ollama's default so VS Code finds it
MODEL_NAME = "huihui-qwen3:latest"  # Ollama REQUIRES the 'name:tag' format


def forward_to_llama(path, body):
    """Send a non-streaming POST to llama.cpp and return (status_code, response_text)."""
    data = json.dumps(body).encode()
    print(f"[proxy] -> llama.cpp POST {path}  (non-stream)")
    print(f"[proxy]    body: {json.dumps(body)[:300]}")
    req = urllib.request.Request(
        f"http://{LLAMA_HOST}:{LLAMA_PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req) as resp:
        response_text = resp.read().decode()
        print(f"[proxy] <- llama.cpp {resp.status}  response: {response_text[:300]}")
        return resp.status, response_text


def forward_stream_to_llama(path, body, wfile):
    """Pipe SSE chunks from llama.cpp directly to the client."""
    data = json.dumps(body).encode()
    print(f"[proxy] -> llama.cpp POST {path}  (streaming)")
    print(f"[proxy]    body: {json.dumps(body)[:300]}")
    req = urllib.request.Request(
        f"http://{LLAMA_HOST}:{LLAMA_PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req) as resp:
        chunk_count = 0
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            wfile.write(chunk)
            wfile.flush()
            chunk_count += 1
        print(f"[proxy] <- llama.cpp stream finished ({chunk_count} chunks)")


def llamacpp_response_to_ollama(json_body):
    """
    Translate the llama.cpp Response body into an Ollama-style response body.
    
    llama.ccp:
    
    {
      "choices": [
        {
          "finish_reason": "stop",
          "index": 0,
          "message": {
            "role": "assistant",
            "content": "Once upon a time, in a world where magic and technology coexisted, there was a young wizard named Smol. He was an apprentice to the greatest wizard of the land, named Bigg. Smol was known for his incredible wit and his magical skills were unmatched.\n\nOne day, a powerful sorcerer, named Shaddow, decided to play a prank on the people. He cast a spell to make all the magical objects in the kingdom disappear. Smol was the first to learn of this prank.\n\nHe quickly went to Bigg and told him about the disappearance of all magical objects. Bigg was frantic with worry. He asked Smol to find the sorcerer, Shaddow, and return the magical objects.\n\nSmol was determined to succeed. He set out on a journey, using his magical skills and wit to find Shaddow. He searched for days, until he finally located the sorcerer's castle.\n\nShaddow was a powerful sorcerer and he was not to be underestimated. But Smol was not afraid. He knew that he had Bigg's trust and he was confident in his own abilities.\n\nSmol used his knowledge of magic to his advantage. He used the elements of nature - fire, water, earth, and air - against Shaddow. He cast a spell to summon a storm and he used the lightning to blast the castle's walls.\n\nSmol fought bravely, but he knew that he was no match for Shaddow's power. He needed Bigg's help. But Bigg was nowhere to be found.\n\nSmol was alone and he was in grave danger. But he knew that he had to try. He cast a spell to summon Bigg. And just like that, Bigg appeared before Smol.\n\nTogether, they fought against Shaddow. Bigg used his magic to shield them from the sorcerer's spells and Smol used his wit to outsmart Shaddow. They fought hard, but Smol's quick thinking and Bigg's power eventually won.\n\nShaddow was defeated and the magical objects were returned to the kingdom. Smol was hailed as a hero and he was given a medal for his bravery. From that day on, the kingdom was safe from Shaddow's pranks.\n\nAnd Smol, the young wizard, continued to learn from Bigg and grow in power. He became a great wizard in his own right, and he protected the kingdom from any evil forces that dared to threaten it.\n\nAnd so, the tale of Smol, the brave wizard, and his battle against Shaddow became a legend, a tale of courage, wit, and friendship that was told for generations."
          }
        }
      ],
      "created": 1796155618,
      "model": "smollm2-1.7b-instruct-q4_k_m.gguf",
      "system_fingerprint": "b12885-db503b89f",
      "object": "chat.completion",
      "usage": {
        "completion_tokens": 581,
        "prompt_tokens": 34,
        "total_tokens": 615,
        "prompt_tokens_details": {
          "cached_tokens": 33
        }
      },
      "id": "chatcmpl-ATmOIvk5zfnu99VllwIPHUqspGVPtD4d",
      "timings": {
        "cache_n": 33,
        "prompt_n": 1,
        "prompt_ms": 23.833000000000002,
        "prompt_per_token_ms": 23.833000000000002,
        "prompt_per_second": 41.958628792011076,
        "predicted_n": 581,
        "predicted_ms": 15224.26,
        "predicted_per_token_ms": 26.248724137931035,
        "predicted_per_second": 38.097089776448904
      }
    }

    OLLAMA:
    
    {
      "model": "gemma3:270m",
      "created_at": "2026-12-01T20:14:30.9681036Z",
      "message": {
        "role": "assistant",
        "content": "The old lighthouse keeper, Silas, squinted at the churning grey sea. The wind howled a mournful song, a constant reminder of the storm brewing on the horizon. He’d seen countless storms, felt the salty spray kiss his face, but this one felt different. It wasn’t the usual fury of the wind, but a deep, unsettling sadness that clung to the air. \n\nSilas was a man weathered by time and the relentless rhythm of the sea. He knew the rhythm of the tides, the ebb and flow of the waves, and the whispers of the wind. But this one felt different. It felt like the sea was trying to tell him something, a secret he couldn't quite grasp.\n\nHe’d spent his life guarding the lighthouse, a sentinel against the darkness. He’d seen countless ships pass by, their hulls scarred and weathered, their lights flickering like dying embers. He’d felt the tremor of the waves, the chilling touch of the wind, the desperate cry of the seagulls.\n\nOne particularly stormy evening, the sea roared to life. Waves crashed against the rocks, the wind whipped through the rigging, and the darkness swallowed the world. Silas felt a cold knot tighten in his stomach. He could almost hear the mournful cries of the sea, the mournful whispers of the wind.\n\nHe closed his eyes, and the world dissolved into a swirling vortex of gray. He felt a strange sense of disorientation, a pull towards the shore. He felt a prickling on his skin, a sense of being watched.\n\nThen, he saw it.\n\nA flicker of light, barely visible in the darkness. A distant flicker, a single, defiant beacon against the encroaching gloom.\n\nSilas opened his eyes, his heart pounding in his chest. He slowly raised his head, his gaze searching the churning water.\n\nThere, nestled amongst the jagged rocks, was a small, weathered wooden chest. It was old, its wood scarred and worn, but its interior held a strange, almost otherworldly beauty.\n\nHe reached for it, his fingers trembling as he lifted the heavy lid. Inside, nestled on a bed of faded velvet, was a single, perfect seashell.\n\nHe didn't know what it was, but he knew it was beautiful. He knew it was something he had found in the depths of the ocean, a relic of a forgotten past.\n\nAs he held the seashell, a faint whisper drifted through the air. It was a whisper of hope, a promise of a future he had never imagined.\n\nSilas closed the chest and returned to his work, the storm still raging outside. But he wasn't alone. He had a secret, a piece of the ocean's sorrow, and he knew he had to protect it. He had to keep the lighthouse shining, and the sea, forever, in his heart. The wind still howled, but now, it carried a different song, a song of resilience, of beauty, and of the enduring power of hope. The sea, he realized, was not just a monster, but a guardian, and he was its protector.\n"
      },
      "done": true,
      "done_reason": "stop",
      "total_duration": 2777668700,
      "load_duration": 3500100,
      "prompt_eval_count": 13,
      "prompt_eval_cached_count": 8,
      "prompt_eval_duration": 19701000,
      "eval_count": 642,
      "eval_duration": 2116754000
    }
    """
    def ms_to_ns(value):
        try:
            return int(float(value) * 1_000_000)
        except (TypeError, ValueError):
            return 0

    if isinstance(json_body, str):
        json_body = json.loads(json_body)

    choices = json_body.get("choices") or []
    first_choice = choices[0] if choices else {}

    message = first_choice.get("message", {})
    role = message.get("role", "assistant")
    content = message.get("content")

    # Some completion-style payloads provide text directly on choice.
    if content is None:
        content = first_choice.get("text", "")

    usage = json_body.get("usage", {})
    prompt_tokens_details = usage.get("prompt_tokens_details", {})
    timings = json_body.get("timings", {})

    prompt_eval_duration = ms_to_ns(timings.get("prompt_ms"))
    eval_duration = ms_to_ns(timings.get("predicted_ms"))
    total_duration = prompt_eval_duration + eval_duration

    return {
        "model": json_body.get("model", MODEL_NAME),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "message": {
            "role": role,
            "content": content or "",
        },
        "done": True,
        "done_reason": first_choice.get("finish_reason") or "stop",
        "total_duration": total_duration,
        "load_duration": 0,
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "prompt_eval_cached_count": prompt_tokens_details.get("cached_tokens", 0),
        "prompt_eval_duration": prompt_eval_duration,
        "eval_count": usage.get("completion_tokens", 0),
        "eval_duration": eval_duration,
    }


def responses_to_chat_completions(parsed):
    """
    Translate an OpenAI Responses API request body into a Chat Completions body.

    The Responses API (used by newer VS Code Copilot) differs from Chat Completions:
      - "input" (string or list) instead of "messages"
      - "instructions" instead of a system message
      - no "stream" at the top level (streaming is implied differently)

    We normalise everything into the Chat Completions format that llama.cpp understands.
    """
    messages = []

    # "instructions" becomes a system message
    instructions = parsed.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    # "input" can be a plain string or a list of message objects
    input_field = parsed.get("input", [])
    if isinstance(input_field, str):
        messages.append({"role": "user", "content": input_field})
    elif isinstance(input_field, list):
        for item in input_field:
            role = item.get("role", "user")
            content = item.get("content", "")
            # content can itself be a list of content parts
            if isinstance(content, list):
                text_parts = [
                    p.get("text", "") for p in content if p.get("type") == "text"
                ]
                content = "\n".join(text_parts)
            messages.append({"role": role, "content": content})

    chat_body = {
        "model": parsed.get("model", MODEL_NAME),
        "messages": messages,
        "stream": parsed.get("stream", False),
    }

    # Pass through optional sampling params if present
    for key in ("temperature", "top_p", "max_tokens", "stop"):
        if key in parsed:
            chat_body[key] = parsed[key]

    return chat_body


class OllamaProxyHandler(http.server.BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        print(f"[proxy] {self.command} {self.path} -> {args[0] if args else ''}")

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length)) if length else {}

    # ------------------------------------------------------------------
    # HEAD handlers
    # ------------------------------------------------------------------
    def do_HEAD(self):
        print(f"[proxy] HEAD {self.path}")
        if self.path in ("/", "/api/version", "/api/tags", "/v1/models"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()
    
    # ------------------------------------------------------------------
    # GET handlers
    # ------------------------------------------------------------------
    def do_GET(self):
        print(f"[proxy] GET {self.path}")

        if self.path in ("/", "/api/version"):
            print(f"[proxy]   -> version probe, returning 0.6.4")
            self.send_json(200, {"version": "0.6.4"})

        elif self.path == "/api/tags":
            print(f"[proxy]   -> /api/tags probe, advertising model '{MODEL_NAME}'")
            self.send_json(200, {
                "models": [
                    {
                        "name": MODEL_NAME,
                        "model": MODEL_NAME,
                        "modified_at": datetime.utcnow().isoformat() + "Z",
                        "size": 22000000000,
                        "digest": "aaaaaaaaaaaaaaaa",
                        "details": {
                            "parent_model": "",
                            "format": "gguf",
                            "family": "qwen3",
                            "families": ["qwen3"],
                            "parameter_size": "27B",
                            "quantization_level": "Q6_K"
                        }
                    }
                ]
            })

        elif self.path == "/v1/models":
            print(f"[proxy]   -> /v1/models probe, advertising model '{MODEL_NAME}'")
            self.send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_NAME,
                    "object": "model",
                    "created": int(datetime.utcnow().timestamp()),
                    "owned_by": "local"
                }]
            })

        else:
            print(f"[proxy]   -> UNHANDLED GET '{self.path}'")
            self.send_json(404, {"error": f"Unhandled GET: {self.path}"})

    # ------------------------------------------------------------------
    # POST handlers
    # ------------------------------------------------------------------
    def do_POST(self):
        try:
            parsed = self.read_body()
            is_stream = parsed.get("stream", False)
            print(f"[proxy] POST {self.path}  stream={is_stream}")

            # --- /api/show --- VS Code calls this after /api/tags to get model details
            if self.path == "/api/show":
                model = parsed.get("model", MODEL_NAME)
                print(f"[proxy]   -> /api/show for '{model}', returning model details")
                self.send_json(200, {
                    "model": MODEL_NAME,
                    "modelfile": f"FROM {MODEL_NAME}",
                    "parameters": "temperature 1.0\ntop_p 0.95",
                    "template": "{{ .Prompt }}",
                    "details": {
                        "parent_model": "",
                        "format": "gguf",
                        "family": "qwen3",
                        "families": ["qwen3"],
                        "parameter_size": "27B",
                        "quantization_level": "Q6_K"
                    },
                    "model_info": {
                        "general.architecture": "qwen3",
                        "general.parameter_count": 27000000000,
                        "general.quantization_version": 2,
                        "qwen3.context_length": 65000,
                        "qwen3.attention.head_count": 32,
                    },
                    "capabilities": ["completion", "tools"]
                })

            # --- /api/chat -> /v1/chat/completions (Ollama native chat path) ---
            elif self.path == "/api/chat":
                llama_body = {
                    "model": MODEL_NAME,
                    "messages": parsed.get("messages", []),
                    "stream": is_stream,
                    "temperature": parsed.get("options", {}).get("temperature"),
                    "top_p": parsed.get("options", {}).get("top_p"),
                }
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    forward_stream_to_llama("/v1/chat/completions", llama_body, self.wfile)
                else:
                    status, body = forward_to_llama("/v1/chat/completions", llama_body)
                    json_response = json.loads(body)
                    ol_json_response = llamacpp_response_to_ollama(json_response)
                    ol_body = json.dumps(ol_json_response)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(ol_body.encode())

            # --- /api/generate -> /v1/completions ---
            elif self.path == "/api/generate":
                llama_body = {
                    "model": MODEL_NAME,
                    "prompt": parsed.get("prompt", ""),
                    "stream": is_stream,
                }
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    forward_stream_to_llama("/v1/completions", llama_body, self.wfile)
                else:
                    status, body = forward_to_llama("/v1/completions", llama_body)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body.encode())

            # --- /v1/chat/completions ---
            # VS Code Copilot calls this DIRECTLY on port 11434 (bypassing /api/chat).
            # We just forward it straight through to llama.cpp on port 8080.
            elif self.path == "/v1/chat/completions":
                parsed["model"] = parsed.get("model", MODEL_NAME)
                print(f"[proxy]   -> /v1/chat/completions passthrough to llama.cpp")
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    forward_stream_to_llama("/v1/chat/completions", parsed, self.wfile)
                else:
                    status, body = forward_to_llama("/v1/chat/completions", parsed)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body.encode())

            # --- /v1/responses ---
            # Newer VS Code Copilot agent mode uses the OpenAI Responses API.
            # llama.cpp doesn't speak this; we translate it to Chat Completions first.
            elif self.path == "/v1/responses":
                print(f"[proxy]   -> /v1/responses (Responses API) -> translating to Chat Completions")
                chat_body = responses_to_chat_completions(parsed)
                is_stream = chat_body.get("stream", False)
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    forward_stream_to_llama("/v1/chat/completions", chat_body, self.wfile)
                else:
                    status, body = forward_to_llama("/v1/chat/completions", chat_body)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body.encode())

            else:
                print(f"[proxy]   -> UNHANDLED POST '{self.path}' body={json.dumps(parsed)[:300]}")
                self.send_json(404, {"error": f"Unhandled POST: {self.path}"})

        except Exception as e:
            print(f"[proxy] ERROR on {self.path}: {e}")
            self.send_json(500, {"error": str(e)})


if __name__ == "__main__":
    server = http.server.HTTPServer(("0.0.0.0", PROXY_PORT), OllamaProxyHandler)
    print("=" * 60)
    print("Ollama <-> llama.cpp proxy")
    print("=" * 60)
    print(f"  Listening (as Ollama):  http://0.0.0.0:{PROXY_PORT}")
    print(f"  Forwarding to llama.cpp: http://{LLAMA_HOST}:{LLAMA_PORT}")
    print(f"  Advertised model name:   {MODEL_NAME}")
    print()
    print("Handled routes:")
    print("  GET  /api/version, /api/tags, /v1/models")
    print("  POST /api/show, /api/chat, /api/generate")
    print("  POST /v1/chat/completions  <- VS Code Copilot (chat mode)")
    print("  POST /v1/responses         <- VS Code Copilot (agent mode)")
    print()
    print("In VS Code: Settings -> 'GitHub Copilot: Local Provider' -> Ollama")
    print(f"            Model: {MODEL_NAME}")
    print("=" * 60)
    server.serve_forever()