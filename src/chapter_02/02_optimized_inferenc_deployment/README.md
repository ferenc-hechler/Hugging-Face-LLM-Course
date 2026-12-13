# Docker command Windows



## start docker model server

```
docker run  --rm \
    --device /dev/dxg \
    --device /dev/dri \
    -v /usr/lib/wsl:/usr/lib/wsl \
    --ipc=host \
    --shm-size 1g \
    -p 8080:80 \
    -v ~/.cache/huggingface:/data \
    ghcr.io/huggingface/text-generation-inference:3.3.7-intel-xpu \
    --model-id HuggingFaceTB/SmolLM2-360M-Instruct \
    --cuda-graphs 0
```


CPU

```
docker run  --rm \
    --device /dev/dxg \
    --device /dev/dri \
    -v /usr/lib/wsl:/usr/lib/wsl \
    --ipc=host \
    --shm-size 1g \
    -p 8080:80 \
    -v ~/.cache/huggingface:/data \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id HuggingFaceTB/SmolLM2-360M-Instruct \
    --cuda-graphs 0

docker run  --rm \
    --shm-size 1g \
    -p 8080:80 \
    -v ~/.cache/huggingface:/data \
    ghcr.io/huggingface/text-generation-inference:3.3.7-intel-cpu \
    --model-id HuggingFaceTB/SmolLM2-360M-Instruct

```



```
docker run --device /dev/dri ^
    --group-add 44 ^
    --group-add 990 ^
    --shm-size 1g ^
    -p 8080:80 ^
    -v ~/.cache/huggingface:/data ^
    ghcr.io/huggingface/text-generation-inference:3.3.7-intel-xpu ^
    --model-id HuggingFaceTB/SmolLM2-360M-Instruct ^
    --cuda-graphs 0
```

```
docker run --rm --privileged --cap-add=sys_nice ^
    --device /dev/dri ^
    --group-add 44 ^
    --group-add 990 ^
    --ipc=host ^
    --shm-size 1g ^
    --net=host ^
    -p 8080:80 ^
    -v ~/.cache/huggingface:/data ^
    ghcr.io/huggingface/text-generation-inference:latest-intel-xpu ^
    --model-id HuggingFaceTB/SmolLM2-360M-Instruct ^
    --cuda-graphs 0
```


```
docker run -it --rm --privileged --cap-add=sys_nice ^
    --device /dev/dri ^
    --ipc=host ^
    -v /dev/dri/by-path:/dev/dri/by-path ^
    --entrypoint "" ^
    intel/intel-extension-for-pytorch:2.8.10-xpu ^
    /bin/sh
```

```
docker run --rm --privileged --cap-add=sys_nice \
    --device /dev/dri \
    --ipc=host \
    -v /dev/dri/by-path:/dev/dri/by-path \
    intel/intel-extension-for-pytorch:2.8.10-xpu \
    python -c "import torch; print(torch.xpu.is_available())"

docker run --rm --privileged --cap-add=sys_nice \
    --device /dev/dri \
    --ipc=host \
    -v /dev/dri/card0:/dev/dri/card0 \
    -v /dev/dri/card0:/dev/dri/renderD128 \
    intel/intel-extension-for-pytorch:2.8.10-xpu \
    python -c "import torch; print(torch.xpu.is_available())"


docker run --rm --privileged --cap-add=sys_nice \
    --device /dev/dri \
    --ipc=host \
    -v /dev/dri/card0:/dev/dri/card0 \
    -v /dev/dri/card0:/dev/dri/renderD128 \
    intel/intel-extension-for-pytorch:2.6.10-xpu \
    python -c "import torch; print(torch.xpu.is_available())"


docker run -it --rm --privileged --cap-add=sys_nice \
    --device /dev/dri \
    --group-add 44 \
    --group-add 990 \
    --ipc=host \
    -v /dev/dri/by-path:/dev/dri/by-path \
    intel/intel-extension-for-pytorch:2.6.10-xpu \
    /bin/bash

docker run -it --rm \
    --device /dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" \
    --group-add "$(getent group render | cut -d: -f3)" \
    --ipc=host \
    intel/intel-extension-for-pytorch:2.6.10-xpu \
    /bin/bash

--------------------------------------------------------
# WIP
docker run -it --rm \
    --device /dev/dxg \
    --device /dev/dri \
    --ipc=host \
    intel/intel-extension-for-pytorch:2.6.10-xpu \
    /bin/bash

  unset LD_LIBRARY_PATH
  unset LIBRARY_PATH
  export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
  python -c "import torch; print(torch.xpu.is_available(), torch.xpu.device_count())"

```

```
docker run -it --rm --privileged --cap-add=sys_nice \
    --device /dev/dri \
    --ipc=host \
    -v /dev/dri/by-path:/dev/dri/by-path \
    intel/intel-extension-for-pytorch:2.8.10-xpu \
    /bin/sh
```




# Installation von sycl-ls

## Voraussetzungen

* Ein laufendes Linux-System bzw. eine WSL-Distribution (z. B. Ubuntu).
* Ausreichend freier Speicherplatz (das `intel-basekit` belegt mehrere Gigabyte).
* Werkzeuge wie `wget` und `gpg` installiert.


## clinfo 

```
sudo apt install -y clinfo ocl-icd-libopencl1 intel-opencl-icd
```

check

```
clinfo -ls
```


## Schritte zur Installation

1. **Intel-GPG-Schlüssel und oneAPI-APT-Repository hinzufügen**

   Lade den öffentlichen Schlüssel von Intel herunter und trage das offizielle oneAPI-Repository ein:

```bash
   wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
     | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null

   echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
     | sudo tee /etc/apt/sources.list.d/oneAPI.list

   sudo apt-get update
```

2. **Intel oneAPI Base Toolkit (`intel-basekit`) installieren**

   Installiere das Paket über `apt`:

```bash
   sudo apt-get install -y intel-basekit
```

   *(Falls `intel-basekit` in deiner Distribution nicht gefunden wird, suche mit `apt-cache search oneapi` nach dem passenden Metapaket oder nutze den offiziellen Installer von Intel.)*

3. **Umgebungsvariablen aktivieren und `sycl-ls` ausführen**

   Lade die oneAPI-Umgebung und starte `sycl-ls`, um verfügbare SYCL-Geräte anzuzeigen:

```bash
   source /opt/intel/oneapi/setvars.sh
   sycl-ls
```

## Überprüfung

* `sudo apt-get update` läuft ohne GPG- oder Repository-Fehler durch.
* Nach der Installation existiert das Verzeichnis `/opt/intel/oneapi/`.
* `sycl-ls` gibt eine Liste erkannter Geräte (z. B. `level_zero:gpu`, `opencl:gpu` oder `opencl:cpu`) aus.


# Windows build llama.cpp

## Instal OneAPI

https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit-download.html

## clone llama.cpp

## configure build

### set oneAPI env 

start "Intel oneAPI command Prompt for Intel 64 for Visual Studio 2026"

or set vars using

```
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2026
```

### configure cmake

```
cmake --preset x64-windows-sycl-release
```

```
cmake --build build-x64-windows-sycl-release --config Release -j
```

## Start llama.cpp server

```
curl -L -O https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/blob/main/smollm2-1.7b-instruct-q4_k_m.gguf

build-x64-windows-sycl-release\bin\llama-server.exe ^
    -m  smollm2-1.7b-instruct-q4_k_m.gguf ^
    --host 0.0.0.0 ^
    --port 8080 ^
    -c 4096 ^
    --n-gpu-layers 1
```

## Start gemma4 26b with llama.cpp

```
erzeuge einen llama.ccp llama-server aufruf um ein gemma4 Modell 26B zu starten 
mit einem möglichst großen Context (256k). 
llama.cpp wurde für Intel Arc Pro B60 (SYCL) compiliert. 
Ein Beispielaufruf des SMOL Modells sieht so aus:

[...] siehe oben [...]
```

Response:

Wichtige Parameter & VRAM-Hinweise für 256k auf der Arc Pro B60

- Kontext & Parallelität (-c 262144 -np 1): 262144 ist das volle 256K-Kontextfenster von Gemma 4 26B. Mit -np 1 bleibt der KV-Cache auf einen einzigen Slot beschränkt, was bei großen Kontexten deutlich Speicher spart.   
- Offload, Flash Attention & KV-Cache (-ngl 99 -fa on -ctk q8_0 -ctv q8_0): -ngl 99 lagert alle unterstützten Layer auf die GPU aus. Flash Attention (-fa on) und quantisierter KV-Cache (q8_0) reduzieren Speicherbedarf und Bandbreitenlast bei langen Kontexten.   
- 24 GB VRAM Limit bei 256k: Eine 4-Bit-Variante (UD-Q4_K_M / Q4_K_M) belegt bereits rund 15,5–16 GB; größere Quantisierungen wie Q8_0 (~26,9 GB) passen nicht in 24 GB VRAM. Falls bei 262144 Tokens der VRAM auf einer einzelnen Arc Pro B60 knapp wird oder ein Display mitläuft:   
  - -c schrittweise senken (z. B. auf 131072 oder 65536), bis es stabil und flott läuft.
  - Alternativ ein schmaleres 4-Bit-Quant wie IQ4_XS (~14,2 GB) oder Q4_K_S (~15,8 GB) nutzen.   
- Empfohlene Sampling-Werte für Gemma 4: Falls du die Parameter server- oder clientseitig setzt, empfiehlt Google für Gemma 4 temperature=1.0, top_p=0.95 und top_k=64.   

```
curl -L -O https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf

build-x64-windows-sycl-release\bin\llama-server.exe ^
    -m gemma-4-26B-A4B-it-UD-Q4_K_M.gguf ^
    --host 0.0.0.0 ^
    --port 8080 ^
    -c 262144 ^
    -np 1 ^
    -ngl 99 ^
    -fa on ^
    -ctk q8_0 ^
    -ctv q8_0
```


# llama.cpp with Vulkan

## Install Vulkan SDK

https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#vulkan

## configure build

```
rmdir /s /q build-x64-windows-vulkan-release
mkdir C:\b\vk

cmake -S C:\Users\micro\source\repos\llama.cpp -B C:\b\vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build C:\b\vk --config Release -j
```

## start llama.cpp server

```
C:\b\vk\bin\Release\llama-server.exe ^
    -m C:\Users\micro\source\repos\llama.cpp\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf ^
    --host 0.0.0.0 ^
    --port 8080 ^
    -c 4096 ^
    -np 1 ^
    -ngl 99 ^
    -fa on ^
    -ctk q8_0 ^
    -ctv q8_0 ^
    -lv 4
 ```

 
## with w64devkit

see https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#vulkan

Start w64devkit.exe shell.

Get Vulkan SDK version:

``` 
~ $ ls /VulkanSDK/
1.4.363.1
```

build in short folder to avoid too long path issues

```
SDK_VERSION=1.4.363.1
cp /VulkanSDK/$SDK_VERSION/Bin/glslc.exe $W64DEVKIT_HOME/bin/
cp /VulkanSDK/$SDK_VERSION/Lib/vulkan-1.lib $W64DEVKIT_HOME/lib/
cp -r /VulkanSDK/$SDK_VERSION/Include/* $W64DEVKIT_HOME/include/
cat > $W64DEVKIT_HOME/lib/pkgconfig/vulkan.pc <<EOF
Name: Vulkan-Loader
Description: Vulkan Loader
Version: $SDK_VERSION
Libs: -lvulkan-1
EOF
```
 
 