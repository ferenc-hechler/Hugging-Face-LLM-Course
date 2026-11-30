# Intel ARC Pro im Docker Container verwenden

# Docker command Windows

```
$ ls -la /dev/dri

  total 0
  drwxr-xr-x  2 root root         80 Nov 30 10:35 .
  drwxr-xr-x 15 root root       3860 Nov 30 10:53 ..
  crw-rw----  1 root video  226,   0 Nov 30 10:39 card0
  crw-rw----  1 root render 226, 128 Nov 30 10:39 renderD128
```

```
$ getent group video render

  video:x:44:feri
  render:x:990:
```

--> groupadd 44 990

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


# Install GPU support

```
sudo apt update
sudo apt install -y wget gpg

wget -qO- https://repositories.intel.com/gpu/intel-graphics.key | sudo gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg
echo "deb [signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble client" | sudo tee /etc/apt/sources.list.d/intel-gpu-noble.list

sudo apt update
sudo apt install -y intel-opencl-icd libze1 libze-dev libze-intel-gpu1

sudo apt install -y intel-oneapi-runtime-dpcpp-sycl-opencl-cpu
```
