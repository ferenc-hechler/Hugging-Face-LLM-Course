# Intel Arc + PyTorch XPU auf WSL2 (Ubuntu 26.04)

Dieses Dokument beschreibt das aktuell funktionierende Setup fuer Intel Arc mit PyTorch XPU in WSL2.

## Verifizierter Stand

- WSL2: Ubuntu 26.04
- Python: 3.12.x
- PyTorch: `torch==2.6.0+xpu`
- Torchvision: `torchvision==0.21.0+xpu`
- Ergebnis:
  - `torch.xpu.is_available() == True`
  - `torch.xpu.device_count() == 1`
  - Device: `Intel(R) Graphics [0xe211]`

## Wichtige Hinweise

- Fuer PyTorch-XPU **kein** `source /opt/intel/oneapi/setvars.sh` verwenden.
- `LD_LIBRARY_PATH` und `LIBRARY_PATH` in der Session leer lassen.
- Mit `torch==2.15.0+xpu` gab es in diesem Setup Segfaults.

## Systempakete

```bash
sudo apt update
sudo apt install -y intel-opencl-icd libze1 libze-dev libze-intel-gpu1 libze-intel-gpu-legacy1-1
```

Optional pruefen:

```bash
ldconfig -p | grep -E "libze_loader|libze_intel_gpu|libOpenCL"
```

## Virtuelle Umgebung erstellen

```bash
python3.12 -m venv ~/venv/pytorchxpu-stable
source ~/venv/pytorchxpu-stable/bin/activate
python -m pip install -U pip setuptools wheel
```

## PyTorch XPU installieren

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/xpu "torch==2.6.0+xpu" "torchvision==0.21.0+xpu"
```

## Empfohlene Laufzeit-Umgebung

```bash
source ~/venv/pytorchxpu-stable/bin/activate
unset LD_LIBRARY_PATH
unset LIBRARY_PATH
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
```

## Schnelltest

```bash
python - << 'PY'
import torch
print("torch:", torch.__version__)
print("xpu available:", torch.xpu.is_available())
print("xpu count:", torch.xpu.device_count())
x = torch.tensor([1.0, 2.0, 3.0], device="xpu")
print("tensor:", x, "device:", x.device)
PY
```

## Diagnose

```bash
python intel-arc/check_xpu.py
```

Hinweis: Im `ctypes`-Block von `check_xpu.py` koennen `libur_loader`/`libsycl` als `FAIL` erscheinen. Entscheidend ist, ob `torch.xpu.is_available()` true ist und ein Tensor auf `xpu` funktioniert.

## Troubleshooting

### Segfault bei `torch.xpu`

- Auf die oben verifizierte Kombination wechseln (`2.6.0+xpu`).
- Eine frische venv verwenden.
- Sicherstellen, dass `setvars.sh` nicht aktiv ist.

### `torch.xpu.is_available() == False`

```bash
ldconfig -p | grep -E "libze_loader|libze_intel_gpu|libOpenCL"
```

Falls noetig, Systempakete erneut installieren.

### Ubuntu Mirror Ausfaelle

Bei `apt update` Problemen den Canonical Status pruefen:

`https://status.canonical.com/`

## Lockfile speichern

```bash
python -m pip freeze > requirements-lock.txt
```
