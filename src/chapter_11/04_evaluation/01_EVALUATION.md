# LightEval


LightEval does not work under Windows.
I got it this far:


## install from main branch

### sparse checkout 

sparse checkout project without tests/ folder which contains invalid filenames for Window ("|" and ":" characters).

```
cd %USERPROFILE%\git
git clone --filter=blob:none --no-checkout https://github.com/huggingface/lighteval.git
cd lighteval
git sparse-checkout init --cone
git sparse-checkout set --skip-checks
```

edit file cd %USERPROFILE%/git/lighteval/.git/info/sparse-checkout

```
/*
!tests/
```

```
cd %USERPROFILE%\git\lighteval
git -c core.protectNTFS=false checkout
```

### install with pip

```
cd %USERPROFILE%\git\lighteval
pip install --upgrade --no-deps .
```

## run lighteval against merged LORA model

```
cd %USERPROFILE%/git/Hugging-Face-LLM-Course/src/chapter_11/03_LORA
lighteval accelerate "model_name=lora_output/v1_merged,dtype=bfloat16,batch_size=1" "mixeval_easy" --max-samples 40
```

starts working, but then stops, as data is written containing invalid characters:

```
NotADirectoryError: [WinError 267] Der Verzeichnisname ist ungültig: 'C:/Users/micro/.cache/huggingface/lighteval/lora_output/v1_merged/5c08a8364d91fd97/mixeval_easy:multichoice|0'
```


