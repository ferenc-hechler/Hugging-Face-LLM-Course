# LightEval

```
pip install lighteval
```

https://huggingface.co/docs/lighteval/en/quicktour

```
lighteval accelerate ^
    "model_name=../03_LORA/lora_output/v1_merged" ^
    --max-samples 40 ^
    --output-dir "./results" ^
    --save-details true ^
    "mmlu|anatomy|0|0" ^
    "mmlu|high_school_biology|0|0" ^
    "mmlu|high_school_chemistry|0|0" ^
    "mmlu|professional_medicine|0|0"
```

```
lighteval accelerate ^
    "model_name=../03_LORA/lora_output/v1_merged" ^
    --max-samples 40 ^
    --output-dir "./results" ^
    --save-details true ^
    "truthfulqa:mc"
```


