# Test runs SFT

## base model (not instruction trained)

```
$ python 02_use_sft_trained_model.py HuggingFaceTB/SmolLM2-135M
```

Log:

```
W1215 11:24:21.656000 14068 Lib\site-packages\torch\utils\_pytree.py:646] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
W1215 11:24:21.723000 14068 Lib\site-packages\torch\utils\_pytree.py:646] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
Using device: xpu

Loading weights:   0%|          | 0/272 [00:00<?, ?it/s]
Loading weights:  34%|███▍      | 93/272 [00:00<00:00, 905.00it/s]
Loading weights: 100%|██████████| 272/272 [00:00<00:00, 1504.85it/s]
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is gravity?<|im_end|>

<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is gravity?<|im_end|>
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
What is gravity?fitting
```

## Trained model

```
$ python 02_use_sft_trained_model.py sft_output/v1
```

Log:

```
W1215 11:29:41.576000 13000 Lib\site-packages\torch\utils\_pytree.py:646] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
W1215 11:29:41.632000 13000 Lib\site-packages\torch\utils\_pytree.py:646] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
Using device: xpu

Loading weights:   0%|          | 0/272 [00:00<?, ?it/s]
Loading weights:  31%|███▏      | 85/272 [00:00<00:00, 843.98it/s]
Loading weights: 100%|██████████| 272/272 [00:00<00:00, 2445.45it/s]
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is gravity?<|im_end|>

<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is gravity?<|im_end|>
<|im_start|>assistant
Gravity is the force that holds the Earth and the other planets in orbit around the Sun. It is a force that pulls everything in the universe towards the center of the Earth.

Gravity is a force that is attractive, but not a force that is repulsive. This means that if you were to throw a stone into the air, it would not fall back to Earth. This is because gravity is a force that is attractive, but not a force that is repulsive.

Gravity is a force that is attractive, but not a force that is repulsive. This means that if you were to throw a stone into the air, it would not fall back to Earth. This is because gravity is a
```