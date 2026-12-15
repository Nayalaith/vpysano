<h1 align="center">Vpysano (Вписано)</h1>

<p align="center">
  <img src="assets/vpisano-teaser.png" width="100%" alt="Vpysano rewrites a neon sign, a Christmas ornament, and a street poster">
</p>

Vpysano (Вписано) rewrites Russian text on a photograph so it follows the surface, light, and perspective. This release includes the model, a Russian benchmark, and an English checkpoint on AnyText.

<p align="center">
  <a href="https://nayalaith.github.io/vpysano/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-5228f4?style=for-the-badge"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/Shawerma/vpysano-russian-bench"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Russian%20bench-f5c518?style=for-the-badge"></a>
  &nbsp;
  <a href="https://huggingface.co/Shawerma/vpysano"><img alt="Hugging Face models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-vpysano-f5c518?style=for-the-badge"></a>
  &nbsp;
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-111111?style=for-the-badge"></a>
</p>

## Benchmark

Russian results are on **861 photographs** and **1,073 text regions** from RusTitW and Yandex OCR in the wild. English results are on **AnyText LAION-word**: **1,000 images** and **4,181 regions**. Sen.ACC and NED go up. LPIPS and FID go down. Scores are truncated to three decimals.

### Russian

| Model | Sen.ACC ↑ | NED ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| **Vpysano** | **0.849** | **0.958** | **0.018** | 6.420 |
| FLUX.2 without LoRA | 0.744 | 0.890 | 0.062 | 15.070 |
| FLUX.3 without LoRA | 0.527 | 0.652 | 0.053 | 11.650 |
| Kandinsky 5.0 I2I Lite SFT | 0.416 | 0.670 | 0.098 | 17.370 |
| FLUX-Text, model_512 | 0.271 | 0.714 | 0.022 | **6.340** |
| Qwen-Image-Edit | 0.035 | 0.136 | 0.073 | 22.360 |

### English · AnyText

| Model | Sen.ACC ↑ | NED ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| **Vpysano** | **0.864** | **0.946** | 0.069 | **12.224** |
| FLUX-Text, model_512 (reproduced) | 0.845 | 0.940 | 0.072 | 13.920 |
| FLUX-Text (paper) | 0.841 | 0.940 | 0.072 | 13.850 |
| FLUX-Text, full training set (paper) | 0.817 | 0.919 | **0.067** | 12.350 |
| AnyText2 (paper) | 0.791 | 0.910 | 0.173 | 29.760 |
| AnyText (paper) | 0.684 | 0.858 | 0.110 | 21.590 |
| FLUX.2 without LoRA | 0.542 | 0.642 | 0.197 | 33.090 |
| FLUX.1-Fill (paper) | 0.309 | 0.469 | 0.158 | 33.870 |
| FLUX.3 without LoRA | 0.251 | 0.343 | 0.159 | 23.350 |
| Qwen-Image-Edit | 0.012 | 0.027 | 0.251 | 79.170 |

Paper baselines are from [FLUX-Text, Table 1](https://arxiv.org/html/2505.03329v1#S3.T1). Interactive charts for the Russian comparison are on the [project page](https://nayalaith.github.io/vpysano/).

Download the benchmark and read its protocol on the [vpysano Russian bench dataset card](https://huggingface.co/datasets/Shawerma/vpysano-russian-bench).

## Examples

Real photographs. Each pair is the original frame and the line the model was asked to write.

| | Before | After |
|---|---|---|
| Taxi door · **ДОМОЙ** | <img src="assets/page/taxi_domoy-before.webp" width="280" alt="Taxi door before editing"> | <img src="assets/page/taxi_domoy.webp" width="280" alt="Taxi door reading ДОМОЙ"> |
| Book cover · **НАЛИТЬ РОМУ!** | <img src="assets/page/sails_rom-before.webp" width="280" alt="Book cover before editing"> | <img src="assets/page/sails_rom.webp" width="280" alt="Book cover reading НАЛИТЬ РОМУ"> |
| Atlas · **КАРТА МЕТРО** | <img src="assets/page/atlas_metro-before.webp" width="280" alt="Atlas cover before editing"> | <img src="assets/page/atlas_metro.webp" width="280" alt="Atlas cover reading КАРТА МЕТРО"> |
| Sign · **НЕ БОЙТЕСЬ** | <img src="assets/page/dentist_neboites-before.webp" width="280" alt="Sign before editing"> | <img src="assets/page/dentist_neboites.webp" width="280" alt="Sign reading НЕ БОЙТЕСЬ"> |
| Label · **КОЛА ХОЛОДНАЯ** | <img src="assets/page/cola-before.webp" width="280" alt="Bottle label before editing"> | <img src="assets/page/cola-after.webp" width="280" alt="Bottle label reading КОЛА ХОЛОДНАЯ"> |
| Cover · **БРАТЬЯ ГРИММ** | <img src="assets/page/strugatskie_grimm-before.webp" width="280" alt="Book cover before editing"> | <img src="assets/page/strugatskie_grimm.webp" width="280" alt="Book cover reading БРАТЬЯ ГРИММ"> |

Generated scenes, with two rewrites of the same frame.

| | Source | Edit | Edit |
|---|---|---|---|
| Pink neon | <img src="assets/page/feature-neon-before.webp" width="220" alt="Neon sign reading ЦВЕТЫ"><br>ЦВЕТЫ | <img src="assets/page/feature-neon-01.webp" width="220" alt="Neon sign reading ИСКРА"><br>ИСКРА | <img src="assets/page/feature-neon-04.webp" width="220" alt="Neon sign reading ВЕСНА"><br>ВЕСНА |
| Cinema | <img src="assets/page/feature-neon-rain-before.webp" width="220" alt="Cinema neon reading КИНО"><br>КИНО | <img src="assets/page/feature-neon-rain-03.webp" width="220" alt="Cinema neon reading ЭКРАН"><br>ЭКРАН | <img src="assets/page/feature-neon-rain-05.webp" width="220" alt="Cinema neon reading СЕАНС"><br>СЕАНС |
| Poster | <img src="assets/page/feature-poster-before.webp" width="220" alt="Street poster before editing"><br>КИНО / В ПАРКЕ | <img src="assets/page/feature-poster-01.webp" width="220" alt="Street poster reading РОК НА КРЫШЕ"><br>РОК / НА КРЫШЕ | <img src="assets/page/feature-poster-05.webp" width="220" alt="Street poster reading РИТМ ГОРОДА"><br>РИТМ / ГОРОДА |
| Ornament | <img src="assets/page/feature-ornament-before.webp" width="220" alt="Ornament reading ЗИМА"><br>ЗИМА | <img src="assets/page/feature-ornament-03.webp" width="220" alt="Ornament reading ЁЛКА"><br>ЁЛКА | <img src="assets/page/feature-ornament-05.webp" width="220" alt="Ornament reading С НОВЫМ ГОДОМ"><br>С НОВЫМ ГОДОМ! |

## How an edit is made

The model receives a masked photograph and a glyph plate. Glyphs carry the target string and its layout. Font, shadow, and color are inferred from the scene.

| Source | Mask | Glyphs | Result |
|---|---|---|---|
| <img src="assets/page/borsch-before.webp" width="200" alt="Bottles before editing"> | <img src="assets/page/borsch-masked.webp" width="200" alt="Label region masked"> | <img src="assets/page/borsch-glyph.webp" width="200" alt="Glyphs for БОРЩ ДОМАШНИЙ"> | <img src="assets/page/borsch-after.webp" width="200" alt="Label reading БОРЩ ДОМАШНИЙ"> |

English reconstruction on AnyText. The source is also the visual ground truth for these panels.

| Input | Mask | Glyphs | Prediction |
|---|---|---|---|
| <img src="assets/english/001257895_0_source.png" width="180" alt="English source"> | <img src="assets/english/001257895_0_masked_reference.png" width="180" alt="English masked scene"> | <img src="assets/english/001257895_0_glyph.png" width="180" alt="English glyph guide"> | <img src="assets/english/001257895_0_prediction.png" width="180" alt="English prediction"> |

## Models

| Checkpoint | Optimizer updates | Resolution | Weights |
|---|---:|---:|---|
| English | 20,000 | 512 | [Download](https://huggingface.co/Shawerma/vpysano/resolve/main/english/pytorch_lora_weights.safetensors) |
| Russian | 10,000 | 512 | [Download](https://huggingface.co/Shawerma/vpysano/resolve/main/russian/pytorch_lora_weights.safetensors) |

Both checkpoints are LoRA adapters on [FLUX.2 Klein base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).

## Run

```bash
git clone https://github.com/Nayalaith/vpysano.git
cd vpysano
conda create -n vpysano python=3.10 -y
conda activate vpysano
python -m pip install -r requirements.txt
```

```bash
python -m scripts.infer \
  --config_path configs/infer_english.yaml \
  --model_path /path/to/english/pytorch_lora_weights.safetensors \
  --json_path /path/to/annotations.json \
  --image_root /path/to/images \
  --output_dir outputs/quick_start \
  --max_samples 1 \
  --save-inputs
```

Use `configs/infer_russian.yaml` for Russian. Point `KLEIN_9B_BASE_MODEL_PATH` at a local copy of the base model when needed. Glyphs are rendered with `font/Arial_Unicode.ttf`.

<details>
<summary>Training, evaluation, and limitations</summary>

### Training

English training used 50,000 samples from [AnyWord-3M](https://modelscope.cn/datasets/iic/AnyWord-3M/summary). The Russian training set is not part of this release. Both languages use an effective batch size of 256.

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 -m scripts.train \
  --config configs/train_english.yaml
```

Russian training uses `configs/train_russian.yaml`. Losses are flow-matching MSE, masked-region MSE, and an optional ODM perceptual loss adapted from [FLUX-Text](https://github.com/AMAP-ML/FluxText). Download the encoder with:

```bash
mkdir -p checkpoints/odm
curl -L --fail -o checkpoints/odm/epoch_100.pt \
  https://huggingface.co/GD-ML/FLUX-Text/resolve/main/epoch_100.pt
```

### Evaluation

```bash
python -m scripts.evaluate --benchmark anytext \
  --target-dir /path/to/laion_word/imgs \
  --prediction-dir outputs/english \
  --annotation-json /path/to/laion_word/test1k.json \
  --ocr-model /path/to/cv_convnextTiny_ocr-recognition-general_damo \
  --metrics fid lpips ocr --device cuda:0 --batch-size 50
```

```bash
python -m scripts.evaluate --benchmark vpysano_russian_bench \
  --data-dir /path/to/vpysano-russian-bench \
  --pred-dir outputs/russian \
  --ocr-model /path/to/ppocrv6_cyr_run \
  --ocr-python /path/to/python3.11/bin/python \
  --image-python /path/to/pytorch/bin/python \
  --device cuda:0 --metrics all \
  --out outputs/russian/metrics.json
```

English OCR is the ModelScope ConvNeXt recognizer. Russian OCR is the benchmark Cyrillic PP-OCRv6 export.

### Limitations

The current release does not provide explicit control over font, visual style, or shadows. Outputs may contain incomplete strokes or missing characters, including minor alignment or completeness issues in vertical text. A second stage for explicit text-style control and a joint bilingual LoRA are under development.

</details>

## Authors

[Laith Nayal](https://github.com/Nayalaith) · [Yakov Saparov](https://github.com/outrun32) · [Kamil Garifullin](https://github.com/kzGarifullin) · [Andrey Kuznetsov](https://github.com/kuznetsoffandrey) · [Aibek Alanov](https://github.com/ai-alanov)

## License

Released under the [MIT License](LICENSE).

The [FLUX.2 Klein license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/blob/main/LICENSE.md) and the licenses of third-party models, datasets, fonts, and metric weights still apply to those files.

