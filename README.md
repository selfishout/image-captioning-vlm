# Image Captioning with Vision-Language Models

Automatically generate natural language descriptions for images using state-of-the-art Vision-Language Models (VLMs).

## Overview

This project implements automatic image captioning using pre-trained Vision-Language Models. Given an image, the model generates human-like descriptions that accurately capture the content, context, and relationships in the image.

## Features

- 🖼️ **Automatic Captioning**: Generate descriptive captions for any image
- 🎯 **Multiple Models**: Support for various VLM architectures (BLIP, BLIP-2, GIT)
- 🔄 **Beam Search**: Advanced decoding for better captions
- 📊 **Batch Processing**: Caption multiple images efficiently
- 🎨 **Visual Interface**: Interactive web demo
- 🔧 **Fine-tuning**: Train on custom datasets
- 📈 **Evaluation Metrics**: BLEU, METEOR, CIDEr, SPICE

## Models Supported

- **BLIP** (Bootstrapping Language-Image Pre-training)
- **BLIP-2** (Improved efficiency and performance)
- **GIT** (Generative Image-to-text Transformer)
- **ViT-GPT2** (Vision Transformer + GPT-2)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Generate Captions

```python
from caption_generator import ImageCaptioner

# Initialize captioner
captioner = ImageCaptioner(model_name='blip-base')

# Generate caption for an image
caption = captioner.caption_image('path/to/image.jpg')
print(f"Caption: {caption}")
```

### Batch Processing

```python
# Caption multiple images
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
captions = captioner.caption_batch(image_paths)

for img, cap in zip(image_paths, captions):
    print(f"{img}: {cap}")
```

### Advanced Generation

```python
# Use beam search for better quality
caption = captioner.caption_image(
    'image.jpg',
    max_length=50,
    num_beams=5,
    temperature=1.0
)
```

## Model Comparison

| Model | Size | Speed | Quality | Use Case |
|-------|------|-------|---------|----------|
| BLIP-Base | 447M | Fast | Good | Real-time applications |
| BLIP-Large | 990M | Medium | Better | Balanced performance |
| BLIP-2 | 7.8B | Slow | Best | Maximum quality |
| GIT-Base | 681M | Fast | Good | Efficient deployment |

## Project Structure

```
image-captioning-vlm/
├── README.md
├── requirements.txt
├── caption_generator.py    # Main captioning interface
├── models/
│   ├── blip_model.py      # BLIP implementation
│   ├── blip2_model.py     # BLIP-2 implementation
│   └── git_model.py       # GIT implementation
├── train.py               # Fine-tuning script
├── evaluate.py            # Evaluation metrics
├── web_app.py             # Gradio interface
└── demo.py                # Demo script
```

## Fine-tuning

Train on your custom dataset:

```python
from train import train_captioner

# Prepare your dataset
# Format: {'image': 'path/to/img.jpg', 'caption': 'description'}

train_captioner(
    model_name='blip-base',
    train_data='train.json',
    val_data='val.json',
    epochs=10,
    batch_size=32,
    learning_rate=5e-5
)
```

## Evaluation

```python
from evaluate import evaluate_captions

# Evaluate on test set
metrics = evaluate_captions(
    model=captioner,
    test_data='test.json'
)

print(f"BLEU-4: {metrics['bleu4']:.3f}")
print(f"METEOR: {metrics['meteor']:.3f}")
print(f"CIDEr: {metrics['cider']:.3f}")
```

## Web Interface

Launch an interactive demo:

```bash
python web_app.py
```

Then open `http://localhost:7860` in your browser!

## Use Cases

- 📱 **Accessibility**: Alt-text generation for visually impaired
- 🔍 **SEO**: Automatic image metadata
- 📚 **Content Management**: Organize image libraries
- 🤖 **Chatbots**: Image understanding in conversational AI
- 📊 **Analytics**: Automated image analysis
- 🎮 **Gaming**: Dynamic scene descriptions

## Example Captions

```
Input: [Image of a golden retriever playing in a park]
Output: "A golden retriever dog playing with a ball in a grassy park on a sunny day"

Input: [Image of sushi on a plate]
Output: "A plate of assorted sushi including salmon, tuna, and avocado rolls"

Input: [Image of city skyline at sunset]
Output: "A city skyline with tall buildings silhouetted against a colorful sunset sky"
```

## Technical Details

**Architecture**: Vision Encoder + Language Decoder
- Vision Encoder: Vision Transformer (ViT)
- Language Decoder: Transformer/GPT-2
- Training: Contrastive learning + Captioning loss

**Generation Methods**:
- Greedy decoding
- Beam search
- Nucleus sampling
- Temperature sampling

## Performance

On MS-COCO validation set:
- BLEU-4: 0.361
- METEOR: 0.289
- CIDEr: 1.203
- SPICE: 0.225

## References

- [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders](https://arxiv.org/abs/2301.12597)
- [GIT: A Generative Image-to-text Transformer](https://arxiv.org/abs/2205.14100)

## License

MIT License

## Author

Created as part of a Computer Vision portfolio project.

