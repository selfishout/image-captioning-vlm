"""
Image Captioning with Vision-Language Models
"""

import torch
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    Blip2Processor, Blip2ForConditionalGeneration,
    AutoProcessor, AutoModelForCausalLM
)
from PIL import Image
import requests
from typing import Union, List, Dict
import numpy as np


class ImageCaptioner:
    """Generate captions for images using Vision-Language Models."""
    
    MODEL_CONFIGS = {
        'blip-base': {
            'processor': BlipProcessor,
            'model': BlipForConditionalGeneration,
            'name': 'Salesforce/blip-image-captioning-base'
        },
        'blip-large': {
            'processor': BlipProcessor,
            'model': BlipForConditionalGeneration,
            'name': 'Salesforce/blip-image-captioning-large'
        },
        'blip2': {
            'processor': Blip2Processor,
            'model': Blip2ForConditionalGeneration,
            'name': 'Salesforce/blip2-opt-2.7b'
        },
        'git-base': {
            'processor': AutoProcessor,
            'model': AutoModelForCausalLM,
            'name': 'microsoft/git-base-coco'
        },
        'git-large': {
            'processor': AutoProcessor,
            'model': AutoModelForCausalLM,
            'name': 'microsoft/git-large-coco'
        }
    }
    
    def __init__(self, model_name='blip-base', device=None):
        """
        Initialize the image captioner.
        
        Args:
            model_name: Name of the model to use
            device: Device to run on (cuda/cpu)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(self.MODEL_CONFIGS.keys())}")
        
        config = self.MODEL_CONFIGS[model_name]
        
        print(f"Loading {model_name} model...")
        self.processor = config['processor'].from_pretrained(config['name'])
        self.model = config['model'].from_pretrained(config['name'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded on {self.device}")
    
    def load_image(self, image_source: Union[str, Image.Image]) -> Image.Image:
        """
        Load image from path, URL, or PIL Image.
        
        Args:
            image_source: Path to image, URL, or PIL Image
            
        Returns:
            PIL Image
        """
        if isinstance(image_source, Image.Image):
            return image_source
        elif isinstance(image_source, str):
            if image_source.startswith('http://') or image_source.startswith('https://'):
                return Image.open(requests.get(image_source, stream=True).raw).convert('RGB')
            else:
                return Image.open(image_source).convert('RGB')
        else:
            raise ValueError("image_source must be a path, URL, or PIL Image")
    
    def caption_image(
        self,
        image_source: Union[str, Image.Image],
        max_length=50,
        min_length=10,
        num_beams=5,
        temperature=1.0,
        top_p=0.9,
        repetition_penalty=1.0
    ) -> str:
        """
        Generate a caption for an image.
        
        Args:
            image_source: Path to image, URL, or PIL Image
            max_length: Maximum caption length
            min_length: Minimum caption length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            repetition_penalty: Penalty for repeating tokens
            
        Returns:
            Generated caption
        """
        # Load and preprocess image
        image = self.load_image(image_source)
        
        # Process image
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate caption
        with torch.no_grad():
            if self.model_name.startswith('blip2'):
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty
                )
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty
                )
        
        # Decode caption
        caption = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        return caption
    
    def caption_batch(
        self,
        image_sources: List[Union[str, Image.Image]],
        max_length=50,
        min_length=10,
        num_beams=5,
        batch_size=8
    ) -> List[str]:
        """
        Generate captions for multiple images.
        
        Args:
            image_sources: List of image paths, URLs, or PIL Images
            max_length: Maximum caption length
            min_length: Minimum caption length
            num_beams: Number of beams for beam search
            batch_size: Batch size for processing
            
        Returns:
            List of generated captions
        """
        captions = []
        
        # Process in batches
        for i in range(0, len(image_sources), batch_size):
            batch = image_sources[i:i + batch_size]
            
            # Load images
            images = [self.load_image(img) for img in batch]
            
            # Process batch
            inputs = self.processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate captions
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams
                )
            
            # Decode captions
            batch_captions = self.processor.batch_decode(outputs, skip_special_tokens=True)
            captions.extend(batch_captions)
        
        return captions
    
    def caption_with_context(
        self,
        image_source: Union[str, Image.Image],
        context: str,
        max_length=50
    ) -> str:
        """
        Generate a caption with additional context (for BLIP models).
        
        Args:
            image_source: Path to image, URL, or PIL Image
            context: Text context to condition on
            max_length: Maximum caption length
            
        Returns:
            Generated caption
        """
        if not self.model_name.startswith('blip'):
            raise ValueError("Context-based captioning only supported for BLIP models")
        
        # Load image
        image = self.load_image(image_source)
        
        # Process with context
        inputs = self.processor(images=image, text=context, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=max_length)
        
        caption = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        return caption
    
    def generate_multiple_captions(
        self,
        image_source: Union[str, Image.Image],
        num_captions=3,
        max_length=50,
        temperature=1.2,
        top_p=0.9
    ) -> List[str]:
        """
        Generate multiple diverse captions for an image.
        
        Args:
            image_source: Path to image, URL, or PIL Image
            num_captions: Number of captions to generate
            max_length: Maximum caption length
            temperature: Sampling temperature (higher = more diverse)
            top_p: Nucleus sampling parameter
            
        Returns:
            List of generated captions
        """
        # Load and preprocess image
        image = self.load_image(image_source)
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        captions = []
        
        with torch.no_grad():
            for _ in range(num_captions):
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=1
                )
                caption = self.processor.decode(outputs[0], skip_special_tokens=True)
                captions.append(caption)
        
        return captions
    
    def caption_with_visualization(
        self,
        image_source: Union[str, Image.Image],
        save_path=None
    ) -> Dict:
        """
        Generate caption and create a visualization.
        
        Args:
            image_source: Path to image, URL, or PIL Image
            save_path: Path to save visualization
            
        Returns:
            Dictionary with caption and visualization info
        """
        import matplotlib.pyplot as plt
        
        # Load image
        image = self.load_image(image_source)
        
        # Generate caption
        caption = self.caption_image(image)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(image)
        ax.axis('off')
        ax.set_title(f'Caption: {caption}', fontsize=14, pad=20, wrap=True)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return {
            'caption': caption,
            'image_size': image.size,
            'model': self.model_name
        }


if __name__ == "__main__":
    # Example usage
    print("Image Captioning with Vision-Language Models")
    print("=" * 60)
    
    # Initialize captioner
    captioner = ImageCaptioner(model_name='blip-base')
    
    # Example image URL
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    
    # Generate caption
    print(f"\nGenerating caption for image...")
    caption = captioner.caption_image(url)
    print(f"Caption: {caption}")
    
    # Generate multiple captions
    print(f"\nGenerating multiple diverse captions...")
    captions = captioner.generate_multiple_captions(url, num_captions=3)
    for i, cap in enumerate(captions, 1):
        print(f"  {i}. {cap}")

