"""
Fine-tuning script for image captioning models
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import get_linear_schedule_with_warmup
from PIL import Image
import json
from tqdm import tqdm
import os


class CaptionDataset(Dataset):
    """Dataset for image captioning."""
    
    def __init__(self, data_file, processor, image_dir=''):
        """
        Args:
            data_file: JSON file with format [{'image': 'path', 'caption': 'text'}, ...]
            processor: BLIP processor
            image_dir: Base directory for images
        """
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        self.processor = processor
        self.image_dir = image_dir
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = os.path.join(self.image_dir, item['image'])
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Process
        encoding = self.processor(
            images=image,
            text=item['caption'],
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Remove batch dimension
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        
        return encoding


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch in pbar:
        # Move to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward pass
        outputs = model(**batch)
        loss = outputs.loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Statistics
        total_loss += loss.item()
        pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
    
    return total_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, device, epoch):
    """Validate the model."""
    model.eval()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(**batch)
        loss = outputs.loss
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
    
    return total_loss / len(dataloader)


def train_captioner(
    model_name='Salesforce/blip-image-captioning-base',
    train_data='train.json',
    val_data='val.json',
    image_dir='',
    epochs=10,
    batch_size=32,
    learning_rate=5e-5,
    warmup_steps=1000,
    save_dir='checkpoints',
    device=None
):
    """
    Fine-tune an image captioning model.
    
    Args:
        model_name: Hugging Face model identifier
        train_data: Path to training data JSON
        val_data: Path to validation data JSON
        image_dir: Base directory for images
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        warmup_steps: Number of warmup steps
        save_dir: Directory to save checkpoints
        device: Device to train on
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load processor and model
    print(f"Loading model: {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = CaptionDataset(train_data, processor, image_dir)
    val_dataset = CaptionDataset(val_data, processor, image_dir)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Training loop
    best_val_loss = float('inf')
    
    print(f"\nTraining on {device}")
    print(f"Total steps: {total_steps}")
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        
        # Validate
        val_loss = validate(model, val_loader, device, epoch)
        
        # Print epoch summary
        print(f'\nEpoch {epoch}/{epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Loss: {val_loss:.4f}')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(os.path.join(save_dir, 'best_model'))
            processor.save_pretrained(os.path.join(save_dir, 'best_model'))
            print(f'  Saved best model with val_loss: {val_loss:.4f}')
        
        # Save checkpoint
        model.save_pretrained(os.path.join(save_dir, f'checkpoint_epoch_{epoch}'))
        processor.save_pretrained(os.path.join(save_dir, f'checkpoint_epoch_{epoch}'))
    
    print(f'\nTraining completed. Best validation loss: {best_val_loss:.4f}')
    
    return model


if __name__ == "__main__":
    # Example training
    # Prepare your data in JSON format:
    # [
    #   {"image": "path/to/img1.jpg", "caption": "A description"},
    #   {"image": "path/to/img2.jpg", "caption": "Another description"},
    #   ...
    # ]
    
    print("Image Captioning Training Script")
    print("=" * 60)
    print("\nTo train a model:")
    print("1. Prepare your dataset in JSON format")
    print("2. Organize images in a directory")
    print("3. Run train_captioner() with your data paths")
    print("\nExample:")
    print("  train_captioner(")
    print("      train_data='train.json',")
    print("      val_data='val.json',")
    print("      image_dir='images/',")
    print("      epochs=10")
    print("  )")

