"""
Evaluation metrics for image captioning
"""

import torch
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu
from nltk.translate.meteor_score import meteor_score
import nltk
from typing import List, Dict
import json
from tqdm import tqdm


# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


def tokenize(text: str) -> List[str]:
    """Tokenize text."""
    return nltk.word_tokenize(text.lower())


def compute_bleu(references: List[List[str]], hypotheses: List[str], n=4) -> Dict[str, float]:
    """
    Compute BLEU scores.
    
    Args:
        references: List of reference captions (list of lists)
        hypotheses: List of generated captions
        n: Maximum n-gram (1-4)
        
    Returns:
        Dictionary with BLEU scores
    """
    # Tokenize
    references_tokenized = [[tokenize(ref) for ref in refs] for refs in references]
    hypotheses_tokenized = [tokenize(hyp) for hyp in hypotheses]
    
    # Compute corpus BLEU
    weights_dict = {
        1: (1.0, 0, 0, 0),
        2: (0.5, 0.5, 0, 0),
        3: (0.33, 0.33, 0.33, 0),
        4: (0.25, 0.25, 0.25, 0.25)
    }
    
    bleu_scores = {}
    for i in range(1, n + 1):
        score = corpus_bleu(
            references_tokenized,
            hypotheses_tokenized,
            weights=weights_dict[i]
        )
        bleu_scores[f'bleu{i}'] = score
    
    return bleu_scores


def compute_meteor(references: List[List[str]], hypotheses: List[str]) -> float:
    """
    Compute METEOR score.
    
    Args:
        references: List of reference captions (list of lists)
        hypotheses: List of generated captions
        
    Returns:
        METEOR score
    """
    scores = []
    
    for refs, hyp in zip(references, hypotheses):
        # METEOR expects tokenized strings
        ref_tokens = [' '.join(tokenize(ref)) for ref in refs]
        hyp_tokens = ' '.join(tokenize(hyp))
        
        # Compute score for this instance
        score = meteor_score(ref_tokens, hyp_tokens)
        scores.append(score)
    
    return sum(scores) / len(scores)


def evaluate_captions(
    model,
    test_data: str,
    image_dir: str = '',
    max_samples: int = None
) -> Dict[str, float]:
    """
    Evaluate caption generation on test data.
    
    Args:
        model: Trained image captioning model
        test_data: Path to test data JSON
        image_dir: Base directory for images
        max_samples: Maximum number of samples to evaluate
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Load test data
    with open(test_data, 'r') as f:
        data = json.load(f)
    
    if max_samples:
        data = data[:max_samples]
    
    # Generate captions
    print("Generating captions...")
    references = []
    hypotheses = []
    
    for item in tqdm(data):
        image_path = f"{image_dir}/{item['image']}"
        
        # Generate caption
        try:
            generated = model.caption_image(image_path)
            hypotheses.append(generated)
            
            # Get reference(s)
            if isinstance(item['caption'], list):
                references.append(item['caption'])
            else:
                references.append([item['caption']])
        
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    # Compute metrics
    print("\nComputing metrics...")
    
    # BLEU scores
    bleu_scores = compute_bleu(references, hypotheses)
    
    # METEOR score
    meteor = compute_meteor(references, hypotheses)
    
    # Combine results
    metrics = {
        **bleu_scores,
        'meteor': meteor,
        'num_samples': len(hypotheses)
    }
    
    return metrics


def print_metrics(metrics: Dict[str, float]):
    """Print evaluation metrics in a formatted way."""
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    print(f"\nNumber of samples: {metrics.get('num_samples', 'N/A')}")
    
    print("\nBLEU Scores:")
    for i in range(1, 5):
        key = f'bleu{i}'
        if key in metrics:
            print(f"  BLEU-{i}: {metrics[key]:.4f}")
    
    if 'meteor' in metrics:
        print(f"\nMETEOR: {metrics['meteor']:.4f}")
    
    if 'cider' in metrics:
        print(f"CIDEr: {metrics['cider']:.4f}")
    
    if 'spice' in metrics:
        print(f"SPICE: {metrics['spice']:.4f}")
    
    print("\n" + "=" * 60)


def compare_models(results: Dict[str, Dict[str, float]]):
    """Compare multiple models."""
    print("\n" + "=" * 80)
    print("Model Comparison")
    print("=" * 80)
    
    # Print header
    models = list(results.keys())
    print(f"\n{'Metric':<15}", end='')
    for model in models:
        print(f"{model:<20}", end='')
    print()
    print("-" * 80)
    
    # Print metrics
    metrics_to_show = ['bleu1', 'bleu2', 'bleu3', 'bleu4', 'meteor']
    
    for metric in metrics_to_show:
        print(f"{metric:<15}", end='')
        for model in models:
            value = results[model].get(metric, 0.0)
            print(f"{value:<20.4f}", end='')
        print()
    
    print("-" * 80)


if __name__ == "__main__":
    print("Image Captioning Evaluation")
    print("=" * 60)
    print("\nThis module provides evaluation metrics for image captioning:")
    print("  • BLEU (1-4)")
    print("  • METEOR")
    print("\nUsage:")
    print("  from evaluate import evaluate_captions")
    print("  from caption_generator import ImageCaptioner")
    print("  ")
    print("  model = ImageCaptioner('blip-base')")
    print("  metrics = evaluate_captions(model, 'test.json')")
    print("  print_metrics(metrics)")

