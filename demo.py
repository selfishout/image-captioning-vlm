"""
Demo script for Image Captioning
"""

from caption_generator import ImageCaptioner


def demo_basic_captioning():
    """Basic captioning demo."""
    print("=" * 70)
    print("Image Captioning Demo - Basic Usage")
    print("=" * 70)
    
    # Initialize captioner
    print("\n1. Loading BLIP model...")
    captioner = ImageCaptioner(model_name='blip-base')
    
    # Sample image URL
    test_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    
    print(f"\n2. Generating caption for test image...")
    print(f"   Image URL: {test_url}")
    
    # Generate caption
    caption = captioner.caption_image(test_url)
    print(f"\n   Caption: {caption}")


def demo_advanced_generation():
    """Demo advanced generation options."""
    print("\n\n" + "=" * 70)
    print("Advanced Generation Options")
    print("=" * 70)
    
    captioner = ImageCaptioner(model_name='blip-base')
    test_url = "http://images.cocodataset.org/val2017/000000397133.jpg"
    
    print("\n1. Standard Caption (beam search = 5)")
    caption1 = captioner.caption_image(test_url, num_beams=5)
    print(f"   {caption1}")
    
    print("\n2. High Quality Caption (beam search = 10)")
    caption2 = captioner.caption_image(test_url, num_beams=10)
    print(f"   {caption2}")
    
    print("\n3. Creative Caption (high temperature)")
    caption3 = captioner.caption_image(test_url, temperature=1.5, num_beams=1)
    print(f"   {caption3}")


def demo_multiple_captions():
    """Demo generating multiple captions."""
    print("\n\n" + "=" * 70)
    print("Multiple Caption Generation")
    print("=" * 70)
    
    captioner = ImageCaptioner(model_name='blip-base')
    test_url = "http://images.cocodataset.org/val2017/000000037777.jpg"
    
    print("\nGenerating 3 diverse captions for the same image...")
    captions = captioner.generate_multiple_captions(
        test_url,
        num_captions=3,
        temperature=1.3
    )
    
    for i, caption in enumerate(captions, 1):
        print(f"\n{i}. {caption}")


def demo_batch_processing():
    """Demo batch captioning."""
    print("\n\n" + "=" * 70)
    print("Batch Processing Demo")
    print("=" * 70)
    
    captioner = ImageCaptioner(model_name='blip-base')
    
    # Multiple test images
    test_urls = [
        "http://images.cocodataset.org/val2017/000000039769.jpg",
        "http://images.cocodataset.org/val2017/000000397133.jpg",
        "http://images.cocodataset.org/val2017/000000037777.jpg",
    ]
    
    print(f"\nCaptioning {len(test_urls)} images in batch...")
    captions = captioner.caption_batch(test_urls)
    
    for i, (url, caption) in enumerate(zip(test_urls, captions), 1):
        print(f"\nImage {i}:")
        print(f"  Caption: {caption}")


def demo_model_comparison():
    """Compare different models."""
    print("\n\n" + "=" * 70)
    print("Model Comparison")
    print("=" * 70)
    
    test_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    
    models = ['blip-base', 'git-base']
    
    for model_name in models:
        print(f"\n{model_name.upper()}:")
        try:
            captioner = ImageCaptioner(model_name=model_name)
            caption = captioner.caption_image(test_url)
            print(f"  {caption}")
        except Exception as e:
            print(f"  Error: {e}")


def demo_use_cases():
    """Show practical use cases."""
    print("\n\n" + "=" * 70)
    print("Real-World Use Cases")
    print("=" * 70)
    
    use_cases = [
        ("📱 Accessibility", "Generate alt-text for screen readers"),
        ("🔍 SEO", "Automatic image metadata for search engines"),
        ("📚 Content Management", "Organize and search image libraries"),
        ("🤖 Chatbots", "Enable image understanding in conversational AI"),
        ("📊 Social Media", "Auto-generate post captions"),
        ("🏢 E-commerce", "Product description generation"),
        ("📖 Documentation", "Automatic figure captions"),
        ("🎨 Creative Tools", "Inspiration for artists and writers"),
    ]
    
    for title, description in use_cases:
        print(f"\n{title}")
        print(f"  {description}")


def demo_tips():
    """Provide usage tips."""
    print("\n\n" + "=" * 70)
    print("Tips for Best Results")
    print("=" * 70)
    
    tips = [
        ("Quality vs Speed", "Use more beams for better quality, fewer for speed"),
        ("Diversity", "Increase temperature for more creative/diverse captions"),
        ("Batch Processing", "Process multiple images at once for efficiency"),
        ("Model Selection", "BLIP-base for speed, BLIP-large for quality"),
        ("Fine-tuning", "Train on domain-specific data for specialized captions"),
        ("Post-processing", "Clean and format generated captions"),
        ("Multiple Generations", "Generate several captions and pick the best"),
        ("Context Matters", "Image quality affects caption quality"),
    ]
    
    for i, (title, tip) in enumerate(tips, 1):
        print(f"\n{i}. {title}")
        print(f"   {tip}")


def demo_integration():
    """Show integration examples."""
    print("\n\n" + "=" * 70)
    print("Integration Examples")
    print("=" * 70)
    
    print("""
    ### Example 1: Add to Flask API
    
    from flask import Flask, request, jsonify
    from caption_generator import ImageCaptioner
    
    app = Flask(__name__)
    captioner = ImageCaptioner('blip-base')
    
    @app.route('/caption', methods=['POST'])
    def caption():
        image = request.files['image']
        caption = captioner.caption_image(image)
        return jsonify({'caption': caption})
    
    
    ### Example 2: Batch Process Directory
    
    from pathlib import Path
    from caption_generator import ImageCaptioner
    import json
    
    captioner = ImageCaptioner('blip-base')
    image_dir = Path('images/')
    
    results = {}
    for img_path in image_dir.glob('*.jpg'):
        caption = captioner.caption_image(str(img_path))
        results[img_path.name] = caption
    
    with open('captions.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    
    ### Example 3: Add to Image Database
    
    import sqlite3
    from caption_generator import ImageCaptioner
    
    captioner = ImageCaptioner('blip-base')
    conn = sqlite3.connect('images.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS images
        (id INTEGER PRIMARY KEY, path TEXT, caption TEXT)
    ''')
    
    for image_path in image_paths:
        caption = captioner.caption_image(image_path)
        cursor.execute(
            'INSERT INTO images (path, caption) VALUES (?, ?)',
            (image_path, caption)
        )
    
    conn.commit()
    """)


def main():
    """Run all demos."""
    try:
        demo_basic_captioning()
        demo_advanced_generation()
        demo_multiple_captions()
        demo_batch_processing()
        # demo_model_comparison()  # Commented out to save time
        demo_use_cases()
        demo_tips()
        demo_integration()
        
        print("\n\n" + "=" * 70)
        print("Demo Complete!")
        print("=" * 70)
        
        print("\n🚀 Quick Start Template:")
        print("""
        from caption_generator import ImageCaptioner
        
        # Initialize
        captioner = ImageCaptioner('blip-base')
        
        # Generate caption
        caption = captioner.caption_image('your_image.jpg')
        print(caption)
        """)
        
        print("\n🌐 Want a web interface?")
        print("  Run: python web_app.py")
        print("  Then open: http://localhost:7860")
        
    except Exception as e:
        print(f"\n✗ Error in demo: {e}")
        print("\nMake sure you have:")
        print("  • Installed requirements: pip install -r requirements.txt")
        print("  • Internet connection for model downloads")


if __name__ == "__main__":
    main()

