"""
Interactive Web Interface for Image Captioning
"""

import gradio as gr
from caption_generator import ImageCaptioner
from PIL import Image
import matplotlib.pyplot as plt
import io


class CaptioningApp:
    """Gradio web interface for image captioning."""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
    
    def load_model(self, model_name):
        """Load a captioning model."""
        if model_name not in self.models:
            try:
                self.models[model_name] = ImageCaptioner(model_name=model_name)
                self.current_model = self.models[model_name]
                return f"✓ Loaded {model_name} successfully"
            except Exception as e:
                return f"✗ Error loading model: {str(e)}"
        else:
            self.current_model = self.models[model_name]
            return f"✓ Switched to {model_name}"
    
    def caption_single(self, image, num_beams, max_length, temperature):
        """Generate caption for a single image."""
        if self.current_model is None:
            return "Please load a model first", None
        
        if image is None:
            return "Please upload an image", None
        
        try:
            # Generate caption
            caption = self.current_model.caption_image(
                Image.fromarray(image),
                num_beams=int(num_beams),
                max_length=int(max_length),
                temperature=float(temperature)
            )
            
            return caption, image
        
        except Exception as e:
            return f"Error: {str(e)}", None
    
    def caption_multiple(self, image, num_captions, temperature):
        """Generate multiple diverse captions."""
        if self.current_model is None:
            return "Please load a model first"
        
        if image is None:
            return "Please upload an image"
        
        try:
            # Generate multiple captions
            captions = self.current_model.generate_multiple_captions(
                Image.fromarray(image),
                num_captions=int(num_captions),
                temperature=float(temperature)
            )
            
            # Format output
            output = "Generated Captions:\n\n"
            for i, cap in enumerate(captions, 1):
                output += f"{i}. {cap}\n\n"
            
            return output
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    def create_interface(self):
        """Create Gradio interface."""
        
        with gr.Blocks(title="Image Captioning with VLMs") as app:
            gr.Markdown("# 🖼️ Image Captioning with Vision-Language Models")
            gr.Markdown("Automatically generate natural language descriptions for images!")
            
            # Model selection
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    choices=['blip-base', 'blip-large', 'blip2', 'git-base', 'git-large'],
                    value='blip-base',
                    label="Select Model",
                    info="Choose a Vision-Language Model"
                )
                load_button = gr.Button("Load Model", variant="primary")
                model_status = gr.Textbox(label="Status", interactive=False)
            
            load_button.click(
                fn=self.load_model,
                inputs=[model_dropdown],
                outputs=[model_status]
            )
            
            # Single caption generation
            with gr.Tab("📝 Generate Caption"):
                gr.Markdown("## Generate a Single Caption")
                
                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(label="Upload Image", type="numpy")
                        
                        with gr.Row():
                            num_beams = gr.Slider(
                                minimum=1, maximum=10, value=5, step=1,
                                label="Beam Search Size",
                                info="Higher = better quality, slower"
                            )
                            max_length = gr.Slider(
                                minimum=20, maximum=100, value=50, step=10,
                                label="Max Caption Length"
                            )
                        
                        temperature = gr.Slider(
                            minimum=0.5, maximum=2.0, value=1.0, step=0.1,
                            label="Temperature",
                            info="Higher = more creative"
                        )
                        
                        caption_button = gr.Button("Generate Caption", variant="primary")
                    
                    with gr.Column():
                        output_image = gr.Image(label="Image")
                        output_caption = gr.Textbox(
                            label="Generated Caption",
                            lines=3,
                            max_lines=5
                        )
                
                caption_button.click(
                    fn=self.caption_single,
                    inputs=[input_image, num_beams, max_length, temperature],
                    outputs=[output_caption, output_image]
                )
            
            # Multiple captions
            with gr.Tab("🔄 Multiple Captions"):
                gr.Markdown("## Generate Multiple Diverse Captions")
                
                with gr.Row():
                    with gr.Column():
                        multi_input_image = gr.Image(label="Upload Image", type="numpy")
                        
                        num_captions_slider = gr.Slider(
                            minimum=2, maximum=5, value=3, step=1,
                            label="Number of Captions"
                        )
                        
                        multi_temperature = gr.Slider(
                            minimum=0.8, maximum=2.0, value=1.2, step=0.1,
                            label="Temperature",
                            info="Higher = more diversity"
                        )
                        
                        multi_button = gr.Button("Generate Multiple Captions", variant="primary")
                    
                    with gr.Column():
                        multi_output = gr.Textbox(
                            label="Generated Captions",
                            lines=10,
                            max_lines=15
                        )
                
                multi_button.click(
                    fn=self.caption_multiple,
                    inputs=[multi_input_image, num_captions_slider, multi_temperature],
                    outputs=[multi_output]
                )
            
            # Information tab
            with gr.Tab("ℹ️ Info"):
                gr.Markdown("""
                ## About Image Captioning
                
                This application uses state-of-the-art Vision-Language Models to automatically 
                generate natural language descriptions for images.
                
                ### Available Models
                
                - **BLIP-Base**: Fast and efficient, good for real-time applications
                - **BLIP-Large**: Better quality, slightly slower
                - **BLIP-2**: Latest version with improved performance
                - **GIT-Base**: Generative Image-to-text Transformer
                - **GIT-Large**: Larger GIT model with better quality
                
                ### How It Works
                
                1. **Vision Encoder**: Processes the image and extracts visual features
                2. **Language Decoder**: Generates natural language description
                3. **Cross-Attention**: Aligns visual and textual information
                
                ### Parameters
                
                - **Beam Search**: Explores multiple caption possibilities (higher = better quality)
                - **Max Length**: Maximum number of words in caption
                - **Temperature**: Controls randomness (higher = more creative/diverse)
                
                ### Use Cases
                
                - 📱 Accessibility (alt-text for screen readers)
                - 🔍 SEO (automatic image metadata)
                - 📚 Content management (organize image libraries)
                - 🤖 Chatbots (image understanding)
                - 📊 Analytics (automated image analysis)
                
                ### Tips
                
                - Try different temperatures for more variety
                - Use beam search for highest quality
                - Generate multiple captions to pick the best one
                - Larger models generally produce better captions
                
                ### Technical Details
                
                - Architecture: Vision Transformer + Language Model
                - Training: Large-scale image-text pairs
                - Inference: GPU-accelerated (if available)
                """)
        
        return app
    
    def launch(self, **kwargs):
        """Launch the Gradio app."""
        # Load default model
        self.load_model('blip-base')
        
        app = self.create_interface()
        app.launch(**kwargs)


def main():
    """Launch the web application."""
    app = CaptioningApp()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()

