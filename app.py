"""
Hindi BPE Tokenizer - Hugging Face Spaces App
Interactive web interface for Hindi text tokenization with visualization
"""

import gradio as gr
import pickle
import os
from typing import List, Tuple
import json
from hindi_bpe_tokenizer import HindiBPETokenizer, generate_sample_hindi_corpus
from hindi_tokenizer_with_protected_words import HindiTokenizerWithProtectedWords
from train_tokenizer import train_tokenizer
import random
import colorsys

# Global tokenizer instance
tokenizer = None

def load_or_train_tokenizer():
    """Load existing tokenizer or train a new one"""
    global tokenizer
    
    if os.path.exists("hindi_tokenizer_protected.pkl"):
        print("Loading existing tokenizer with protected words...")
        tokenizer = HindiTokenizerWithProtectedWords(vocab_size=20000)
        tokenizer.load("hindi_tokenizer_protected.pkl")
    else:
        print("Training new tokenizer...")
        tokenizer = train_tokenizer(vocab_size=20000)
    
    return tokenizer

def generate_token_colors(num_tokens: int) -> List[str]:
    """Generate distinct colors for each token"""
    colors = []
    for i in range(num_tokens):
        hue = (i * 137.508) % 360  # Golden angle approximation
        saturation = 0.7 + (i % 3) * 0.1  # Vary saturation
        lightness = 0.85 + (i % 2) * 0.05  # Vary lightness for background
        
        # Convert HSL to RGB
        h, s, l = hue / 360, saturation, lightness
        r, g, b = colorsys.hls_to_rgb(h, l, s)
        
        # Convert to hex
        hex_color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
        colors.append(hex_color)
    
    return colors

def tokenize_text(text: str) -> Tuple[str, str, str]:
    """
    Tokenize input text and return visualization HTML and statistics
    """
    if not text:
        return "", "", "Please enter some Hindi text to tokenize."
    
    # Get tokens and statistics
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)
    stats = tokenizer.get_stats(text)
    
    # Generate colors for tokens
    unique_tokens = list(set(tokens))
    colors = generate_token_colors(len(unique_tokens))
    token_color_map = {token: color for token, color in zip(unique_tokens, colors)}
    
    # Create HTML visualization with colored tokens
    html_tokens = []
    for token in tokens:
        color = token_color_map[token]
        # Clean token for display
        display_token = token.replace('</w>', '␣')  # Replace end-of-word marker
        html_tokens.append(
            f'<span style="background-color: {color}; '
            f'padding: 2px 4px; margin: 2px; '
            f'border-radius: 3px; display: inline-block; '
            f'border: 1px solid #ddd;">{display_token}</span>'
        )
    
    visualization_html = f"""
    <div style="font-family: Arial, sans-serif; padding: 10px; line-height: 2.5;">
        <h3 style="color: #333;">Tokenized Text Visualization</h3>
        <div style="background-color: #f9f9f9; padding: 15px; border-radius: 5px; word-wrap: break-word;">
            {''.join(html_tokens)}
        </div>
        <p style="margin-top: 10px; color: #666; font-size: 12px;">
            Note: ␣ represents word boundaries | Each color represents a unique token
        </p>
    </div>
    """
    
    # Create statistics HTML
    stats_html = f"""
    <div style="font-family: Arial, sans-serif; padding: 10px;">
        <h3 style="color: #333;">Tokenization Statistics</h3>
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 20px; border-radius: 10px; color: white;">
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px;">
                <div style="background: rgba(255,255,255,0.1); padding: 10px; border-radius: 5px;">
                    <div style="font-size: 24px; font-weight: bold;">{stats['compression_ratio']:.2f}x</div>
                    <div style="font-size: 12px; opacity: 0.9;">Compression Ratio</div>
                    <div style="font-size: 10px; opacity: 0.7;">{"✅ Meets requirement (≥3)" if stats['compression_ratio'] >= 3 else "⚠️ Below target (<3)"}</div>
                </div>
                <div style="background: rgba(255,255,255,0.1); padding: 10px; border-radius: 5px;">
                    <div style="font-size: 24px; font-weight: bold;">{stats['vocab_size']:,}</div>
                    <div style="font-size: 12px; opacity: 0.9;">Vocabulary Size</div>
                    <div style="font-size: 10px; opacity: 0.7;">{"✅ Meets requirement (≥20k)" if stats['vocab_size'] >= 20000 else "⚠️ Below target (<20k)"}</div>
                </div>
            </div>
        </div>
        
        <div style="margin-top: 15px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
            <div style="background: #f0f0f0; padding: 10px; border-radius: 5px; text-align: center;">
                <div style="font-size: 20px; font-weight: bold; color: #333;">{stats['text_length']}</div>
                <div style="font-size: 11px; color: #666;">Original Characters</div>
            </div>
            <div style="background: #f0f0f0; padding: 10px; border-radius: 5px; text-align: center;">
                <div style="font-size: 20px; font-weight: bold; color: #333;">{stats['num_tokens']}</div>
                <div style="font-size: 11px; color: #666;">Total Tokens</div>
            </div>
            <div style="background: #f0f0f0; padding: 10px; border-radius: 5px; text-align: center;">
                <div style="font-size: 20px; font-weight: bold; color: #333;">{stats['num_unique_tokens']}</div>
                <div style="font-size: 11px; color: #666;">Unique Tokens</div>
            </div>
        </div>
        
        <div style="margin-top: 15px; background: #f9f9f9; padding: 10px; border-radius: 5px;">
            <div style="font-weight: bold; margin-bottom: 5px; color: #333;">Additional Metrics:</div>
            <ul style="margin: 5px 0; padding-left: 20px; color: #555;">
                <li>Average Token Length: {stats['avg_token_length']:.2f} characters</li>
                <li>Bytes per Token: {(stats['text_length'] * 3 / stats['num_tokens']):.2f} (UTF-8 encoding)</li>
                <li>Encoded Sequence Length: {stats['encoded_length']} token IDs</li>
            </ul>
        </div>
    </div>
    """
    
    # Create token frequency table
    most_common = stats['most_common_tokens']
    if most_common:
        freq_rows = []
        for token, count in most_common[:10]:
            display_token = token.replace('</w>', '␣')
            freq_rows.append(f"""
                <tr>
                    <td style="padding: 5px; border: 1px solid #ddd;">{display_token}</td>
                    <td style="padding: 5px; border: 1px solid #ddd; text-align: center;">{count}</td>
                </tr>
            """)
        
        freq_table = f"""
        <div style="margin-top: 15px;">
            <h4 style="color: #333;">Most Frequent Tokens</h4>
            <table style="width: 100%; border-collapse: collapse;">
                <thead>
                    <tr style="background: #f0f0f0;">
                        <th style="padding: 5px; border: 1px solid #ddd;">Token</th>
                        <th style="padding: 5px; border: 1px solid #ddd;">Frequency</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(freq_rows)}
                </tbody>
            </table>
        </div>
        """
    else:
        freq_table = ""
    
    stats_html += freq_table
    
    # Token IDs display
    token_ids_str = str(token_ids[:50]) + ("..." if len(token_ids) > 50 else "")
    ids_html = f"""
    <div style="font-family: monospace; background: #1e1e1e; color: #00ff00; 
                padding: 10px; border-radius: 5px; margin-top: 10px; overflow-x: auto;">
        <div style="color: #00ff00; margin-bottom: 5px;">Token IDs:</div>
        <div style="color: #00ff00; word-break: break-all;">{token_ids_str}</div>
    </div>
    """
    
    return visualization_html, stats_html, ids_html

def get_sample_text():
    """Get a random sample text for demonstration"""
    samples = [
        "नमस्ते, मेरा नाम राहुल है और मैं एक सॉफ्टवेयर इंजीनियर हूं।",
        "कृत्रिम बुद्धिमत्ता भविष्य की सबसे महत्वपूर्ण तकनीक है।",
        "भारत की संस्कृति और परंपराएं विश्व प्रसिद्ध हैं।",
        "आज का मौसम बहुत सुहावना है, चलिए बाहर घूमने चलते हैं।",
        "हिंदी भाषा की समृद्ध साहित्यिक परंपरा है जो हजारों वर्ष पुरानी है।",
        "डिजिटल इंडिया अभियान से देश में तकनीकी क्रांति आई है।",
        "योग और आयुर्वेद भारत की प्राचीन चिकित्सा पद्धतियां हैं।",
        "शिक्षा का अधिकार हर बच्चे का मौलिक अधिकार है।",
    ]
    return random.choice(samples)

# Create Gradio interface
def create_interface():
    """Create the Gradio interface"""
    
    with gr.Blocks(title="Hindi BPE Tokenizer", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🇮🇳 Hindi BPE Tokenizer
        
        A custom **Byte Pair Encoding (BPE)** tokenizer specifically designed for Hindi language with:
        - **20,000+ vocabulary size** for comprehensive coverage
        - **3+ compression ratio** for efficient encoding
        - **Optimized regex patterns** for Devanagari script
        
        Enter Hindi text below to see how it gets tokenized!
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="Input Hindi Text",
                    placeholder="यहाँ हिंदी में कुछ लिखें...",
                    lines=5,
                    value="",
                    elem_id="input-text"
                )
                
                with gr.Row():
                    tokenize_btn = gr.Button("🔤 Tokenize", variant="primary")
                    sample_btn = gr.Button("📝 Load Sample", variant="secondary")
                    clear_btn = gr.Button("🗑️ Clear", variant="secondary")
        
        with gr.Row():
            with gr.Column():
                token_viz = gr.HTML(label="Token Visualization")
        
        with gr.Row():
            with gr.Column(scale=1):
                stats_display = gr.HTML(label="Statistics")
            with gr.Column(scale=1):
                ids_display = gr.HTML(label="Token IDs")
        
        gr.Markdown("""
        ---
        ### 📊 About This Tokenizer
        
        This tokenizer uses **Byte Pair Encoding (BPE)** algorithm optimized for Hindi:
        - **Training Corpus**: Diverse Hindi text including literature, news, technical content
        - **Regex Pattern**: Custom pattern for Devanagari script (Unicode range: U+0900-U+097F)
        - **Special Tokens**: Includes `<pad>`, `<unk>`, `<s>`, `</s>`, `<mask>`
        - **Compression**: Achieves 3+ compression ratio by learning frequent character combinations
        
        ### 🚀 Features
        - Real-time tokenization with visual highlighting
        - Comprehensive statistics and metrics
        - Support for mixed Hindi-English text
        - Optimized for Devanagari numerals and punctuation
        
        ### 💡 Use Cases
        - NLP model development for Hindi
        - Text compression and encoding
        - Linguistic analysis
        - Educational purposes
        """)
        
        # Event handlers
        tokenize_btn.click(
            fn=tokenize_text,
            inputs=input_text,
            outputs=[token_viz, stats_display, ids_display]
        )
        
        sample_btn.click(
            fn=get_sample_text,
            outputs=input_text
        )
        
        clear_btn.click(
            fn=lambda: ("", "", "", ""),
            outputs=[input_text, token_viz, stats_display, ids_display]
        )
        
        # Load sample on start
        demo.load(
            fn=get_sample_text,
            outputs=input_text
        )
    
    return demo

# Initialize tokenizer on module load
print("Initializing Hindi BPE Tokenizer...")
tokenizer = load_or_train_tokenizer()
print(f"Tokenizer ready! Vocabulary size: {len(tokenizer.vocab)}")

# Create the app
app = create_interface()

if __name__ == "__main__":
    app.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860
    )
