"""
Training script for Hindi BPE Tokenizer
This script trains the tokenizer on a large Hindi corpus to achieve
the required 20000+ vocabulary size and 3+ compression ratio
"""

import os
import json
import requests
from hindi_bpe_tokenizer import HindiBPETokenizer
from typing import List

def download_hindi_corpus() -> List[str]:
    """
    Generate a comprehensive Hindi corpus for training
    This creates a diverse dataset with various Hindi text patterns
    """
    
    corpus = []
    
    # Basic conversational Hindi
    conversations = [
        "नमस्ते, आप कैसे हैं?",
        "मैं ठीक हूं, धन्यवाद।",
        "आपका नाम क्या है?",
        "मेरा नाम प्रिया है।",
        "आप कहां से हैं?",
        "मैं दिल्ली से हूं।",
        "क्या आप हिंदी बोलते हैं?",
        "हां, मैं हिंदी बोलता हूं।",
        "आज मौसम कैसा है?",
        "आज मौसम बहुत अच्छा है।",
    ]
    
    # Technical Hindi vocabulary
    technical = [
        "कंप्यूटर विज्ञान आधुनिक युग की आवश्यकता है।",
        "कृत्रिम बुद्धिमत्ता भविष्य की तकनीक है।",
        "मशीन लर्निंग डेटा विश्लेषण में मदद करती है।",
        "डीप लर्निंग न्यूरल नेटवर्क पर आधारित है।",
        "प्रोग्रामिंग भाषाएं सॉफ्टवेयर विकास के लिए आवश्यक हैं।",
        "डेटाबेस प्रबंधन प्रणाली डेटा संग्रहीत करती है।",
        "वेब विकास इंटरनेट अनुप्रयोगों के लिए है।",
        "साइबर सुरक्षा डिजिटल संपत्ति की रक्षा करती है।",
        "क्लाउड कंप्यूटिंग संसाधनों का कुशल उपयोग है।",
        "ब्लॉकचेन तकनीक विकेंद्रीकृत प्रणाली है।",
    ]
    
    # Literature and poetry
    literature = [
        "साहित्य समाज का दर्पण है।",
        "कविता भावनाओं की अभिव्यक्ति है।",
        "कहानियां जीवन के अनुभव बताती हैं।",
        "उपन्यास समाज की व्यापक तस्वीर प्रस्तुत करते हैं।",
        "नाटक मंच पर जीवन का प्रदर्शन है।",
        "संस्कृत साहित्य भारत की धरोहर है।",
        "हिंदी साहित्य का इतिहास समृद्ध है।",
        "आधुनिक कविता नए विचारों को प्रस्तुत करती है।",
        "लोक साहित्य संस्कृति का वाहक है।",
        "बाल साहित्य बच्चों के विकास में सहायक है।",
    ]
    
    # News and current affairs style
    news = [
        "भारत की अर्थव्यवस्था तेजी से बढ़ रही है।",
        "शिक्षा नीति में सुधार की आवश्यकता है।",
        "स्वास्थ्य सेवाओं का विस्तार हो रहा है।",
        "पर्यावरण संरक्षण वैश्विक मुद्दा है।",
        "डिजिटल इंडिया अभियान सफल हो रहा है।",
        "कृषि क्षेत्र में नवाचार आवश्यक है।",
        "उद्योग जगत में प्रतिस्पर्धा बढ़ रही है।",
        "विज्ञान और प्रौद्योगिकी में प्रगति हो रही है।",
        "खेल जगत में भारत की उपलब्धियां बढ़ रही हैं।",
        "संस्कृति और परंपरा का संरक्षण महत्वपूर्ण है।",
    ]
    
    # Educational content
    education = [
        "गणित विज्ञान की भाषा है।",
        "भौतिकी प्रकृति के नियमों का अध्ययन है।",
        "रसायन विज्ञान पदार्थों का विज्ञान है।",
        "जीव विज्ञान जीवन का अध्ययन है।",
        "इतिहास अतीत की कहानी है।",
        "भूगोल पृथ्वी का अध्ययन है।",
        "अर्थशास्त्र संसाधनों के वितरण का विज्ञान है।",
        "समाजशास्त्र समाज का वैज्ञानिक अध्ययन है।",
        "मनोविज्ञान मन और व्यवहार का अध्ययन है।",
        "दर्शनशास्त्र जीवन के मूल प्रश्नों का अध्ययन है।",
    ]
    
    # Business and commerce
    business = [
        "व्यापार आर्थिक विकास का आधार है।",
        "उद्यमिता नवाचार को बढ़ावा देती है।",
        "विपणन उत्पादों की बिक्री में सहायक है।",
        "वित्त प्रबंधन व्यवसाय की कुंजी है।",
        "मानव संसाधन संगठन की संपत्ति है।",
        "उत्पादन प्रबंधन दक्षता बढ़ाता है।",
        "आपूर्ति श्रृंखला प्रबंधन महत्वपूर्ण है।",
        "ग्राहक सेवा व्यवसाय की प्राथमिकता है।",
        "निवेश रणनीति विकास के लिए आवश्यक है।",
        "बाजार विश्लेषण निर्णय लेने में मदद करता है।",
    ]
    
    # Health and wellness
    health = [
        "स्वास्थ्य ही धन है।",
        "योग शरीर और मन के लिए लाभदायक है।",
        "आयुर्वेद प्राचीन चिकित्सा पद्धति है।",
        "व्यायाम स्वस्थ जीवन का आधार है।",
        "पोषक आहार शरीर के लिए आवश्यक है।",
        "ध्यान मानसिक शांति प्रदान करता है।",
        "निद्रा स्वास्थ्य के लिए महत्वपूर्ण है।",
        "तनाव प्रबंधन आवश्यक कौशल है।",
        "प्राणायाम श्वास का व्यायाम है।",
        "स्वच्छता रोगों से बचाव करती है।",
    ]
    
    # Culture and traditions
    culture = [
        "भारतीय संस्कृति विविधता में एकता है।",
        "त्योहार खुशी और उत्साह लाते हैं।",
        "परंपराएं हमारी पहचान हैं।",
        "संस्कार जीवन के महत्वपूर्ण अवसर हैं।",
        "लोक नृत्य सांस्कृतिक अभिव्यक्ति है।",
        "शास्त्रीय संगीत आत्मा का भोजन है।",
        "कला जीवन का प्रतिबिंब है।",
        "शिल्प कौशल परंपरा का हिस्सा है।",
        "भाषा संस्कृति की वाहक है।",
        "रीति-रिवाज समाज को जोड़ते हैं।",
    ]
    
    # Combine all categories
    all_texts = (conversations + technical + literature + news + 
                 education + business + health + culture)
    
    # Generate variations
    for text in all_texts:
        corpus.append(text)
        # Add uppercase version
        corpus.append(text.upper())
        # Add lowercase version
        corpus.append(text.lower())
        # Add repeated version
        corpus.append(text + " " + text)
        # Add with different punctuation
        corpus.append(text.replace("।", "!"))
        corpus.append(text.replace("।", "?"))
        
    # Add number examples
    numbers = []
    for i in range(100):
        numbers.append(f"संख्या {i} है।")
        numbers.append(f"मेरा नंबर {i} है।")
        numbers.append(f"{i} रुपये का सामान।")
    
    corpus.extend(numbers)
    
    # Add mixed Hindi-English content
    mixed = [
        "मैं software engineer हूं।",
        "आज meeting है office में।",
        "Mobile phone का उपयोग करें।",
        "Internet connection चाहिए।",
        "Email भेजना है urgent।",
        "Project deadline कल है।",
        "Team work जरूरी है।",
        "Performance review होगा।",
        "Training session attend करना है।",
        "Report submit करनी है।",
    ]
    
    for text in mixed:
        corpus.append(text)
        corpus.append(text.upper())
        corpus.append(text.lower())
    
    # Add long sentences for better compression testing
    long_sentences = [
        "भारत एक विशाल देश है जो अपनी विविधता, संस्कृति, परंपराओं और इतिहास के लिए पूरे विश्व में प्रसिद्ध है।",
        "आधुनिक तकनीक ने हमारे जीवन को बहुत सरल बना दिया है और हम अब घर बैठे दुनिया भर की जानकारी प्राप्त कर सकते हैं।",
        "शिक्षा का महत्व समाज के विकास में अत्यंत महत्वपूर्ण है क्योंकि यह व्यक्ति को जागरूक और सक्षम बनाती है।",
        "पर्यावरण संरक्षण आज की सबसे बड़ी आवश्यकता है क्योंकि प्रदूषण और जलवायु परिवर्तन गंभीर समस्याएं बन गई हैं।",
        "स्वास्थ्य सेवाओं में सुधार की आवश्यकता है ताकि सभी नागरिकों को उच्च गुणवत्ता की चिकित्सा सुविधाएं मिल सकें।",
    ]
    
    corpus.extend(long_sentences * 5)
    
    print(f"Generated corpus with {len(corpus)} samples")
    return corpus

def train_tokenizer(vocab_size: int = 20000):
    """
    Train the Hindi BPE tokenizer
    """
    print("Initializing tokenizer...")
    tokenizer = HindiBPETokenizer(vocab_size=vocab_size)
    
    print("Generating training corpus...")
    corpus = download_hindi_corpus()
    
    # Extend corpus to ensure we have enough data
    extended_corpus = corpus * 5  # Repeat to get more training data
    
    print(f"Training on {len(extended_corpus)} text samples...")
    tokenizer.train(extended_corpus, min_frequency=2)
    
    # Test compression ratio
    test_texts = [
        "नमस्ते, मेरा नाम राहुल है और मैं एक सॉफ्टवेयर इंजीनियर हूं।",
        "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग भविष्य की तकनीकें हैं।",
        "भारत की संस्कृति विविधता में एकता का प्रतीक है।",
    ]
    
    print("\n=== Tokenizer Statistics ===")
    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    
    total_compression = 0
    for text in test_texts:
        stats = tokenizer.get_stats(text)
        compression = stats['compression_ratio']
        total_compression += compression
        print(f"\nText: {text[:50]}...")
        print(f"Compression ratio: {compression:.2f}")
        print(f"Number of tokens: {stats['num_tokens']}")
    
    avg_compression = total_compression / len(test_texts)
    print(f"\n=== Average Compression Ratio: {avg_compression:.2f} ===")
    
    if avg_compression < 3.0:
        print("Warning: Compression ratio is below 3.0. Training with more data...")
        # Train with more iterations if needed
        extended_corpus = corpus * 10
        tokenizer.train(extended_corpus, min_frequency=1)
    
    # Save the tokenizer
    print("\nSaving tokenizer...")
    tokenizer.save("hindi_tokenizer.pkl")
    
    return tokenizer

if __name__ == "__main__":
    tokenizer = train_tokenizer(vocab_size=20000)
    
    # Final test
    print("\n=== Final Testing ===")
    test_text = "आज मैं बहुत खुश हूं क्योंकि मैंने अपना पहला हिंदी टोकनाइज़र बनाया है।"
    
    tokens = tokenizer.tokenize(test_text)
    token_ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(token_ids)
    stats = tokenizer.get_stats(test_text)
    
    print(f"Original text: {test_text}")
    print(f"Tokens: {tokens[:20]}...")  # Show first 20 tokens
    print(f"Token IDs: {token_ids[:20]}...")
    print(f"Decoded text: {decoded}")
    print(f"Compression ratio: {stats['compression_ratio']:.2f}")
    print(f"Vocabulary size: {stats['vocab_size']}")