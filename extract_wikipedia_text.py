"""
Wikipedia XML Dump Parser for Hindi Text Extraction
This script extracts clean Hindi text from Wikipedia XML dumps to create
a comprehensive training corpus for the tokenizer.
"""

import xml.etree.ElementTree as ET
import re
import os
from typing import List, Iterator
import mwparserfromhell
from tqdm import tqdm

class WikipediaTextExtractor:
    """
    Extracts and preprocesses Hindi text from Wikipedia XML dumps
    """

    def __init__(self, xml_file_path: str):
        self.xml_file_path = xml_file_path
        # Try to detect namespace automatically, default to common versions
        self.namespace = None  # Will be auto-detected

    def clean_text(self, text: str) -> str:
        """
        Clean Wikipedia markup and extract plain text
        """
        if not text:
            return ""

        try:
            # Parse wikitext
            wikicode = mwparserfromhell.parse(text)
            plain_text = wikicode.strip_code()
        except:
            # Fallback to simple cleaning if parsing fails
            plain_text = text

        # Remove common Wikipedia markup patterns
        plain_text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', plain_text)  # [[link|text]] -> text
        plain_text = re.sub(r'\{\{[^}]+\}\}', '', plain_text)  # Remove templates
        plain_text = re.sub(r'<ref[^>]*>.*?</ref>', '', plain_text, flags=re.DOTALL)  # Remove references
        plain_text = re.sub(r'<[^>]+>', '', plain_text)  # Remove HTML tags
        plain_text = re.sub(r"'''?", '', plain_text)  # Remove bold/italic markers
        plain_text = re.sub(r'==+\s*(.+?)\s*==+', r'\1', plain_text)  # Clean headers
        plain_text = re.sub(r'\n\s*\n+', '\n', plain_text)  # Multiple newlines to single
        plain_text = re.sub(r'^\*+\s*', '', plain_text, flags=re.MULTILINE)  # Remove list markers
        plain_text = re.sub(r'^\#+\s*', '', plain_text, flags=re.MULTILINE)  # Remove numbered lists
        plain_text = re.sub(r'\|.*?\|', '', plain_text)  # Remove table markup
        plain_text = re.sub(r'&[a-z]+;', ' ', plain_text)  # Remove HTML entities

        # Keep only meaningful text (Hindi characters, numbers, basic punctuation)
        # Devanagari range: \u0900-\u097F
        plain_text = re.sub(r'[^\u0900-\u097F\u0980-\u09FF\s\d\.,!?;:()\[\]\-\'\"।॥]', ' ', plain_text)

        # Clean up whitespace
        plain_text = re.sub(r'\s+', ' ', plain_text)
        plain_text = plain_text.strip()

        return plain_text

    def is_valid_hindi_text(self, text: str, min_hindi_ratio: float = 0.3) -> bool:
        """
        Check if text contains sufficient Hindi content
        """
        if not text or len(text) < 50:  # Minimum length
            return False

        # Count Devanagari characters
        hindi_chars = len(re.findall(r'[\u0900-\u097F]', text))
        total_chars = len(re.sub(r'\s', '', text))

        if total_chars == 0:
            return False

        hindi_ratio = hindi_chars / total_chars
        return hindi_ratio >= min_hindi_ratio

    def _detect_namespace(self):
        """Auto-detect XML namespace from file"""
        if self.namespace:
            return self.namespace

        # Read first few lines to detect namespace
        with open(self.xml_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if 'xmlns=' in line and 'mediawiki.org' in line:
                    # Extract namespace URL
                    import re
                    match = re.search(r'xmlns="([^"]+)"', line)
                    if match:
                        self.namespace = "{" + match.group(1) + "}"
                        print(f"Detected namespace: {self.namespace}")
                        return self.namespace
                if '<page>' in line:
                    break

        # Fallback to common versions
        self.namespace = "{http://www.mediawiki.org/xml/export-0.11/}"
        print(f"Using default namespace: {self.namespace}")
        return self.namespace

    def extract_texts_streaming(self, max_articles: int = None, min_length: int = 100) -> Iterator[str]:
        """
        Stream text extraction from Wikipedia XML dump without loading entire file
        This is memory efficient for large dumps
        """
        print(f"Starting to parse Wikipedia dump: {self.xml_file_path}")
        print("This may take a while for large files...")

        # Auto-detect namespace
        self._detect_namespace()

        article_count = 0
        valid_article_count = 0

        # Use iterparse for memory-efficient parsing
        context = ET.iterparse(self.xml_file_path, events=('end',))

        for event, elem in context:
            # Remove namespace prefix for comparison
            tag_name = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

            # Process page elements
            if tag_name == 'page':
                # Check if it's a main namespace article (namespace = 0)
                ns_elem = elem.find(f"{self.namespace}ns")
                if ns_elem is not None and ns_elem.text != '0':
                    elem.clear()
                    continue

                # Get article title
                title_elem = elem.find(f"{self.namespace}title")
                title = title_elem.text if title_elem is not None else ""

                # Skip special pages, redirects, and non-content pages
                # Hindi Wikipedia specific namespaces
                skip_patterns = [':', 'साँचा', 'श्रेणी', 'चित्र', 'विकिपीडिया',
                                'सहायता', 'मीडियाविकि', 'Template', 'Category',
                                'File', 'Wikipedia', 'Help']

                if any(skip in title for skip in skip_patterns):
                    elem.clear()
                    continue

                # Skip redirects
                redirect_elem = elem.find(f"{self.namespace}redirect")
                if redirect_elem is not None:
                    elem.clear()
                    continue

                # Get revision text
                revision = elem.find(f"{self.namespace}revision")
                if revision is None:
                    elem.clear()
                    continue

                text_elem = revision.find(f"{self.namespace}text")
                if text_elem is None or text_elem.text is None:
                    elem.clear()
                    continue

                # Clean and validate text
                cleaned_text = self.clean_text(text_elem.text)

                if len(cleaned_text) >= min_length and self.is_valid_hindi_text(cleaned_text):
                    valid_article_count += 1

                    # Split into sentences for better training
                    sentences = self.split_into_sentences(cleaned_text)
                    for sentence in sentences:
                        if len(sentence.strip()) >= 20:  # Minimum sentence length
                            yield sentence.strip()

                article_count += 1

                if article_count % 1000 == 0:
                    print(f"Processed {article_count} articles, found {valid_article_count} valid Hindi articles")

                if max_articles and valid_article_count >= max_articles:
                    print(f"Reached maximum article limit: {max_articles}")
                    break

                # Clear element to free memory
                elem.clear()

        print(f"\nExtraction complete!")
        print(f"Total articles processed: {article_count}")
        print(f"Valid Hindi articles: {valid_article_count}")

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using Hindi punctuation
        """
        # Split on Hindi full stop (।), period, exclamation, question mark
        sentences = re.split(r'[।\.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_to_file(self, output_file: str, max_articles: int = None,
                       chunk_size: int = 10000):
        """
        Extract Wikipedia text and save to file in chunks
        """
        print(f"Extracting text to: {output_file}")

        sentence_count = 0

        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in self.extract_texts_streaming(max_articles=max_articles):
                f.write(sentence + '\n')
                sentence_count += 1

                if sentence_count % chunk_size == 0:
                    print(f"Extracted {sentence_count} sentences...")

        print(f"\nTotal sentences extracted: {sentence_count}")
        print(f"Saved to: {output_file}")

        # Get file size
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print(f"File size: {file_size_mb:.2f} MB")

        return sentence_count


def create_vocabulary_dataset(wiki_xml_path: str, output_file: str,
                              max_articles: int = 50000):
    """
    Main function to create vocabulary dataset from Wikipedia dump
    """
    extractor = WikipediaTextExtractor(wiki_xml_path)
    sentence_count = extractor.extract_to_file(
        output_file=output_file,
        max_articles=max_articles
    )

    return sentence_count


if __name__ == "__main__":
    # Configuration
    WIKI_XML_PATH = "hiwiki-latest-pages-articles.xml"
    OUTPUT_FILE = "hindi_corpus.txt"
    MAX_ARTICLES = 50000  # Limit for reasonable vocab size, adjust as needed

    print("=" * 60)
    print("Wikipedia Hindi Text Extraction")
    print("=" * 60)

    if not os.path.exists(WIKI_XML_PATH):
        print(f"Error: Wikipedia XML file not found at {WIKI_XML_PATH}")
        print("Please download the Hindi Wikipedia dump first.")
        exit(1)

    # Extract text
    sentence_count = create_vocabulary_dataset(
        wiki_xml_path=WIKI_XML_PATH,
        output_file=OUTPUT_FILE,
        max_articles=MAX_ARTICLES
    )

    print("\n" + "=" * 60)
    print("Extraction Complete!")
    print(f"Corpus saved to: {OUTPUT_FILE}")
    print(f"Total sentences: {sentence_count}")
    print("=" * 60)
    print("\nNext step: Use this corpus to train your tokenizer")
    print("Run: python train_tokenizer_from_corpus.py")
