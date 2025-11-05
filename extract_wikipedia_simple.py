"""
Simple Wikipedia XML Dump Parser for Hindi Text Extraction
This version doesn't use mwparserfromhell - just simple text cleaning
"""

import xml.etree.ElementTree as ET
import re
import os
from typing import List, Iterator

class SimpleWikipediaExtractor:
    """
    Simple extractor for Hindi Wikipedia text
    """

    def __init__(self, xml_file_path: str):
        self.xml_file_path = xml_file_path
        self.namespace = None

    def _detect_namespace(self):
        """Auto-detect XML namespace from file"""
        if self.namespace:
            return self.namespace

        with open(self.xml_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if 'xmlns=' in line and 'mediawiki.org' in line:
                    match = re.search(r'xmlns="([^"]+)"', line)
                    if match:
                        self.namespace = "{" + match.group(1) + "}"
                        print(f"Detected namespace: {self.namespace}")
                        return self.namespace
                if '<page>' in line:
                    break

        self.namespace = "{http://www.mediawiki.org/xml/export-0.11/}"
        print(f"Using default namespace: {self.namespace}")
        return self.namespace

    def simple_clean_text(self, text: str) -> str:
        """
        Simple text cleaning without external dependencies
        """
        if not text:
            return ""

        # Remove common Wikipedia patterns
        # Remove references like <ref>...</ref>
        text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<ref[^>]*\/>', '', text, flags=re.IGNORECASE)

        # Remove HTML comments
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove wikilinks - keep only display text
        # [[Link|Display]] -> Display
        # [[Link]] -> Link
        text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)

        # Remove external links
        text = re.sub(r'\[http[^\]]+\]', '', text)

        # Remove templates {{...}}
        # This is simplified - nested templates might not work perfectly
        text = re.sub(r'\{\{[^}]+\}\}', '', text)
        text = re.sub(r'\{\{.*?\}\}', '', text, flags=re.DOTALL)

        # Remove curly braces
        text = re.sub(r'[\{\}]', '', text)

        # Remove bold/italic markers
        text = re.sub(r"'''?", '', text)

        # Remove section headers
        text = re.sub(r'==+\s*(.+?)\s*==+', r'\1', text)

        # Remove list markers
        text = re.sub(r'^\*+\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\#+\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^[:;]\s*', '', text, flags=re.MULTILINE)

        # Remove table markup
        text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
        text = re.sub(r'^\|.*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^!.*', '', text, flags=re.MULTILINE)

        # Remove file/image references
        text = re.sub(r'\[\[(?:File|Image|चित्र):[^\]]+\]\]', '', text, flags=re.IGNORECASE)

        # Remove category links
        text = re.sub(r'\[\[(?:Category|श्रेणी):[^\]]+\]\]', '', text, flags=re.IGNORECASE)

        # Remove HTML entities
        text = re.sub(r'&[a-z]+;', ' ', text)
        text = re.sub(r'&#?\w+;', ' ', text)

        # Keep only Hindi text, spaces, numbers, and basic punctuation
        # Devanagari: \u0900-\u097F
        text = re.sub(r'[^\u0900-\u097F\u0980-\u09FF\s\d\.,!?;:()\[\]\-\'\"।॥]', ' ', text)

        # Clean up whitespace
        text = re.sub(r'\n\s*\n+', '\n', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    def is_valid_hindi_text(self, text: str, min_hindi_ratio: float = 0.3) -> bool:
        """Check if text has enough Hindi content"""
        if not text or len(text) < 50:
            return False

        hindi_chars = len(re.findall(r'[\u0900-\u097F]', text))
        total_chars = len(re.sub(r'\s', '', text))

        if total_chars == 0:
            return False

        return (hindi_chars / total_chars) >= min_hindi_ratio

    def split_sentences(self, text: str) -> List[str]:
        """Split into sentences"""
        sentences = re.split(r'[।\.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_articles(self, max_articles: int = 50000, min_length: int = 100):
        """
        Extract articles from Wikipedia dump
        """
        print(f"Starting extraction from: {self.xml_file_path}")
        print(f"Max articles: {max_articles}")

        self._detect_namespace()

        article_count = 0
        valid_count = 0
        sentence_count = 0

        sentences = []

        try:
            # Parse XML
            context = ET.iterparse(self.xml_file_path, events=('end',))

            for event, elem in context:
                tag_name = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

                if tag_name == 'page':
                    # Get namespace
                    ns_elem = elem.find(f"{self.namespace}ns")
                    if ns_elem is not None and ns_elem.text != '0':
                        elem.clear()
                        continue

                    # Get title
                    title_elem = elem.find(f"{self.namespace}title")
                    title = title_elem.text if title_elem is not None else ""

                    # Skip special pages
                    skip_patterns = [':', 'साँचा', 'श्रेणी', 'चित्र', 'विकिपीडिया',
                                   'सहायता', 'मीडियाविकि', 'Template', 'Category',
                                   'File', 'Wikipedia', 'Help', 'MediaWiki']

                    if any(skip in title for skip in skip_patterns):
                        elem.clear()
                        continue

                    # Skip redirects
                    redirect_elem = elem.find(f"{self.namespace}redirect")
                    if redirect_elem is not None:
                        elem.clear()
                        continue

                    # Get text
                    revision = elem.find(f"{self.namespace}revision")
                    if revision is None:
                        elem.clear()
                        continue

                    text_elem = revision.find(f"{self.namespace}text")
                    if text_elem is None or text_elem.text is None:
                        elem.clear()
                        continue

                    # Clean text
                    cleaned = self.simple_clean_text(text_elem.text)

                    if len(cleaned) >= min_length and self.is_valid_hindi_text(cleaned):
                        valid_count += 1

                        # Split into sentences
                        sents = self.split_sentences(cleaned)
                        for sent in sents:
                            if len(sent) >= 20:
                                sentences.append(sent)
                                sentence_count += 1

                    article_count += 1

                    if article_count % 1000 == 0:
                        print(f"Processed: {article_count} articles | Valid: {valid_count} | Sentences: {sentence_count}")

                    if max_articles and valid_count >= max_articles:
                        print(f"Reached limit: {max_articles} valid articles")
                        break

                    elem.clear()

        except Exception as e:
            print(f"Error during parsing: {e}")
            import traceback
            traceback.print_exc()

        print(f"\nExtraction complete!")
        print(f"Total articles: {article_count}")
        print(f"Valid Hindi articles: {valid_count}")
        print(f"Total sentences: {sentence_count}")

        return sentences

    def save_to_file(self, output_file: str, max_articles: int = 50000):
        """Extract and save to file"""
        print("=" * 70)
        print("Simple Wikipedia Text Extraction")
        print("=" * 70)

        sentences = self.extract_articles(max_articles=max_articles)

        if not sentences:
            print("WARNING: No sentences extracted!")
            print("\nTroubleshooting:")
            print("1. Check that the XML file is not corrupted")
            print("2. Verify the file contains Hindi Wikipedia data")
            print("3. Try increasing max_articles or reducing min_hindi_ratio")
            return 0

        # Save to file
        print(f"\nSaving to: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in sentences:
                f.write(sentence + '\n')

        file_size = os.path.getsize(output_file) / (1024 * 1024)
        print(f"Saved {len(sentences)} sentences")
        print(f"File size: {file_size:.2f} MB")

        # Show sample
        print("\nSample sentences:")
        for i, sent in enumerate(sentences[:5], 1):
            print(f"{i}. {sent[:100]}{'...' if len(sent) > 100 else ''}")

        return len(sentences)


if __name__ == "__main__":
    WIKI_FILE = "hiwiki-latest-pages-articles.xml"
    OUTPUT_FILE = "hindi_corpus.txt"
    MAX_ARTICLES = 50000

    if not os.path.exists(WIKI_FILE):
        print(f"ERROR: Wikipedia file not found: {WIKI_FILE}")
        exit(1)

    extractor = SimpleWikipediaExtractor(WIKI_FILE)
    sentence_count = extractor.save_to_file(OUTPUT_FILE, max_articles=MAX_ARTICLES)

    if sentence_count > 0:
        print("\n" + "=" * 70)
        print("SUCCESS! Corpus created successfully")
        print("=" * 70)
        print(f"\nNext step:")
        print(f"  python train_tokenizer_from_corpus.py")
    else:
        print("\n" + "=" * 70)
        print("FAILED: No data extracted")
        print("=" * 70)
