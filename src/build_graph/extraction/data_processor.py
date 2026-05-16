"""
Data Processing Utilities for Graph Construction

This module handles loading, chunking, and preprocessing text data from the
HotpotQA dataset before concept extraction.

1. Loads HotpotQA dataset from JSON file
2. Splits long texts into smaller chunks (LLMs have token limits)
3. Removes duplicate text to save processing time
4. Prepares data in format expected by ConceptExtractor

Key Concepts:
    
    Chunking:
        Because LLMs have maximum input sizes,
        Split long passages into overlapping chunks
        Example: 10,000-token passage -> 3 chunks of 4096 tokens each
    
    Overlap:
        - Last 150 tokens of chunk N = first 150 tokens of chunk N+1
        - Prevents splitting entities/concepts across chunks
        - So the related context continues across chunks
    
    Deduplication:
        - Same passage might appear multiple times in dataset
        - Use MD5 hash to detect identical texts
        - Skip duplicates to avoid redundant processing

HotpotQA Dataset Structure:
    Each sample contains:
        - question: "Which award did Harry Potter win?"
        - answer: "Nestlé Smarties Book Prize"
        - context: List of 10 passages (2 gold + 8 distractors)
            Format: [["Title 1", ["sent1", "sent2"]], ["Title 2", [...]], ...]
        - supporting_facts: Which passages contain the answer
    
    This module converts "context" into individual text passages for extraction.
"""

import re
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from datasets import Dataset


# Token approximation constant
# Research shows: 1 token ≈ 3.5 characters for English text
# Used because we don't have access to actual tokenizer (model-specific)
CHAR_TO_TOKEN_RATIO = 3.5


class TextChunker:
    """
    Splits long texts into smaller chunks that fit within LLM token limits.
    
    How It Works:
        1. Calculate max characters from max tokens (tokens x 3.5)
        2. Split text at sentence boundaries (preserves meaning)
        3. Add overlap between chunks (prevents losing context)
    
    Example:
        Input: 15,000-character passage (~4,300 tokens)
        chunk_size: 4096 tokens (~14,300 chars)
        overlap: 150 tokens (~525 chars)
        
        Output:
            Chunk 1: chars 0-14,300
            Chunk 2: chars 13,775-15,000 (starts 525 chars before end of Chunk 1)
    """
    
    def __init__(self, chunk_size: int = 1024, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.char_ratio = CHAR_TO_TOKEN_RATIO
        
        print(f"Initialized TextChunker:")
        print(f"  Chunk size: {chunk_size} tokens (≈{int(chunk_size * self.char_ratio):,} chars)")
        print(f"  Overlap: {overlap} tokens (≈{int(overlap * self.char_ratio):,} chars)")
        print(f"  Token estimation: 1 token ≈ {self.char_ratio} characters")
    
    def calculate_max_chars(self) -> int:
        """
        Calculate maximum characters per chunk.
        
        Returns:
            Number of characters (tokens × 3.5)
        
        Example:
            4096 tokens × 3.5 = 14,336 characters
        """
        return int(self.chunk_size * self.char_ratio)
    
    def calculate_overlap_chars(self) -> int:
        """
        Calculate overlap in characters.
        
        Returns:
            Number of overlapping characters
        
        Example:
            150 tokens × 3.5 = 525 characters
        """
        return int(self.overlap * self.char_ratio)
    
    def count_tokens(self, text: str) -> int:
        """
        Estimate token count from character count.
        
        Args:
            text: Input text string
        
        Returns:
            Estimated token count
        
        Example:
            "Hello world! How are you?" = 25 chars / 3.5 ≈ 7 tokens
        """
        return int(len(text) / self.char_ratio)
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Strategy:
            1. If text fits in one chunk, return as-is
            2. Otherwise, split at sentence boundaries when possible
            3. Add overlap between consecutive chunks
        
        Args:
            text: Input text to chunk
        
        Returns:
            List of text chunks
        
        Example:
            Input: "Sentence 1. Sentence 2. Sentence 3. Sentence 4."
            Max chars: 30 
            Overlap: 10
            
            Output:
                ["Sentence 1. Sentence 2.", "Sentence 2. Sentence 3.", "Sentence 3. Sentence 4."]
                          ↑ Overlap ↑
        """
        max_chars = self.calculate_max_chars()
        overlap_chars = self.calculate_overlap_chars()
        
        # If text is short enough, no chunking needed
        if len(text) <= max_chars:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + max_chars
            
            # Try to split at sentence boundary (after period)
            # This preserves meaning better than splitting mid-sentence
            if end < len(text):
                # Look for period between halfway point and end
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + max_chars // 2:
                    end = sentence_end + 1  # Include the period
            
            # Extract chunk
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Calculate next start position with overlap
            if overlap_chars > 0:
                # Start next chunk before current chunk ends (creates overlap)
                start = max(end - overlap_chars, start + 10)
            else:
                # No overlap, just continue from where we left off
                start = end
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        return chunks


class DataProcessor:
    """
    Processes HotpotQA dataset for concept extraction.
    
    Workflow:
        1. Load HotpotQA JSON file
        2. Extract passages from "context" field
        3. Chunk long passages into smaller pieces
        4. Remove duplicate passages
        5. Return processed data ready for extraction
    
    Output Format:
        Each processed item contains:
            - text: The passage text
            - metadata: {
                lang: "en",
                title: "Baltimore Orioles",
                sample_id: "5a7a06935542990198eaf050",
                dataset: "hotpotqa",
                chunk_id: 0,
                total_chunks: 1
              }
    """
    
    def __init__(
        self,
        chunk_size: int = 4096,
        chunk_overlap: int = 150,
        remove_spaces: bool = True
    ):
        """
        Initialize data processor.
        
        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Overlapping tokens between chunks 
            remove_spaces: Normalize whitespace
        """
        self.chunker = TextChunker(chunk_size, chunk_overlap)
        self.remove_spaces = remove_spaces
    
    def load_benchmark_dataset(
        self,
        dataset_name: str,
        data_path: str,
        max_samples: int = -1
    ) -> Dataset:
        """
        Load HotpotQA dataset from JSON file.
        
        Args:
            dataset_name: Must be "hotpotqa"
            data_path: Path to directory containing hotpotqa.json
            max_samples: Limit to first N samples (-1 = use all)
        
        Returns:
            Dataset object with processed passages
        
        File Structure Expected:
            data_path/hotpotqa.json containing:
            [
              {
                "_id": "...",
                "question": "...",
                "answer": "...",
                "context": [
                  ["Title 1", ["sentence 1", "sentence 2"]],
                  ["Title 2", ["sentence 1", ...]],
                  ... (10 passages total)
                ]
              },
              ...
            ]
        
        Raises:
            ValueError: If dataset_name is not supported
            FileNotFoundError: If JSON file doesn't exist
        """
        # File mapping (only hotpotqa for this thesis)
        file_mapping = {
            "hotpotqa": "hotpotqa.json"
        }
        
        if dataset_name not in file_mapping:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}\n"
                f"This thesis only uses HotpotQA.\n"
                f"Supported: {list(file_mapping.keys())}"
            )
        
        data_file = Path(data_path) / file_mapping[dataset_name]
        
        if not data_file.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {data_file}\n"
                f"Expected location: {data_path}/{file_mapping[dataset_name]}\n"
                f"Run: python dataset/download_hotpotqa.py first"
            )
        
        print(f"Loading HotpotQA dataset from: {data_file}")
        
        # Load JSON file
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Limit samples if specified
        if max_samples > 0 and len(data) > max_samples:
            data = data[:max_samples]
            print(f"Using first {max_samples} samples (out of {len(data)} total)")
        else:
            print(f"Using all {len(data)} samples")
        
        # Convert to TERAG format (extract passages from context field)
        converted_data = self._convert_benchmark_format(data, dataset_name)
        
        # Create HuggingFace Dataset object
        dataset = Dataset.from_list(converted_data)
        return dataset
    
    def _convert_benchmark_format(
        self,
        data: List[Dict],
        dataset_name: str
    ) -> List[Dict]:
        """
        Convert HotpotQA format to unified passage format.
        
        Extracts individual passages from the "context" field of each sample.
        
        Args:
            data: Raw HotpotQA data (list of samples)
            dataset_name: "hotpotqa"
        
        Returns:
            List of passages with metadata
        
        Example:
            Input: 1 HotpotQA sample with 10 passages in "context"
            Output: 10 separate passage objects
        """
        converted = []
        item_id = 0
        
        for sample in data:
            # Extract text segments based on dataset format
            text_segments = self._extract_text_segments(sample, dataset_name)
            
            # Create one item per passage
            for text, title in text_segments:
                converted_item = {
                    "text": text,
                    "metadata": {
                        "lang": "en",  # HotpotQA is English only
                        "source": f"{dataset_name}_benchmark",
                        "title": title,  # Passage title (e.g., "Baltimore Orioles")
                        "sample_id": sample.get('_id', ''),  # Original HotpotQA ID
                        "dataset": dataset_name,
                        "file_id": f"{dataset_name}_{item_id}"
                    }
                }
                converted.append(converted_item)
                item_id += 1
        
        print(f"Extracted {len(converted)} passages from {len(data)} samples")
        print(f"Average: {len(converted) / len(data):.1f} passages per sample")
        return converted
    
    def _extract_text_segments(
        self,
        sample: Dict,
        dataset_name: str
    ) -> List[Tuple[str, str]]:
        """
        Extract text passages from a single HotpotQA sample.
        
        HotpotQA Format:
            "context": [
                ["Title 1", ["sentence 1", "sentence 2", "sentence 3"]],
                ["Title 2", ["sentence 1", "sentence 2"]],
                ...
            ]
        
        Args:
            sample: Single HotpotQA sample
            dataset_name: "hotpotqa"
        
        Returns:
            List of (full_text, title) tuples
        
        Example:
            Input:
                "context": [
                    ["Harry Potter", ["Harry Potter is a book.", "It won an award."]],
                    ["Nestlé Smarties", ["The award is given annually."]]
                ]
            
            Output:
                [
                    ("Harry Potter is a book. It won an award.", "Harry Potter"),
                    ("The award is given annually.", "Nestlé Smarties")
                ]
        """
        if dataset_name == "hotpotqa":
            # HotpotQA format: context is list of [title, sentences]
            context_data = sample.get('context', [])
            segments = []
            
            for title, paragraphs in context_data:
                # Join sentences into one text string
                if isinstance(paragraphs, list):
                    full_text = ' '.join(paragraphs)
                else:
                    full_text = paragraphs
                
                segments.append((full_text, title))
            
            return segments
        else:
            return []
    
    def prepare_dataset(self, dataset: Dataset) -> List[Dict[str, Any]]:
        """
        Prepare dataset for concept extraction.
        
        Processing Steps:
            1. Normalize whitespace (remove extra spaces)
            2. Skip empty or very short texts
            3. Chunk long texts into smaller pieces
            4. Deduplicate identical texts (using MD5 hash)
        
        Args:
            dataset: Dataset loaded from load_benchmark_dataset()
        
        Returns:
            List of processed samples ready for extraction
        
        Deduplication Example:
            Same passage appears in 3 different samples
            → Only process once, merge metadata
            → Saves ~33% processing time
        
        Output:
            Each sample contains:
                - text: Processed passage text
                - metadata: Enhanced with chunk info
                - chunk_id: Unique identifier for this chunk
                - text_hash: MD5 hash for deduplication
        """
        processed_samples = []
        seen_texts = set()  # Track hashes of texts we've already seen
        text_to_metadata = {}  # Map hash → merged metadata
        
        print("Preprocessing and deduplicating passages...")
        
        for item in tqdm(dataset, desc="Processing passages"):
            text = item.get('text', '')
            metadata = item.get('metadata', {})
            
            # Normalize whitespace if enabled
            # Converts: "Hello    world\n\n" → "Hello world"
            if self.remove_spaces:
                text = re.sub(r'\s+', ' ', text).strip()
            
            # Skip empty or very short texts (< 10 characters)
            if not text or len(text.strip()) < 10:
                continue
            
            # Chunk long texts
            text_chunks = self.chunker.chunk_text(text)
            
            # Process each chunk
            for i, chunk in enumerate(text_chunks):
                chunk = chunk.strip()
                if not chunk or len(chunk) < 10:
                    continue
                
                # Calculate hash for deduplication
                # MD5 creates unique fingerprint for each text
                chunk_hash = hashlib.md5(chunk.encode('utf-8')).hexdigest()
                
                if chunk_hash in seen_texts:
                    # Duplicate found - merge metadata
                    existing_metadata = text_to_metadata[chunk_hash]
                    existing_metadata['source_files'].append(metadata.get('file_id', 'unknown'))
                    existing_metadata['source_docs'].append(metadata.get('dataset', 'unknown'))
                    continue  # Skip processing this duplicate
                
                # Mark as seen
                seen_texts.add(chunk_hash)
                
                # Create metadata for new chunk
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_id'] = i  # Which chunk (0, 1, 2, ...)
                chunk_metadata['total_chunks'] = len(text_chunks)  # How many chunks total
                chunk_metadata['original_length'] = len(text)  # Original text length
                chunk_metadata['text_hash'] = chunk_hash  # For deduplication tracking
                chunk_metadata['source_files'] = [metadata.get('file_id', 'unknown')]
                chunk_metadata['source_docs'] = [metadata.get('dataset', 'unknown')]
                
                text_to_metadata[chunk_hash] = chunk_metadata
                
                # Add to processed samples
                processed_samples.append({
                    'text': chunk,
                    'metadata': chunk_metadata,
                    'chunk_id': f"{metadata.get('file_id', 'unknown')}_{i}",
                    'text_hash': chunk_hash
                })
        
        # Update metadata with merged source information
        for sample in processed_samples:
            chunk_hash = sample['text_hash']
            if chunk_hash in text_to_metadata:
                sample['metadata'] = text_to_metadata[chunk_hash]
        
        # Calculate deduplication statistics
        original_count = len(dataset)
        final_count = len(processed_samples)
        dedup_rate = ((original_count - final_count) / original_count * 100) if original_count > 0 else 0
        
        print(f"\nPreprocessing complete!")
        print(f"  Original passages: {original_count}")
        print(f"  After chunking & deduplication: {final_count}")
        print(f"  Deduplication saved: {dedup_rate:.1f}% processing time")
        print(f"  Ready for concept extraction")
        
        return processed_samples