"""
Concept Extractor for Graph Construction

This module extracts named entities and document-level concepts from text passages
using an LLM (Local LLaMA or OpenAI API). This is Step 1 of the graph construction
pipeline.

What This File Does:
    1. Takes processed passages from DataProcessor
    2. Sends each passage to LLM with extraction prompt
    3. Parses LLM output to extract entities and concepts
    4. Filters out low-quality concepts (single chars, stopwords, etc.)
    5. Saves results to JSONL and CSV files

Key Concepts:
    
    Named Entity (NER):
        - Specific, identifiable real-world objects
        - Types: PERSON, ORG, GPE (location), DATE, EVENT, WORK_OF_ART
        - Examples: "Baltimore Orioles", "Manuel Machado", "Miami", "July 6, 1992"
        - Abstraction level: SPECIFIC (refers to one concrete thing)
    
    Document-Level Concept:
        - High-level theme or category that summarizes the passage
        - Not specific entities, but abstract ideas
        - Examples: "Professional Baseball Player", "Athlete Biography", "Sports Team"
        - Abstraction level: ABSTRACT (can apply to many things)
    
    Difference Example:
        Passage: "Manuel Machado plays for Baltimore Orioles in MLB."
        
        Named Entities (specific):
            - Manuel Machado (PERSON)
            - Baltimore Orioles (ORG)
            - MLB (ORG)
        
        Document Concepts (abstract):
            - Professional Baseball Player
            - Sports Organization
            - Athletic Career
    
    Low-Quality Concepts (Filtered Out):
        - Single characters: "a", "x", "3"
        - Pure numbers: "123", "2024"
        - Stopwords: "the", "and", "or", "in", "of"
        - Generic words: "thing", "stuff", "it", "this"
        - Pure symbols: "...", "---", "***"
        - Null/empty: "null", "n/a", "unknown"
    

Extraction Process:
    1. DataProcessor chunks text into passages
    2. For each batch of passages:
        a. Create prompt: "Extract entities and concepts from: [passage text]"
        b. Send to LLM (Ollama or OpenAI)
        c. LLM responds: "ENTITIES: A, B, C\nCONCEPTS: X, Y, Z"
        d. Parse response into structured data
        e. Filter low-quality concepts
        f. Save to file
    3. Convert JSONL to CSV for graph building

Output Files:
    - concepts_*.jsonl: Raw extraction results (one passage per line)
    - concepts_*.csv: All concepts with metadata
    - passages_*.csv: All passages with metadata
    - token_usage_*.json: API usage statistics
"""

import os
import json
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from tqdm import tqdm

from utils.config_loader import ConfigLoader
from utils.llm_client import LLMClient
from extraction.data_processor import DataProcessor


class ConceptOutputParser:
    """
    Parses LLM extraction outputs into structured concept dictionaries.
    
    Expected LLM Output Format:
        Passage 1:
        ENTITIES: Entity1, Entity2, Entity3
        CONCEPTS: Concept1, Concept2
        
        Passage 2:
        ENTITIES: Entity4, Entity5
        CONCEPTS: Concept3, Concept4
    
    Parsed Output:
        [
          {
            "named_entities": [{"name": "entity1"}, {"name": "entity2"}],
            "document_level_concepts": [{"name": "concept1"}, ...]
          },
          ...
        ]
    """
    
    def __init__(
        self,
        normalize_names: bool = True,
        filter_low_quality: bool = True
    ):
        """
        Initialize output parser.
        
        Args:
            normalize_names: Lowercase and clean concept names
            filter_low_quality: Remove single chars, stopwords, etc.
        """
        self.normalize_names = normalize_names
        self.filter_low_quality = filter_low_quality
    
    def normalize_concept_name(self, name: str) -> str:
        """
        Normalize concept name for consistency.
        
        Normalization Steps:
            1. Convert to lowercase
            2. Remove extra whitespace
            3. Remove special characters (except - . , ( ) /)
            4. Limit to 100 characters
        
        Args:
            name: Raw concept name from LLM
        
        Returns:
            Normalized concept name
        
        Examples:
            "Baltimore  Orioles" → "baltimore orioles"
            "BASEBALL PLAYER!" → "baseball player"
            "The Quick Brown Fox Jumps Over..." (120 chars) → "the quick brown fox..." (100 chars)
        """
        if not self.normalize_names or not name or not isinstance(name, str):
            return name
        
        # Convert to lowercase
        normalized = name.strip().lower()
        
        # Replace multiple spaces with single space
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Remove special characters (keep alphanumeric, spaces, and - . , ( ) /)
        normalized = re.sub(r'[^\w\s\-\.\,\(\)\/]', '', normalized)
        
        # Limit length to prevent extremely long concepts
        if len(normalized) > 100:
            normalized = normalized[:97] + "..."
        
        # Filter empty results after normalization
        if len(normalized.strip()) < 2:
            return ""
        
        return normalized
    
    def is_low_quality_concept(self, name: str) -> bool:
        """
        Check if concept is low quality and should be filtered out.
        
        Low Quality Criteria:
            1. Empty or too short (< 2 characters)
            2. Pure numbers: "123", "2024"
            3. Single characters: "a", "x", "3"
            4. Common stopwords: "the", "and", "or", "in", "of", "with"
            5. Generic terms: "null", "none", "unknown", "n/a"
            6. Pure symbols: "...", "---", "***"
        
        Args:
            name: Concept name to check
        
        Returns:
            True if concept should be filtered out, False if keep
        
        Examples:
            is_low_quality_concept("Baltimore Orioles") → False (keep)
            is_low_quality_concept("the") → True (filter)
            is_low_quality_concept("123") → True (filter)
            is_low_quality_concept("a") → True (filter)
            is_low_quality_concept("null") → True (filter)
        """
        if not self.filter_low_quality:
            return False  # Quality filtering disabled
        
        # Empty or too short
        if not name or len(name.strip()) < 2:
            return True
        
        # Pure numbers (e.g., "123", "2024")
        if name.strip().isdigit():
            return True
        
        # Single characters
        if len(name.strip()) == 1:
            return True
        
        # Common stopwords and generic terms
        low_quality_terms = {
            # Articles & pronouns
            'the', 'a', 'an', 'this', 'that', 'these', 'those',
            # Conjunctions
            'and', 'or', 'but', 'nor', 'yet', 'so',
            # Prepositions
            'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from',
            # Verbs
            'is', 'are', 'was', 'were', 'been', 'being', 'be', 'have', 'has', 'had',
            # Generic/null terms
            'null', 'none', 'empty', 'unknown', 'undefined', 'n/a', 'na', 'tbd', 'tbc',
            # Very generic
            'it', 'thing', 'stuff', 'something', 'anything', 'nothing'
        }
        
        if name.strip().lower() in low_quality_terms:
            return True
        
        # Pure symbols (e.g., "...", "---", "***")
        # Matches strings with only non-word characters
        if re.match(r'^[^\w]*$', name.strip()):
            return True
        
        return False  # Passed all quality checks
    
    def parse_simple_format(self, output: str) -> Dict[str, Any]:
        """
        Parse simple single-passage format output.
        
        Expected Format:
            ENTITIES: Entity1, Entity2, Entity3
            CONCEPTS: Concept1, Concept2
        
        Args:
            output: LLM output string
        
        Returns:
            Dictionary with named_entities and document_level_concepts lists
        
        Example:
            Input:
                "ENTITIES: Baltimore Orioles, Manuel Machado, MLB
                 CONCEPTS: Professional Baseball, Sports Organization"
            
            Output:
                {
                  "named_entities": [
                    {"name": "baltimore orioles"},
                    {"name": "manuel machado"},
                    {"name": "mlb"}
                  ],
                  "document_level_concepts": [
                    {"name": "professional baseball"},
                    {"name": "sports organization"}
                  ]
                }
        """
        entities = []
        concepts = []
        
        lines = output.strip().split('\n')
        for line in lines:
            line = line.strip()
            
            # Look for ENTITIES: line
            if line.startswith('ENTITIES:'):
                # Extract everything after "ENTITIES:"
                entity_text = line.split(':', 1)[1].strip()
                if entity_text and entity_text != '':
                    # Split by comma
                    entity_names = [name.strip() for name in entity_text.split(',') if name.strip()]
                    # Normalize and filter
                    entities = [
                        {"name": self.normalize_concept_name(name)}
                        for name in entity_names
                        if not self.is_low_quality_concept(name)
                    ]
            
            # Look for CONCEPTS: line
            elif line.startswith('CONCEPTS:'):
                concept_text = line.split(':', 1)[1].strip()
                if concept_text and concept_text != '':
                    concept_names = [name.strip() for name in concept_text.split(',') if name.strip()]
                    concepts = [
                        {"name": self.normalize_concept_name(name)}
                        for name in concept_names
                        if not self.is_low_quality_concept(name)
                    ]
        
        return {
            "named_entities": entities,
            "document_level_concepts": concepts
        }
    
    def parse_batch_format(self, output: str, expected_count: int) -> List[Dict[str, Any]]:
        """
        Parse batch format output with multiple passages.
        
        Expected Format:
            === Passage 1 ===
            ENTITIES: ...
            CONCEPTS: ...
            
            === Passage 2 ===
            ENTITIES: ...
            CONCEPTS: ...
        
        Args:
            output: LLM output string with multiple passages
            expected_count: Number of passages we sent to LLM
        
        Returns:
            List of concept dictionaries (one per passage)
        
        Handling Edge Cases:
            - If LLM doesn't mark passage boundaries, treat as single passage
            - If fewer passages than expected, pad with empty results
            - If more passages than expected, truncate to expected count
        """
        results = []
        current_entities = []
        current_concepts = []
        
        lines = output.strip().split('\n')
        for line in lines:
            line = line.strip()
            
            # Detect passage boundary markers
            if (line.startswith('=== Passage') or
                line.startswith('PASSAGE_') or
                (line.startswith('Passage') and ':' in line and len(line.split(':')[0].strip()) < 20)):
                
                # Save previous passage data (if any)
                if current_entities or current_concepts:
                    results.append({
                        "named_entities": current_entities,
                        "document_level_concepts": current_concepts
                    })
                
                # Reset for new passage
                current_entities = []
                current_concepts = []
            
            # Parse ENTITIES line
            elif line.startswith('ENTITIES:'):
                entity_text = line.split(':', 1)[1].strip()
                if entity_text and entity_text != '':
                    entity_names = [name.strip() for name in entity_text.split(',') if name.strip()]
                    current_entities = [
                        {"name": self.normalize_concept_name(name)}
                        for name in entity_names
                        if not self.is_low_quality_concept(name)
                    ]
            
            # Parse CONCEPTS line
            elif line.startswith('CONCEPTS:'):
                concept_text = line.split(':', 1)[1].strip()
                if concept_text and concept_text != '':
                    concept_names = [name.strip() for name in concept_text.split(',') if name.strip()]
                    current_concepts = [
                        {"name": self.normalize_concept_name(name)}
                        for name in concept_names
                        if not self.is_low_quality_concept(name)
                    ]
        
        # Save last passage
        if current_entities or current_concepts:
            results.append({
                "named_entities": current_entities,
                "document_level_concepts": current_concepts
            })
        
        # Fallback: If no passage boundaries found, treat entire output as one passage
        if len(results) == 0 and expected_count > 0:
            all_entities = []
            all_concepts = []
            
            for line in lines:
                line = line.strip()
                if line.startswith('ENTITIES:'):
                    entity_text = line.split(':', 1)[1].strip()
                    if entity_text:
                        entity_names = [name.strip() for name in entity_text.split(',') if name.strip()]
                        all_entities.extend([
                            {"name": self.normalize_concept_name(name)}
                            for name in entity_names
                            if not self.is_low_quality_concept(name)
                        ])
                elif line.startswith('CONCEPTS:'):
                    concept_text = line.split(':', 1)[1].strip()
                    if concept_text:
                        concept_names = [name.strip() for name in concept_text.split(',') if name.strip()]
                        all_concepts.extend([
                            {"name": self.normalize_concept_name(name)}
                            for name in concept_names
                            if not self.is_low_quality_concept(name)
                        ])
            
            if all_entities or all_concepts:
                results.append({
                    "named_entities": all_entities,
                    "document_level_concepts": all_concepts
                })
        
        # Ensure correct result count (pad with empty if needed)
        while len(results) < expected_count:
            results.append({"named_entities": [], "document_level_concepts": []})
        
        # Truncate if too many results
        return results[:expected_count]


class ConceptExtractor:
    """
    Main concept extractor for Step 1 of graph construction pipeline.
    
    Workflow:
        1. Load dataset → DataProcessor.load_benchmark_dataset()
        2. Prepare passages → DataProcessor.prepare_dataset()
        3. Extract concepts → extract_concepts_batch()
        4. Save JSONL → run_extraction()
        5. Convert to CSV → create_csv_files()
        6. Track usage → aggregate_usage_stats()
    
    Batching Strategy:
        - optimized_batch_size: How many passages per API call
        - batch_size=1: Process 1 passage at a time (safe for 8GB RAM)
        - batch_size=5: Process 5 passages at once (faster, needs 16GB+ RAM)
        - max_workers: How many parallel API calls (1 for Ollama, 3+ for cloud)
    """
    
    def __init__(
        self,
        config: ConfigLoader,
        llm_client: LLMClient,
        output_dir: str = "output"
    ):
        """
        Initialize concept extractor.
        
        Args:
            config: Configuration loader (settings from config.yaml)
            llm_client: LLM client (talks to Ollama or OpenAI)
            output_dir: Where to save extraction results
        """
        self.config = config
        self.llm_client = llm_client
        self.output_dir = Path(output_dir)
        
        # Initialize data processor (handles chunking, deduplication)
        self.data_processor = DataProcessor(
            chunk_size=config.extraction.text_chunk_size,
            chunk_overlap=config.extraction.chunk_overlap,
            remove_spaces=config.extraction.remove_doc_spaces
        )
        
        # Initialize output parser (parses LLM responses)
        self.parser = ConceptOutputParser(
            normalize_names=config.extraction.normalize_concept_names,
            filter_low_quality=config.extraction.filter_low_quality
        )
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "concepts").mkdir(exist_ok=True)  # JSONL files
        (self.output_dir / "concept_csv").mkdir(exist_ok=True)  # CSV files
        (self.output_dir / "usage").mkdir(exist_ok=True)  # Token usage stats
    
    def load_dataset(
        self,
        dataset_name: str,
        data_path: str,
        max_samples: int = -1
    ):
        """
        Load HotpotQA dataset.
        
        This is a thin wrapper around DataProcessor.load_benchmark_dataset()
        
        Args:
            dataset_name: "hotpotqa"
            data_path: Path to data directory
            max_samples: Limit to N samples (-1 = all)
        
        Returns:
            Dataset object
        """
        return self.data_processor.load_benchmark_dataset(
            dataset_name,
            data_path,
            max_samples
        )
    
    def create_extraction_messages(
        self,
        text_batch: List[str],
        system_message: str,
        prompt_template: str
    ) -> List[List[Dict]]:
        """
        Create message format for LLM API.
        
        Creates one message per passage (for parallel processing).
        
        Args:
            text_batch: List of passage texts
            system_message: System prompt (defines LLM role)
            prompt_template: User prompt template
        
        Returns:
            List of message lists (one per passage)
        
        Message Format:
            [
              [
                {"role": "system", "content": "Extract entities and concepts..."},
                {"role": "user", "content": "Passage text here"}
              ],
              [
                {"role": "system", "content": "Extract entities and concepts..."},
                {"role": "user", "content": "Next passage text here"}
              ],
              ...
            ]
        """
        messages = []
        
        for text in text_batch:
            user_msg = f"{prompt_template}\n\n{text}"
            
            message = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_msg}
            ]
            messages.append(message)
        
        return messages
    
    def create_batch_extraction_message(
        self,
        text_batch: List[str],
        system_message: str,
        prompt_template: str
    ) -> List[Dict]:
        """
        Create a single message for batch extraction.
        
        Combines multiple passages into one API call (more efficient).
        
        Args:
            text_batch: List of passage texts
            system_message: System prompt
            prompt_template: User prompt template
        
        Returns:
            Single message list containing all passages
        
        Format:
            [
              {"role": "system", "content": "..."},
              {"role": "user", "content": "
                === Passage 1 ===
                [text 1]
                
                === Passage 2 ===
                [text 2]
                ...
              "}
            ]
        """
        # Combine all passages with clear boundaries
        passages_text = ""
        for i, text in enumerate(text_batch, 1):
            passages_text += f"\n=== Passage {i} ===\n{text}\n"
        
        user_msg = f"{prompt_template}\n{passages_text}"
        
        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_msg}
        ]
    
    def extract_concepts_batch(
        self,
        text_batch: List[str],
        batch_size: int = 5
    ) -> List[Dict]:
        """
        Extract concepts from a batch of passages.
        
        This is where the actual LLM extraction happens
        
        Process:
            1. Group passages into mini-batches (batch_size passages each)
            2. Create extraction message for each mini-batch
            3. Send all mini-batches to LLM in parallel
            4. Parse responses
            5. Return concept dictionaries
        
        Args:
            text_batch: List of passage texts
            batch_size: Passages per API call (1 for low RAM, 5+ for high RAM)
        
        Returns:
            List of extraction results (one per passage)
        
        Example:
            Input: 10 passages, batch_size=5
            → 2 API calls (5 passages each)
            → Returns 10 results
        """
        results = []
        
        # Load prompts from prompts.yaml
        prompts = self.llm_client.prompts["concept_extraction"]
        system_msg = prompts["system_message"]
        passage_prompt = prompts["passage_prompt"]
        
        # Create batched messages
        messages = []
        batch_info = []  # Track which passages are in each batch
        
        # Split text_batch into mini-batches of size batch_size
        for i in range(0, len(text_batch), batch_size):
            current_batch = text_batch[i:i+batch_size]
            
            # Create single message containing all passages in this mini-batch
            message = self.create_batch_extraction_message(
                current_batch,
                system_msg,
                passage_prompt
            )
            messages.append(message)
            batch_info.append(current_batch)
        
        try:
            # Send all mini-batches to LLM in parallel
            outputs = self.llm_client.generate_response(
                messages,
                max_new_tokens=self.config.extraction.max_new_tokens * batch_size,
                temperature=self.config.extraction.temperature,
                return_text_only=not self.config.extraction.record_usage,
                max_workers=self.config.extraction.max_workers
            )
            
            # Parse outputs
            for batch_idx, (output, current_batch) in enumerate(zip(outputs, batch_info)):
                # Separate text and usage if tracking
                if self.config.extraction.record_usage:
                    text_output, usage = output
                else:
                    text_output = output
                    usage = None
                
                # Parse LLM response for this mini-batch
                batch_results = self.parser.parse_batch_format(text_output, len(current_batch))
                
                # Add results with usage stats
                for j, parsed_data in enumerate(batch_results):
                    result = {
                        'named_entities': parsed_data.get('named_entities', []),
                        'document_level_concepts': parsed_data.get('document_level_concepts', []),
                        'raw_output': text_output
                    }
                    
                    if usage:
                        # Divide usage across passages in batch (approximation)
                        avg_usage = {
                            k: v/len(current_batch) 
                            for k, v in usage.items() 
                            if isinstance(v, (int, float))
                        }
                        result['usage'] = avg_usage
                    
                    results.append(result)
        
        except Exception as e:
            print(f"Error in batch concept extraction: {e}")
            # On error, return empty results for all passages
            for _ in text_batch:
                results.append({"named_entities": [], "document_level_concepts": []})
        
        return results
    
    def run_extraction(
        self,
        dataset_name: str,
        data_path: str,
        max_samples: int = -1
    ) -> str:
        """
        Run full concept extraction pipeline.
        
        This is the main entry point for Step 1
        
        Workflow:
            1. Load HotpotQA dataset
            2. Preprocess passages (chunk, deduplicate)
            3. Extract concepts in batches
            4. Save results to JSONL file
        
        Args:
            dataset_name: "hotpotqa"
            data_path: Path to data directory
            max_samples: Limit processing (-1 = all)
        
        Returns:
            Path to output JSONL file (concepts_hotpotqa_TIMESTAMP.jsonl)
        
        Output File Format (JSONL):
            Each line is a JSON object:
            {
              "chunk_id": "hotpotqa_0_0",
              "metadata": {...},
              "text": "Passage text here...",
              "extracted_concepts": {
                "named_entities": [{"name": "..."}, ...],
                "document_level_concepts": [{"name": "..."}, ...],
                "usage": {"prompt_tokens": 123, ...}
              }
            }
        """
        print("=" * 80)
        print("Starting concept extraction (Step 1)...")
        print(f"Dataset: {dataset_name}")
        print(f"Max samples: {max_samples if max_samples > 0 else 'all'}")
        print("=" * 80)
        
        # Load and preprocess dataset
        dataset = self.load_dataset(dataset_name, data_path, max_samples)
        processed_data = self.data_processor.prepare_dataset(dataset)
        
        print(f"\nProcessing {len(processed_data)} text chunks")
        
        # Create output file
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        output_file = self.output_dir / "concepts" / f"concepts_{dataset_name}_{timestamp}.jsonl"
        
        # Get batch size from config
        batch_size = self.config.extraction.batch_size
        
        if self.config.extraction.optimized_batching:
            print(f"Using optimized batching: {self.config.extraction.optimized_batch_size} documents per API call")
            print(f"Expected speed: {batch_size // self.config.extraction.optimized_batch_size}x faster than sequential\n")
        
        # Extract concepts in batches and write to file
        with open(output_file, "w", encoding="utf-8") as f:
            for i in tqdm(range(0, len(processed_data), batch_size), desc="Extracting concepts"):
                batch = processed_data[i:i + batch_size]
                
                # Prepare text batch (add titles for context)
                text_batch = []
                for item in batch:
                    title = item['metadata'].get('title', '').strip()
                    text = item['text']
                    
                    # Include title for better extraction quality
                    if title:
                        combined_text = f"Title: {title}\n\n{text}"
                    else:
                        combined_text = text
                    
                    text_batch.append(combined_text)
                
                # Extract concepts
                if self.config.extraction.optimized_batching:
                    concept_results = self.extract_concepts_batch(
                        text_batch,
                        self.config.extraction.optimized_batch_size
                    )
                else:
                    # Fallback: one passage per API call
                    concept_results = self.extract_concepts_batch(text_batch, 1)
                
                # Write results to JSONL
                for j in range(min(len(concept_results), len(batch))):
                    result = concept_results[j]
                    batch_item = batch[j]
                    
                    output_item = {
                        'chunk_id': batch_item['chunk_id'],
                        'metadata': batch_item['metadata'],
                        'text': batch_item['text'],
                        'extracted_concepts': result
                    }
                    
                    # Write as single-line JSON
                    f.write(json.dumps(output_item, ensure_ascii=False) + "\n")
        
        print(f"\nExtraction completed!")
        print(f"Output file: {output_file}")
        
        return str(output_file)
    
    def create_csv_files(self, concept_file: str) -> Tuple[str, str]:
        """
        Convert JSONL extraction results to CSV format for graph building.
        
        Creates two CSV files:
            1. concepts_*.csv - All extracted concepts with metadata
            2. passages_*.csv - All passages with metadata
        
        Args:
            concept_file: Path to concepts_*.jsonl from run_extraction()
        
        Returns:
            Tuple of (concepts_csv_path, passages_csv_path)
        
        Concepts CSV Format:
            concept_id,name,type,abstraction_level,source_doc,passage_id,chunk_id
            concept_0,baltimore orioles,entity,specific,hotpotqa,passage_0,hotpotqa_0_0
            concept_1,mlb,entity,specific,hotpotqa,passage_0,hotpotqa_0_0
            concept_2,professional baseball,document,abstract,hotpotqa,passage_0,hotpotqa_0_0
        
        Passages CSV Format:
            passage_id,chunk_id,text,source_doc,title,dataset,word_count,text_hash
            passage_0,hotpotqa_0_0,"Manuel Machado...",hotpotqa,Manuel Machado,hotpotqa,150,abc123...
        """
        print("\nCreating CSV files for graph construction...")
        
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        concepts_csv = self.output_dir / "concept_csv" / f"concepts_{timestamp}.csv"
        passages_csv = self.output_dir / "concept_csv" / f"passages_{timestamp}.csv"
        
        all_concepts = []
        all_passages = []
        concept_id_counter = 0
        passage_id_counter = 0
        
        # Read JSONL file line by line
        with open(concept_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    extracted = data.get('extracted_concepts', {})
                    chunk_id = data.get('chunk_id', '')
                    passage_text = data.get('text', '')
                    metadata = data.get('metadata', {})
                    
                    # Handle merged source information from deduplication
                    source_docs = metadata.get('source_docs', [])
                    source_files = metadata.get('source_files', [])
                    
                    source_doc = ','.join(list(set(source_docs))) if source_docs else metadata.get('dataset', '')
                    merged_chunk_id = ','.join(list(set(source_files))) if source_files else chunk_id
                    
                    # Create passage record
                    passage_row = {
                        'passage_id': f"passage_{passage_id_counter}",
                        'chunk_id': merged_chunk_id,
                        'text': passage_text,
                        'source_doc': source_doc,
                        'title': metadata.get('title', ''),
                        'dataset': metadata.get('dataset', ''),
                        'word_count': len(passage_text.split()),
                        'text_hash': metadata.get('text_hash', '')
                    }
                    all_passages.append(passage_row)
                    current_passage_id = passage_row['passage_id']
                    passage_id_counter += 1
                    
                    # Process named entities
                    for concept in extracted.get('named_entities', []):
                        if isinstance(concept, dict) and 'name' in concept:
                            concept_row = {
                                'concept_id': f"concept_{concept_id_counter}",
                                'name': concept.get('name', ''),
                                'type': 'entity',  # Named entity (specific)
                                'abstraction_level': 'specific',
                                'source_doc': source_doc,
                                'passage_id': current_passage_id,
                                'chunk_id': merged_chunk_id
                            }
                            all_concepts.append(concept_row)
                            concept_id_counter += 1
                    
                    # Process document-level concepts
                    for concept in extracted.get('document_level_concepts', []):
                        if isinstance(concept, dict) and 'name' in concept:
                            concept_row = {
                                'concept_id': f"concept_{concept_id_counter}",
                                'name': concept.get('name', ''),
                                'type': 'document',  # Document concept (abstract)
                                'abstraction_level': 'abstract',
                                'source_doc': source_doc,
                                'passage_id': current_passage_id,
                                'chunk_id': merged_chunk_id
                            }
                            all_concepts.append(concept_row)
                            concept_id_counter += 1
                
                except Exception as e:
                    print(f"Error processing line: {e}")
                    continue
        
        # Write concepts CSV
        if all_concepts:
            concept_fieldnames = ['concept_id', 'name', 'type', 'abstraction_level',
                                  'source_doc', 'passage_id', 'chunk_id']
            with open(concepts_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=concept_fieldnames)
                writer.writeheader()
                writer.writerows(all_concepts)
            
            print(f"✓ Created concepts CSV: {concepts_csv}")
            print(f"  Total concepts: {len(all_concepts)}")
        
        # Write passages CSV
        if all_passages:
            passage_fieldnames = ['passage_id', 'chunk_id', 'text', 'source_doc',
                                  'title', 'dataset', 'word_count', 'text_hash']
            with open(passages_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=passage_fieldnames)
                writer.writeheader()
                writer.writerows(all_passages)
            
            print(f"✓ Created passages CSV: {passages_csv}")
            print(f"  Total passages: {len(all_passages)}")
        
        return str(concepts_csv), str(passages_csv)
    
    def aggregate_usage_stats(self, concept_file: str) -> Tuple[str, Dict]:
        """
        Aggregate token usage statistics for cost tracking.
        
        Reads JSONL file and sums up all token usage from API calls.
        
        Args:
            concept_file: Path to concepts_*.jsonl
        
        Returns:
            Tuple of (usage_file_path, usage_summary_dict)
        
        Usage Summary Contains:
            - model: Model name used
            - num_calls: Total API calls made
            - totals: Total prompt/completion/total tokens and time
            - avg_per_call: Average tokens per API call
        """
        print("\nAggregating token usage statistics...")
        
        totals = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'time': 0.0
        }
        num_calls = 0
        
        # Read JSONL and sum usage
        with open(concept_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    extracted = obj.get('extracted_concepts', {})
                    usage = extracted.get('usage')
                    
                    if isinstance(usage, dict):
                        prompt = usage.get('prompt_tokens', usage.get('input_tokens', 0)) or 0
                        completion = usage.get('completion_tokens', usage.get('output_tokens', 0)) or 0
                        total = usage.get('total_tokens', 0) or (prompt + completion)
                        time_cost = usage.get('time', 0.0) or 0.0
                        
                        totals['prompt_tokens'] += float(prompt)
                        totals['completion_tokens'] += float(completion)
                        totals['total_tokens'] += float(total)
                        totals['time'] += float(time_cost)
                        num_calls += 1
                
                except Exception:
                    continue
        
        # Create summary
        usage_summary = {
            'model': self.llm_client.model_name,
            'num_calls': num_calls,
            'samples': num_calls,  # Alias for num_calls
            'totals': totals,
            'avg_per_call': {
                'prompt_tokens': totals['prompt_tokens'] / num_calls if num_calls else 0,
                'completion_tokens': totals['completion_tokens'] / num_calls if num_calls else 0,
                'total_tokens': totals['total_tokens'] / num_calls if num_calls else 0,
                'time': totals['time'] / num_calls if num_calls else 0.0
            },
            'created_at': datetime.now().isoformat(),
            'concept_output_file': concept_file
        }
        
        # Save usage file
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        usage_file = self.output_dir / "usage" / f"token_usage_{timestamp}.json"
        
        with open(usage_file, 'w', encoding='utf-8') as f:
            json.dump(usage_summary, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Token usage saved: {usage_file}")
        print(f"  Total API calls: {num_calls}")
        print(f"  Total tokens: {int(totals['total_tokens']):,}")
        print(f"  Total time: {totals['time']:.1f}s")
        
        return str(usage_file), usage_summary