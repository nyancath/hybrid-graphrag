"""
Configuration loader for TERAG framework (Graph Construction Only).
Loads and manages configuration from YAML files.
"""

import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass


@dataclass
class APIConfig:
    """
    API configuration for LLM providers.
    
    Controls which LLM service to use and how to connect to it.
    
    Attributes:
        provider: Which API to use ("ollama" for local, "openai" for cloud)
        
        Ollama (Local LLM):
            ollama_base_url: Where Ollama server is running (usually localhost:11434)
            ollama_extraction_model: Model for concept extraction (e.g., llama3.1:8b-instruct-q4_K_M)
            ollama_api_key: Not needed for Ollama (set to empty string)
        
        OpenAI (Cloud API):
            openai_base_url: OpenAI API endpoint
            openai_extraction_model: Model for extraction (e.g., gpt-4o-mini)
            openai_api_key: Your OpenAI API key
        
        timeout: How long to wait for API response (seconds)
        max_retries: How many times to retry failed requests
    """
    provider: str = "ollama"
    ollama_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_extraction_model: str = "llama3.1:8b-instruct-q4_K_M"
    ollama_generation_model: str = "llama3.1:8b-instruct-q4_K_M"  # Not used in graph construction
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_extraction_model: str = "gpt-4o-mini"
    openai_generation_model: str = "gpt-4o"  # Not used in graph construction
    timeout: int = 260
    max_retries: int = 5


@dataclass
class ExtractionConfig:
    """
    Configuration for concept extraction (Step 1).
    
    Controls how the LLM extracts entities and concepts from text passages.
    
    Text Processing:
        text_chunk_size: Maximum tokens per chunk (4096 = ~14,000 chars)
        chunk_overlap: Tokens overlapping between chunks (prevents splitting entities)
        remove_doc_spaces: Clean up extra whitespace
    
    Batch Processing (Performance):
        batch_size: Total documents to process
        optimized_batching: Use smart batching
        optimized_batch_size: Documents per API call
        max_workers: Parallel API calls 
        sleep_interval: Pause between batches to avoid rate limits
        batch_rest_frequency: Take longer break after N batches
    
    Model Parameters:
        max_new_tokens: Maximum length of LLM response
        temperature: Randomness (0.1 = consistent, 0.7 = creative)
    
    Concept Filtering:
        normalize_concept_names: Lowercase and clean concept names
        filter_low_quality: Remove single-character or generic concepts
        min_concept_frequency: Minimum times concept must appear to keep it
    
    Extraction Mode:
        extraction_mode: What to extract ("passage_entity_document_concept")
            - passage: Individual text segments
            - entity: Named entities (people, places, organizations)
            - document: Document-level themes
            - concept: High-level abstract concepts
    
    Output:
        record_usage: Track token usage for cost estimation
        save_intermediate_results: Save intermediate files for debugging
    """
    text_chunk_size: int = 4096
    chunk_overlap: int = 150
    remove_doc_spaces: bool = True
    batch_size: int = 320
    optimized_batching: bool = True
    optimized_batch_size: int = 5
    max_workers: int = 16
    sleep_interval: float = 0.1
    batch_rest_frequency: int = 50
    max_new_tokens: int = 1024
    temperature: float = 0.1
    normalize_concept_names: bool = True
    filter_low_quality: bool = True
    min_concept_frequency: int = 1
    extraction_mode: str = "passage_entity_document_concept"
    language: str = "en"
    include_abstraction_levels: bool = True
    include_hierarchical_relations: bool = True
    record_usage: bool = True
    save_intermediate_results: bool = True


@dataclass
class GraphConfig:
    """
    Configuration for graph construction (Step 2).
    
    Controls how extracted concepts are assembled into a knowledge graph.
    
    Node Types:
        create_passage_nodes: Create nodes for text passages (True = keep passages in graph)
        create_concept_nodes: Create nodes for concepts (True = must enable)
    
    Edge Types:
        create_has_passage_edges: Connect concepts to their source passages
            - Direction: concept -> passage (directional)
            - Meaning: "This concept appears in this passage"
        
        create_cooccur_edges: Connect concepts that appear together
            - Direction: concept <-> concept (bidirectional)
            - Meaning: "These concepts co-occur in the same passage"
            - Used for: Finding related concepts, reasoning paths
    
    Co-occurrence Settings:
        max_concepts_per_passage: Limit concepts per passage to avoid explosion
        cooccur_bidirectional: Create edges in both directions (recommended: True)
    
    Clustering (Advanced):
        enable_clustering: Group similar concepts (experimental, usually False)
        clustering_method: Algorithm for clustering ("fast" or "hierarchical")
    
    Output:
        output_format: File format ("graphml" for NetworkX compatibility)
        include_node_attributes: Store metadata (text, titles) in nodes
        include_edge_attributes: Store weights, types in edges
    
    Graph Structure Example:
        [Passage: "Baltimore Orioles play in MLB"]
        
        Nodes:
            - passage_0 (type: passage, text: "Baltimore Orioles...")
            - concept_Baltimore_Orioles (type: concept)
            - concept_MLB (type: concept)
        
        Edges:
            - concept_Baltimore_Orioles → passage_0 (has_passage)
            - concept_MLB → passage_0 (has_passage)
            - concept_Baltimore_Orioles ↔ concept_MLB (co_occur)
    """
    create_passage_nodes: bool = True
    create_concept_nodes: bool = True
    create_has_passage_edges: bool = True
    create_cooccur_edges: bool = True
    max_concepts_per_passage: int = 500
    cooccur_bidirectional: bool = True
    enable_clustering: bool = False
    clustering_method: str = "fast"
    output_format: str = "graphml"
    include_node_attributes: bool = True
    include_edge_attributes: bool = True


@dataclass
class GeneralConfig:
    """
    General settings for the pipeline.
    
    Attributes:
        output_dir: Where to save results (default: "output")
        log_dir: Where to save logs (default: "logs")
        debug_mode: Enable detailed debugging output
        verbose: Show progress messages
        random_seed: For reproducibility (fixes random number generation)
    """
    output_dir: str = "output"
    log_dir: str = "logs"
    debug_mode: bool = False
    verbose: bool = True
    random_seed: int = 42


class ConfigLoader:
    """
    Configuration loader for the graph construction pipeline.
    
    Automatically locates config.yaml in the project root and loads all settings
    into typed dataclass objects for easy access.
    
    Path Resolution:
        This file: root/src/build_graph/graph/utils/config_loader.py
        Config file: root/config/config.yaml
        
        Uses __file__ to calculate relative path (works from any working directory)
    
    Usage:
        # Auto-detect config location
        config = ConfigLoader()
        
        # Or specify path explicitly
        config = ConfigLoader("path/to/config.yaml")
        
        # Access settings
        model = config.get_extraction_model()  # Returns appropriate model based on provider
        batch_size = config.extraction.optimized_batch_size
        create_edges = config.graph.create_cooccur_edges
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to config.yaml file. If None, auto-detects from
                        project structure by navigating up from this file's location.
        
        Raises:
            FileNotFoundError: If config.yaml cannot be found
        """
        if config_path is None:
            # Get absolute path to this file
            current_file = Path(__file__).resolve()
            
            # Navigate up to project root
            # From: root/src/build_graph/graph/utils/config_loader.py
            # To:   root/
            # Steps: utils -> graph -> build_graph -> src -> root
            project_root = current_file.parent.parent.parent.parent
            
            # Build path to config
            config_path = str(project_root / "config" / "config.yaml")
            
            if not Path(config_path).exists():
                raise FileNotFoundError(
                    f"Configuration file not found at: {config_path}\n"
                )
        
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        # Load raw YAML configuration
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.raw_config: Dict[str, Any] = yaml.safe_load(f)
        
        # Parse into typed dataclass objects
        self.api = self._load_api_config()
        self.extraction = self._load_extraction_config()
        self.graph = self._load_graph_config()
        self.general = self._load_general_config()
    
    def _load_api_config(self) -> APIConfig:
        """Load API configuration from YAML."""
        api_data = self.raw_config.get("api", {})
        provider = api_data.get("provider", "ollama")
        
        ollama_data = api_data.get("ollama", {})
        openai_data = api_data.get("openai", {})
        
        return APIConfig(
            provider=provider,
            ollama_api_key=ollama_data.get("api_key", ""),
            ollama_base_url=ollama_data.get("base_url", "http://localhost:11434/v1"),
            ollama_extraction_model=ollama_data.get("extraction_model", "llama3.1:8b-instruct-q4_K_M"),
            ollama_generation_model=ollama_data.get("generation_model", "llama3.1:8b-instruct-q4_K_M"),
            openai_api_key=openai_data.get("api_key", ""),
            openai_base_url=openai_data.get("base_url", "https://api.openai.com/v1"),
            openai_extraction_model=openai_data.get("extraction_model", "gpt-4o-mini"),
            openai_generation_model=openai_data.get("generation_model", "gpt-4o"),
            timeout=ollama_data.get("timeout", 260),
            max_retries=ollama_data.get("max_retries", 5),
        )
    
    def _load_extraction_config(self) -> ExtractionConfig:
        """Load extraction configuration from YAML."""
        data = self.raw_config.get("extraction", {})
        return ExtractionConfig(
            text_chunk_size=data.get("text_chunk_size", 4096),
            chunk_overlap=data.get("chunk_overlap", 150),
            remove_doc_spaces=data.get("remove_doc_spaces", True),
            batch_size=data.get("batch_size", 320),
            optimized_batching=data.get("optimized_batching", True),
            optimized_batch_size=data.get("optimized_batch_size", 5),
            max_workers=data.get("max_workers", 16),
            sleep_interval=data.get("sleep_interval", 0.1),
            batch_rest_frequency=data.get("batch_rest_frequency", 50),
            max_new_tokens=data.get("max_new_tokens", 1024),
            temperature=data.get("temperature", 0.1),
            normalize_concept_names=data.get("normalize_concept_names", True),
            filter_low_quality=data.get("filter_low_quality", True),
            min_concept_frequency=data.get("min_concept_frequency", 1),
            extraction_mode=data.get("extraction_mode", "passage_entity_document_concept"),
            language=data.get("language", "en"),
            include_abstraction_levels=data.get("include_abstraction_levels", True),
            include_hierarchical_relations=data.get("include_hierarchical_relations", True),
            record_usage=data.get("record_usage", True),
            save_intermediate_results=data.get("save_intermediate_results", True),
        )
    
    def _load_graph_config(self) -> GraphConfig:
        """Load graph configuration from YAML."""
        data = self.raw_config.get("graph", {})
        return GraphConfig(
            create_passage_nodes=data.get("create_passage_nodes", True),
            create_concept_nodes=data.get("create_concept_nodes", True),
            create_has_passage_edges=data.get("create_has_passage_edges", True),
            create_cooccur_edges=data.get("create_cooccur_edges", True),
            max_concepts_per_passage=data.get("max_concepts_per_passage", 500),
            cooccur_bidirectional=data.get("cooccur_bidirectional", True),
            enable_clustering=data.get("enable_clustering", False),
            clustering_method=data.get("clustering_method", "fast"),
            output_format=data.get("output_format", "graphml"),
            include_node_attributes=data.get("include_node_attributes", True),
            include_edge_attributes=data.get("include_edge_attributes", True),
        )
    
    def _load_general_config(self) -> GeneralConfig:
        """Load general configuration from YAML."""
        data = self.raw_config.get("general", {})
        return GeneralConfig(
            output_dir=data.get("output_dir", "output"),
            log_dir=data.get("log_dir", "logs"),
            debug_mode=data.get("debug_mode", False),
            verbose=data.get("verbose", True),
            random_seed=data.get("random_seed", 42),
        )
    
    # Convenience methods for getting provider-specific settings
    
    def get_extraction_model(self) -> str:
        """
        Get the extraction model name based on current provider.
        
        Returns:
            Model name string (e.g., "llama3.1:8b-instruct-q4_K_M" for Ollama,
                               or "gpt-4o-mini" for OpenAI)
        """
        if self.api.provider == "ollama":
            return self.api.ollama_extraction_model
        elif self.api.provider == "openai":
            return self.api.openai_extraction_model
        else:
            raise ValueError(f"Unknown API provider: {self.api.provider}")
    
    def get_generation_model(self) -> str:
        """Get the generation model (not used in graph construction)."""
        if self.api.provider == "ollama":
            return self.api.ollama_generation_model
        elif self.api.provider == "openai":
            return self.api.openai_generation_model
        else:
            raise ValueError(f"Unknown API provider: {self.api.provider}")
    
    def get_api_key(self) -> str:
        """
        Get the API key based on current provider.
        
        Returns:
            API key string (empty for Ollama, your key for OpenAI)
        """
        if self.api.provider == "ollama":
            return self.api.ollama_api_key  # Empty string
        elif self.api.provider == "openai":
            return self.api.openai_api_key
        else:
            raise ValueError(f"Unknown API provider: {self.api.provider}")
    
    def get_base_url(self) -> str:
        """
        Get the API base URL based on current provider.
        
        Returns:
            Base URL string (e.g., "http://localhost:11434/v1" for Ollama,
                            or "https://api.openai.com/v1" for OpenAI)
        """
        if self.api.provider == "ollama":
            return self.api.ollama_base_url
        elif self.api.provider == "openai":
            return self.api.openai_base_url
        else:
            raise ValueError(f"Unknown API provider: {self.api.provider}")