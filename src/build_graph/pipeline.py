#!/usr/bin/env python3
"""
Main entry point and orchestrator

What This File Does:
    Coordinates two major steps:
        Step 1: Concept Extraction (data_processor → concept_extractor → CSV files)
        Step 2: Graph Building (CSV files → graph_builder → .graphml file)
    
Command-Line Usage:
    
    # Run full pipeline (Steps 1 + 2)
    python pipeline.py --dataset hotpotqa --max_samples 100 --output_dir output/full
    
    # Run only Step 1 (extraction)
    python pipeline.py --dataset hotpotqa --max_samples 100 --output_dir output/step1 --step 1
    
    # Run only Step 2 (graph building, requires existing CSVs from Step 1)
    python pipeline.py --dataset hotpotqa --output_dir output/step1 --step 2
    
    # Skip steps if output files already exist (resume pipeline)
    python pipeline.py --dataset hotpotqa --max_samples 100 --skip_existing
    
    # Process all samples (no limit)
    python pipeline.py --dataset hotpotqa --output_dir output/full_dataset

Arguments:
    --dataset: Which dataset to use (only "hotpotqa")
    --max_samples: Limit to N samples (-1 = process all)
    --output_dir: Where to save all output files
    --step: Run only Step 1 or Step 2 (omit for full pipeline)
    --skip_existing: Don't re-run steps if outputs already exist

Typical Workflow:
    1. First run with small sample to test:
       python pipeline.py --dataset hotpotqa --max_samples 10 --output_dir output/test
    
    2. Check outputs:
       - output/test/extraction/concept_csv/*.csv (concepts extracted?)
       - output/test/graph/*.graphml (graph created?)
    
    3. Run full dataset:
       python pipeline.py --dataset hotpotqa --output_dir output/full
"""

import argparse
import logging
import sys
import json
from pathlib import Path
from datetime import datetime

# Add current directory to path (allows imports to work)
sys.path.insert(0, str(Path(__file__).parent))

from utils.config_loader import ConfigLoader
from utils.llm_client import LLMClient
from extraction import ConceptExtractor
from graph import GraphBuilder

import pandas as pd
import networkx as nx


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """
    Setup logging configuration for the pipeline.
    """
    handlers = [logging.StreamHandler()]  # Console output
    
    # Add file handler if log file specified
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


class GraphConstructionPipeline:
    
    def __init__(self, config: ConfigLoader, output_dir: str):
        """
        Initialize pipeline.
        
        Args:
            config: Configuration loader (contains all settings from config.yaml)
            output_dir: Base directory for all output files
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Track intermediate results
        self.concept_file = None  # concepts_hotpotqa_TIMESTAMP.jsonl
        self.concepts_csv = None  # concepts_TIMESTAMP.csv
        self.passages_csv = None  # passages_TIMESTAMP.csv
        self.graph_file = None    # knowledge_graph_TIMESTAMP.graphml
    
    def step1_concept_extraction(
        self,
        dataset_name: str,
        max_samples: int = -1,
        skip_if_exists: bool = False
    ) -> tuple:
        """
        Step 1: Extract concepts from HotpotQA dataset.
        
        Complete Workflow:
            1. Initialize LLM client (connects to Ollama or OpenAI)
            2. Create ConceptExtractor with config settings
            3. Load HotpotQA dataset → DataProcessor
            4. Chunk and deduplicate passages → DataProcessor
            5. Extract concepts via LLM → ConceptExtractor
            6. Save raw results to JSONL → concepts_*.jsonl
            7. Convert to CSV format → concepts_*.csv + passages_*.csv
            8. Aggregate token usage → token_usage_*.json
        
        Args:
            dataset_name: Must be "hotpotqa" (only supported dataset for thesis)
            max_samples: Limit to first N samples (-1 = process all)
            skip_if_exists: If True, use existing CSV files instead of re-running
        
        Returns:
            Tuple of (concepts_csv_path, passages_csv_path)
        
        Output Files:
            - concepts_hotpotqa_TIMESTAMP.jsonl (raw extraction, one passage per line)
            - concepts_TIMESTAMP.csv (all concepts with metadata)
            - passages_TIMESTAMP.csv (all passages with metadata)
            - token_usage_TIMESTAMP.json (API usage statistics)
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 1: CONCEPT EXTRACTION")
        self.logger.info("=" * 80)
        
        extraction_dir = self.output_dir / "extraction"
        
        # Check if CSV files already exist (skip if requested)
        if skip_if_exists:
            existing_concepts = list((extraction_dir / "concept_csv").glob("concepts_*.csv"))
            existing_passages = list((extraction_dir / "concept_csv").glob("passages_*.csv"))
            
            if existing_concepts and existing_passages:
                # Use most recent files
                self.concepts_csv = str(existing_concepts[-1])
                self.passages_csv = str(existing_passages[-1])
                
                self.logger.info("✓ Skipping extraction - using existing files:")
                self.logger.info(f"  Concepts: {self.concepts_csv}")
                self.logger.info(f"  Passages: {self.passages_csv}")
                return self.concepts_csv, self.passages_csv
        
        # Initialize LLM client for concept extraction
        self.logger.info("Initializing LLM client for extraction...")
        extraction_llm = LLMClient(
            api_key=self.config.get_api_key(),
            base_url=self.config.get_base_url(),
            model_name=self.config.get_extraction_model(),
            timeout=self.config.api.timeout,
            max_retries=self.config.api.max_retries
        )
        self.logger.info(f"✓ Connected to LLM: {self.config.get_extraction_model()}")
        
        # Create concept extractor
        extractor = ConceptExtractor(
            config=self.config,
            llm_client=extraction_llm,
            output_dir=str(extraction_dir)
        )
        
        # Data path (relative to pipeline.py location)
        # Assumes structure: root/src/build_graph/pipeline.py
        #                    root/data/hotpotqa.json
        data_path = "../../data"
        
        # Run extraction (main processing happens here)
        self.logger.info(f"Starting extraction: {dataset_name}, max_samples={max_samples}")
        self.concept_file = extractor.run_extraction(
            dataset_name=dataset_name,
            data_path=data_path,
            max_samples=max_samples
        )
        self.logger.info(f"✓ Extraction complete: {self.concept_file}")
        
        # Convert JSONL to CSV format
        self.logger.info("Converting to CSV format...")
        self.concepts_csv, self.passages_csv = extractor.create_csv_files(self.concept_file)
        self.logger.info(f"✓ CSV files created")
        
        # Aggregate token usage statistics
        if self.config.extraction.record_usage:
            self.logger.info("Aggregating token usage...")
            usage_file, usage_summary = extractor.aggregate_usage_stats(self.concept_file)
            
            total_tokens = int(usage_summary['totals']['total_tokens'])
            total_time = usage_summary['totals']['time']
            
            self.logger.info(f"✓ Token usage tracked")
            self.logger.info(f"  Total tokens: {total_tokens:,}")
            self.logger.info(f"  Total time: {total_time:.1f}s")
        
        # Summary
        self.logger.info("\n" + "=" * 80)
        self.logger.info("STEP 1 COMPLETED SUCCESSFULLY!")
        self.logger.info("=" * 80)
        self.logger.info("Output files:")
        self.logger.info(f"  Concepts CSV: {self.concepts_csv}")
        self.logger.info(f"  Passages CSV: {self.passages_csv}")
        self.logger.info("=" * 80)
        
        return self.concepts_csv, self.passages_csv
    
    def step2_graph_building(self, skip_if_exists: bool = False) -> str:
        """
        Step 2: Build knowledge graph from extracted concepts.
        
        Complete Workflow:
            1. Load concepts_*.csv and passages_*.csv
            2. Create passage nodes (one per passage)
            3. Create concept nodes (deduplicated)
            4. Create has_passage edges (concept → passage)
            5. Create co-occurrence edges (concept ↔ concept)
            6. Export to GraphML format (.graphml file)
            7. Generate statistics (.stats.json file)
        
        Args:
            skip_if_exists: If True, skip if .graphml file already exists
        
        Returns:
            Path to generated GraphML file
        
        Output Files:
            - knowledge_graph_TIMESTAMP.graphml (the graph!)
            - knowledge_graph_TIMESTAMP.stats.json (statistics)
        
        Requires:
            - self.concepts_csv and self.passages_csv must be set
            - Either run step1_concept_extraction() first, or load existing CSVs
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 2: GRAPH CONSTRUCTION")
        self.logger.info("=" * 80)
        
        # Verify CSV files are available
        if not self.concepts_csv or not self.passages_csv:
            raise ValueError(
                "Concepts and passages CSV files not available.\n"
                "Run step1_concept_extraction() first, or load existing CSVs."
            )
        
        # Create graph output directory
        graph_dir = self.output_dir / "graph"
        graph_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate output filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.graph_file = str(graph_dir / f"knowledge_graph_{timestamp}.graphml")
        
        # Check if graph already exists (skip if requested)
        if skip_if_exists and Path(self.graph_file).exists():
            self.logger.info(f"✓ Skipping graph building - using existing file:")
            self.logger.info(f"  {self.graph_file}")
            return self.graph_file
        
        # Create graph builder
        self.logger.info("Initializing graph builder...")
        builder = GraphBuilder(self.config)
        
        # Build graph (main processing happens here)
        self.logger.info("Building knowledge graph...")
        builder.build_graph(
            concepts_file=self.concepts_csv,
            passages_file=self.passages_csv
        )
        
        # Export to GraphML format
        self.logger.info("Exporting to GraphML format...")
        builder.export_to_graphml(self.graph_file)
        self.logger.info(f"✓ GraphML file created: {self.graph_file}")
        
        # Generate and save statistics
        self.logger.info("Generating graph statistics...")
        builder.print_statistics(self.graph_file)
        stats_file = Path(self.graph_file).with_suffix('.stats.json')
        self.logger.info(f"✓ Statistics saved: {stats_file}")
        
        # Display token usage from extraction phase
        self._display_token_usage()
        
        # Summary
        self.logger.info("\n" + "=" * 80)
        self.logger.info("STEP 2 COMPLETED SUCCESSFULLY!")
        self.logger.info("=" * 80)
        self.logger.info("Output files:")
        self.logger.info(f"  Knowledge graph: {self.graph_file}")
        self.logger.info(f"  Statistics: {stats_file}")
        self.logger.info("=" * 80)
        
        return self.graph_file
    
    def _display_token_usage(self):
        """
        Display token usage statistics from extraction phase.
        
        Reads the most recent token_usage_*.json file and displays summary.
        
        Shows:
            - Total prompt tokens (input to LLM)
            - Total completion tokens (output from LLM)
            - Total tokens (prompt + completion)
            - Total time (seconds)
            - Samples processed
        
        Why Important:
            - Track API costs (cloud APIs charge per token)
            - Estimate processing time for larger datasets
            - Optimize batch sizes and settings
        """
        try:
            # Find latest token usage file
            usage_dir = self.output_dir / "extraction" / "usage"
            if not usage_dir.exists():
                return
            
            usage_files = list(usage_dir.glob("token_usage_*.json"))
            if not usage_files:
                return
            
            # Get most recent file
            latest_usage = max(usage_files, key=lambda p: p.stat().st_mtime)
            
            # Load usage data
            with open(latest_usage, 'r', encoding='utf-8') as f:
                usage_data = json.load(f)
            
            totals = usage_data.get('totals', {})
            
            # Display formatted summary
            self.logger.info("\n" + "=" * 80)
            self.logger.info("TOKEN USAGE SUMMARY")
            self.logger.info("=" * 80)
            self.logger.info(f"Total prompt tokens:     {totals.get('prompt_tokens', 0):,}")
            self.logger.info(f"Total completion tokens: {totals.get('completion_tokens', 0):,}")
            self.logger.info(f"Total tokens:            {totals.get('total_tokens', 0):,}")
            self.logger.info(f"Total time:              {totals.get('time', 0):.2f}s")
            self.logger.info(f"Samples processed:       {usage_data.get('samples', 0)}")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.warning(f"Could not display token usage: {e}")
    
    def run_full_pipeline(
        self,
        dataset_name: str,
        max_samples: int = -1,
        skip_existing: bool = False
    ):
        """
        Run complete graph construction pipeline (Steps 1 + 2).
        
        This is the main method for running the entire pipeline from start to finish.
        
        Complete Workflow:
            1. Load HotpotQA dataset
            2. Extract concepts via LLM
            3. Create CSV files
            4. Build knowledge graph
            5. Export to GraphML
            6. Generate statistics
        
        Args:
            dataset_name: Must be "hotpotqa"
            max_samples: Limit to N samples (-1 = all)
            skip_existing: Skip steps if outputs already exist
        """
        self.logger.info("=" * 80)
        self.logger.info("GRAPH CONSTRUCTION PIPELINE")
        self.logger.info("=" * 80)
        self.logger.info(f"Dataset: {dataset_name}")
        self.logger.info(f"Samples: {max_samples if max_samples > 0 else 'all'}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Skip existing: {skip_existing}")
        self.logger.info("=" * 80)
        
        try:
            # Step 1: Concept Extraction
            self.logger.info("\nStarting Step 1: Concept Extraction...")
            self.step1_concept_extraction(
                dataset_name=dataset_name,
                max_samples=max_samples,
                skip_if_exists=skip_existing
            )
            
            # Step 2: Graph Building
            self.logger.info("\nStarting Step 2: Graph Building...")
            self.step2_graph_building(skip_if_exists=skip_existing)
            
            # Print final summary
            self.logger.info("\n" + "=" * 80)
            self.logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY! 🎉")
            self.logger.info("=" * 80)
            
            self.logger.info("\nGenerated Files:")
            self.logger.info(f"  📄 Concepts CSV: {self.concepts_csv}")
            self.logger.info(f"  📄 Passages CSV: {self.passages_csv}")
            self.logger.info(f"  🗺️  Knowledge Graph: {self.graph_file}")
            
            self.logger.info("\nNext Steps:")
            self.logger.info("  1. Verify graph quality:")
            self.logger.info(f"     - Check {Path(self.graph_file).with_suffix('.stats.json')}")
            self.logger.info("     - Ensure nodes > 0, edges > 0")
            self.logger.info("  2. Use .graphml file for downstream reasoning experiments")
            self.logger.info("  3. Implement your contributions:")
            self.logger.info("     - Entropy-Based Personalized PageRank")
            self.logger.info("     - Vector-Guided Beam Search")
            self.logger.info("=" * 80)
        
        except Exception as e:
            self.logger.error("\n" + "=" * 80)
            self.logger.error("❌ PIPELINE FAILED ❌")
            self.logger.error("=" * 80)
            self.logger.error(f"Error: {e}")
            
            import traceback
            self.logger.error("\nFull traceback:")
            traceback.print_exc()
            
            self.logger.error("\nTroubleshooting:")
            self.logger.error("  1. Check log file for detailed error messages")
            self.logger.error("  2. Verify Ollama is running: ollama list")
            self.logger.error("  3. Verify config.yaml settings are correct")
            self.logger.error("  4. Check HotpotQA data exists at ../../data/hotpotqa.json")
            self.logger.error("=" * 80)
            
            raise


def main():
    """
    Main entry point for command-line execution.
    
    Parses arguments, loads configuration, runs pipeline.
    
    Returns:
        0 on success, 1 on failure
    """
    parser = argparse.ArgumentParser(
        description='Graph Construction Pipeline: Extraction → Graph Building',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            # Run full pipeline on 10 samples
            python pipeline.py --dataset hotpotqa --max_samples 10 --output_dir output/test
            
            # Run full pipeline on all samples
            python pipeline.py --dataset hotpotqa --output_dir output/full
            
            # Run only extraction (Step 1)
            python pipeline.py --dataset hotpotqa --max_samples 100 --step 1
            
            # Run only graph building (Step 2) using existing CSVs
            python pipeline.py --dataset hotpotqa --step 2
            
            # Resume pipeline (skip completed steps)
            python pipeline.py --dataset hotpotqa --max_samples 100 --skip_existing
        """
    )
    
    # Configuration
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config.yaml (auto-detects if not provided)'
    )
    
    # Dataset settings
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['hotpotqa'],
        help='Dataset name (only hotpotqa supported for this thesis)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=-1,
        help='Maximum samples for extraction (-1 = process all samples)'
    )
    
    # Output settings
    parser.add_argument(
        '--output_dir',
        type=str,
        default='output/pipeline',
        help='Base output directory for all results'
    )
    parser.add_argument(
        '--log_file',
        type=str,
        default=None,
        help='Log file path (default: output_dir/pipeline.log)'
    )
    
    # Pipeline control
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='Skip steps if output files already exist (useful for resuming)'
    )
    parser.add_argument(
        '--step',
        type=int,
        choices=[1, 2],
        default=None,
        help='Run only specific step (1=extraction, 2=graph building)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    if args.log_file is None:
        args.log_file = str(Path(args.output_dir) / "pipeline.log")
    
    setup_logging(log_level="INFO", log_file=args.log_file)
    
    # Load configuration
    logger = logging.getLogger(__name__)
    logger.info("Loading configuration...")
    config = ConfigLoader(args.config)
    logger.info(f"✓ Configuration loaded")
    
    # Create pipeline
    pipeline = GraphConstructionPipeline(config=config, output_dir=args.output_dir)
    
    try:
        if args.step is None:
            # Run full pipeline (Steps 1 + 2)
            logger.info("Running full pipeline (Steps 1 and 2)...")
            pipeline.run_full_pipeline(
                dataset_name=args.dataset,
                max_samples=args.max_samples,
                skip_existing=args.skip_existing
            )
        else:
            # Run specific step only
            if args.step == 1:
                logger.info("Running Step 1 only (Concept Extraction)...")
                pipeline.step1_concept_extraction(
                    dataset_name=args.dataset,
                    max_samples=args.max_samples,
                    skip_if_exists=args.skip_existing
                )
            elif args.step == 2:
                logger.info("Running Step 2 only (Graph Building)...")
                
                # Need to load existing CSV files from Step 1
                csv_dir = Path(args.output_dir) / "extraction" / "concept_csv"
                concepts_files = list(csv_dir.glob("concepts_*.csv"))
                passages_files = list(csv_dir.glob("passages_*.csv"))
                
                if not concepts_files or not passages_files:
                    logger.error("❌ No existing CSV files found!")
                    logger.error(f"   Searched in: {csv_dir}")
                    logger.error("   Run Step 1 first:")
                    logger.error(f"   python pipeline.py --dataset {args.dataset} --step 1")
                    return 1
                
                # Use most recent CSV files
                pipeline.concepts_csv = str(concepts_files[-1])
                pipeline.passages_csv = str(passages_files[-1])
                logger.info(f"Using existing CSV files:")
                logger.info(f"  Concepts: {pipeline.concepts_csv}")
                logger.info(f"  Passages: {pipeline.passages_csv}")
                
                pipeline.step2_graph_building(skip_if_exists=args.skip_existing)
        
        logger.info("\n✓ Execution completed successfully!")
        return 0
    
    except Exception as e:
        logger.error(f"\n❌ Pipeline execution failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())