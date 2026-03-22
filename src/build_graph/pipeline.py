#!/usr/bin/env python3
"""
TERAG Graph Construction Pipeline (Modified for Thesis)
Scope: Concept Extraction -> Graph Building ONLY

Original retrieval/evaluation components removed.
This pipeline produces .graphml files for downstream reasoning experiments.
"""

import argparse
import logging
import sys
import json
from pathlib import Path
from datetime import datetime

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from graph.utils.config_loader import ConfigLoader
from graph.utils.llm_client import LLMClient
from graph.extraction import ConceptExtractor
from graph.graph import GraphBuilder

import pandas as pd
import networkx as nx


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Setup logging configuration."""
    handlers = [logging.StreamHandler()]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


class GraphConstructionPipeline:
    """
    Graph construction pipeline for thesis project.
    Handles extraction and graph building ONLY.
    """
    
    def __init__(self, config: ConfigLoader, output_dir: str):
        """
        Initialize pipeline.
        
        Args:
            config: Configuration loader
            output_dir: Base output directory
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Track intermediate results
        self.concept_file = None
        self.concepts_csv = None
        self.passages_csv = None
        self.graph_file = None
    
    def step1_concept_extraction(
        self,
        dataset_name: str,
        max_samples: int = -1,
        skip_if_exists: bool = False
    ) -> tuple:
        """
        Step 1: Extract concepts from benchmark dataset.
        
        Args:
            dataset_name: Name of dataset (hotpotqa)
            max_samples: Maximum samples to process (-1 = all)
            skip_if_exists: Skip if output files already exist
            
        Returns:
            Tuple of (concepts_csv_path, passages_csv_path)
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 1: Concept Extraction")
        self.logger.info("=" * 80)
        
        extraction_dir = self.output_dir / "extraction"
        
        # Check if already exists
        if skip_if_exists:
            existing_concepts = list((extraction_dir / "concept_csv").glob("concepts_*.csv"))
            existing_passages = list((extraction_dir / "concept_csv").glob("passages_*.csv"))
            
            if existing_concepts and existing_passages:
                self.concepts_csv = str(existing_concepts[-1])
                self.passages_csv = str(existing_passages[-1])
                self.logger.info(f"Skipping extraction - using existing files:")
                self.logger.info(f"  Concepts: {self.concepts_csv}")
                self.logger.info(f"  Passages: {self.passages_csv}")
                return self.concepts_csv, self.passages_csv
        
        # Create LLM client for extraction
        self.logger.info("Initializing LLM client for extraction...")
        extraction_llm = LLMClient(
            api_key=self.config.get_api_key(),
            base_url=self.config.get_base_url(),
            model_name=self.config.get_extraction_model(),
            timeout=self.config.api.timeout,
            max_retries=self.config.api.max_retries
        )
        
        # Create concept extractor
        extractor = ConceptExtractor(
            config=self.config,
            llm_client=extraction_llm,
            output_dir=str(extraction_dir)
        )
        
        # Get data path
        data_path = "../../data"
        
        # Run extraction
        self.concept_file = extractor.run_extraction(
            dataset_name=dataset_name,
            data_path=data_path,
            max_samples=max_samples
        )
        
        # Create CSV files
        self.logger.info("Creating CSV files...")
        self.concepts_csv, self.passages_csv = extractor.create_csv_files(self.concept_file)
        
        # Aggregate usage statistics
        if self.config.extraction.record_usage:
            self.logger.info("Aggregating token usage...")
            usage_file, usage_summary = extractor.aggregate_usage_stats(self.concept_file)
            self.logger.info(f"Total tokens used: {int(usage_summary['totals']['total_tokens'])}")
        
        self.logger.info("Step 1 completed successfully!")
        self.logger.info(f"Concepts CSV: {self.concepts_csv}")
        self.logger.info(f"Passages CSV: {self.passages_csv}")
        
        return self.concepts_csv, self.passages_csv
    
    def step2_graph_building(self, skip_if_exists: bool = False) -> str:
        """
        Step 2: Build knowledge graph from extracted concepts.
        
        Args:
            skip_if_exists: Skip if graph file already exists
            
        Returns:
            Path to generated GraphML file
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 2: Graph Construction")
        self.logger.info("=" * 80)
        
        if not self.concepts_csv or not self.passages_csv:
            raise ValueError("Concepts and passages CSV files not available. Run step1 first.")
        
        graph_dir = self.output_dir / "graph"
        graph_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.graph_file = str(graph_dir / f"knowledge_graph_{timestamp}.graphml")
        
        # Check if already exists
        if skip_if_exists and Path(self.graph_file).exists():
            self.logger.info(f"Skipping graph building - using existing file: {self.graph_file}")
            return self.graph_file
        
        # Create graph builder
        builder = GraphBuilder(self.config)
        
        # Build graph
        builder.build_graph(
            concepts_file=self.concepts_csv,
            passages_file=self.passages_csv
        )
        
        # Export to GraphML
        builder.export_to_graphml(self.graph_file)
        
        # Print and save statistics
        builder.print_statistics(self.graph_file)
        
        # Display token usage statistics from extraction phase
        self._display_token_usage()
        
        self.logger.info("Step 2 completed successfully!")
        self.logger.info(f"Graph file: {self.graph_file}")
        self.logger.info(f"Statistics: {Path(self.graph_file).with_suffix('.stats.json')}")
        
        return self.graph_file
    
    def _display_token_usage(self):
        """Display token usage statistics from extraction phase."""
        try:
            # Find the latest usage file
            usage_dir = self.output_dir / "extraction" / "usage"
            if not usage_dir.exists():
                return
            
            usage_files = list(usage_dir.glob("token_usage_*.json"))
            if not usage_files:
                return
            
            latest_usage = max(usage_files, key=lambda p: p.stat().st_mtime)
            
            with open(latest_usage, 'r', encoding='utf-8') as f:
                usage_data = json.load(f)
            
            totals = usage_data.get('totals', {})
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("TOKEN USAGE SUMMARY")
            self.logger.info("=" * 80)
            self.logger.info(f"Total prompt tokens:     {totals.get('prompt_tokens', 0):,}")
            self.logger.info(f"Total completion tokens: {totals.get('completion_tokens', 0):,}")
            self.logger.info(f"Total tokens:            {totals.get('total_tokens', 0):,}")
            self.logger.info(f"Total time:              {totals.get('time', 0):.2f}s")
            self.logger.info(f"Samples processed:       {totals.get('samples', 0)}")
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
        Run complete graph construction pipeline (Steps 1-2).
        
        Args:
            dataset_name: Dataset to process
            max_samples: Maximum samples for extraction (-1 = all)
            skip_existing: Skip steps if outputs exist
        """
        self.logger.info("=" * 80)
        self.logger.info("GRAPH CONSTRUCTION PIPELINE")
        self.logger.info("=" * 80)
        self.logger.info(f"Dataset: {dataset_name}")
        self.logger.info(f"Samples: {max_samples if max_samples > 0 else 'all'}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info("=" * 80)
        
        try:
            # Step 1: Concept Extraction
            self.step1_concept_extraction(
                dataset_name=dataset_name,
                max_samples=max_samples,
                skip_if_exists=skip_existing
            )
            
            # Step 2: Graph Building
            self.step2_graph_building(skip_if_exists=skip_existing)
            
            # Print final summary
            self.logger.info("\n" + "=" * 80)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            self.logger.info("=" * 80)
            self.logger.info("\nGenerated Files:")
            self.logger.info(f"  Concepts CSV: {self.concepts_csv}")
            self.logger.info(f"  Passages CSV: {self.passages_csv}")
            self.logger.info(f"  Knowledge Graph: {self.graph_file}")
            self.logger.info("\nNext Steps:")
            self.logger.info("  - Use .graphml file for downstream reasoning experiments")
            self.logger.info("  - Implement Entropy-Based PPR (your contribution)")
            self.logger.info("  - Implement Vector-Guided Beam Search (your contribution)")
            self.logger.info("=" * 80)
        
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    parser = argparse.ArgumentParser(
        description='Graph Construction Pipeline: Extraction -> Graph Building'
    )
    
    # Configuration
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file'
    )
    
    # Dataset settings
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['hotpotqa'],
        help='Dataset name (only hotpotqa supported)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=-1,
        help='Maximum samples for concept extraction (-1 = all)'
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
        help='Skip steps if output files already exist'
    )
    parser.add_argument(
        '--step',
        type=int,
        choices=[1, 2],
        default=None,
        help='Run only specific step (1=extraction, 2=graph)'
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
    
    # Create pipeline
    pipeline = GraphConstructionPipeline(config=config, output_dir=args.output_dir)
    
    try:
        if args.step is None:
            # Run full pipeline (Steps 1-2)
            pipeline.run_full_pipeline(
                dataset_name=args.dataset,
                max_samples=args.max_samples,
                skip_existing=args.skip_existing
            )
        else:
            # Run specific step
            if args.step == 1:
                pipeline.step1_concept_extraction(
                    dataset_name=args.dataset,
                    max_samples=args.max_samples,
                    skip_if_exists=args.skip_existing
                )
            elif args.step == 2:
                # Need to load existing CSV files
                csv_dir = Path(args.output_dir) / "extraction" / "concept_csv"
                concepts_files = list(csv_dir.glob("concepts_*.csv"))
                passages_files = list(csv_dir.glob("passages_*.csv"))
                
                if not concepts_files or not passages_files:
                    logger.error("No existing CSV files found. Run step 1 first.")
                    return 1
                
                pipeline.concepts_csv = str(concepts_files[-1])
                pipeline.passages_csv = str(passages_files[-1])
                pipeline.step2_graph_building(skip_if_exists=args.skip_existing)
        
        return 0
    
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())