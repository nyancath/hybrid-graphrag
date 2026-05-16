"""
What This File Does:
    1. Load concepts and passages from CSV files (from Step 1)
    2. Create passage nodes (text segments from HotpotQA)
    3. Create concept nodes (extracted entities and concepts)
    4. Create has_passage edges (concept → passage)
    5. Create co-occurrence edges (concept ↔ concept)
    6. Export to GraphML format (.graphml file)
    7. Generate statistics (node/edge counts, connectivity)

Key Concepts:
    
    Graph Structure:
        Nodes (vertices): Things in the graph
        Edges (links): Relationships between nodes
        Directed: Edges have direction (A → B is different from B → A)
    
    Passage Node:
        - Represents a text segment from HotpotQA
        - Type: "passage"
        - Contains: Full text, title, source metadata, word count
        - Example: passage_0 = "Manuel Machado plays for Baltimore Orioles..."
        - Purpose: Store original text for retrieval
    
    Concept Node:
        - Represents an extracted entity or concept
        - Type: "entity" (specific) or "document" (abstract)
        - Contains: Concept name, occurrence count, source passages
        - Examples:
          * entity_123 = "baltimore orioles" (named entity)
          * document_456 = "professional baseball" (document concept)
        - Purpose: Connect related passages through shared concepts
    
    has_passage Edge:
        - Direction: concept → passage
        - Meaning: "This concept was extracted from this passage"
        - Relation type: "has_passage"
        - Example: concept_"baltimore orioles" → passage_0
        - Count: Usually 1 edge per concept (to its source passage)
    
    co_occur Edge:
        - Direction: concept ↔ concept (bidirectional)
        - Meaning: "These concepts appear in the same passage"
        - Relation type: "co_occur"
        - Example: 
          * "baltimore orioles" ↔ "mlb" (both in same passage)
          * "baltimore orioles" ↔ "professional baseball"
        - Count: Can be many (N concepts → N*(N-1)/2 edges)
        - Purpose: Multi-hop reasoning (connect related concepts)
    
    Graph Example:
        Input Passage:
            "Manuel Machado plays for Baltimore Orioles in MLB."
        
        Extracted Concepts:
            Entities: "manuel machado", "baltimore orioles", "mlb"
            Documents: "professional baseball", "sports organization"
        
        Graph Structure:
            Nodes:
                passage_0 (type=passage, text="Manuel Machado plays...")
                entity_1 (type=entity, name="manuel machado")
                entity_2 (type=entity, name="baltimore orioles")
                entity_3 (type=entity, name="mlb")
                document_4 (type=document, name="professional baseball")
                document_5 (type=document, name="sports organization")
            
            Edges:
                has_passage edges:
                    entity_1 → passage_0
                    entity_2 → passage_0
                    entity_3 → passage_0
                    document_4 → passage_0
                    document_5 → passage_0
                
                co_occur edges (all concepts in passage co-occur), meaning this edge bidirectional between concepts:
                    entity_1 ↔ entity_2
                    entity_1 ↔ entity_3
                    entity_1 ↔ document_4
                    entity_2 ↔ entity_3
                    entity_2 ↔ document_4
                    ... (every pair of concepts)
    
    GraphML Format:
        - XML-based graph format
        - Supported by: NetworkX, Neo4j, Gephi, Cytoscape
        - Contains: Nodes with attributes, edges with attributes
        - Human-readable (can open in text editor)
        - Example:
          ```xml
          <graphml>
            <graph edgedefault="directed">
              <node id="passage_0">
                <data key="type">passage</data>
                <data key="text">Manuel Machado plays...</data>
              </node>
              <node id="entity_1">
                <data key="type">entity</data>
                <data key="id">manuel machado</data>
              </node>
              <edge source="entity_1" target="passage_0">
                <data key="relation">has_passage</data>
              </edge>
            </graph>
          </graphml>
          ```
"""

import json
import logging
import pandas as pd
import networkx as nx
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from tqdm import tqdm
from typing import Dict, Any, Optional

from utils.config_loader import ConfigLoader


logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds knowledge graph from extracted concepts (Step 2).
    """
    
    def __init__(self, config: ConfigLoader):
        """
        Initialize graph builder.
        
        Args:
            config: Configuration loader (settings from config.yaml)
        
        Initializes:
            - Empty directed graph (NetworkX DiGraph)
            - Placeholders for CSV data (loaded later)
            - Node counter for tracking progress
        """
        self.config = config
        self.graph = nx.DiGraph()  # Directed graph (edges have direction)
        self.concepts_df = None  # Will hold concepts CSV data
        self.passages_df = None  # Will hold passages CSV data
        self.node_counter = 0  # Track progress (not used for IDs)
    
    def load_data(self, concepts_file: str, passages_file: str):
        """
        Load concept and passage data from CSV files.
        """
        logger.info("Loading CSV data for graph construction...")
        
        # Load concepts from CSV
        self.concepts_df = pd.read_csv(concepts_file)
        logger.info(f"✓ Loaded {len(self.concepts_df)} concepts from {concepts_file}")
        
        # Load passages from CSV
        self.passages_df = pd.read_csv(passages_file)
        logger.info(f"✓ Loaded {len(self.passages_df)} passages from {passages_file}")
        
        # Fill missing values with empty strings
        # (prevents NaN errors when accessing attributes)
        self.concepts_df = self.concepts_df.fillna("")
        self.passages_df = self.passages_df.fillna("")
        
        logger.info("Data loading complete")
    
    def create_passage_nodes(self):
        """
        Create passage nodes in the graph.
        
        Passage Node Attributes:
            - type: "passage" (identifies node type)
            - id: Passage text (used by some graph tools)
            - passage_id: Unique ID (e.g., "passage_0")
            - text: Full passage text
            - title: Passage title (e.g., "Baltimore Orioles")
            - source_doc: Source dataset (e.g., "hotpotqa")
            - chunk_id: Original chunk ID from extraction
            - word_count: Number of words in passage
            - file_id: Same as passage_id (for compatibility)
        """
        if not self.config.graph.create_passage_nodes:
            logger.info("Skipping passage node creation (disabled in config)")
            return
        
        logger.info("Creating passage nodes...")
        
        # Iterate through each passage in CSV
        for _, passage in tqdm(self.passages_df.iterrows(), 
                              total=len(self.passages_df), 
                              desc="Creating passage nodes"):
            
            passage_id = str(passage['passage_id'])
            
            # Add node to graph with all attributes
            self.graph.add_node(
                passage_id,  # Node ID
                type="passage",
                id=passage['text'],  # Some tools use 'id' as label
                passage_id=passage_id,
                title=passage.get('title', ''),
                text=passage['text'],
                source_doc=passage['source_doc'],
                chunk_id=passage['chunk_id'],
                word_count=passage.get('word_count', 0),
                file_id=passage_id  # Duplicate of passage_id for compatibility
            )
        
        logger.info(f"✓ Created {len(self.passages_df)} passage nodes")
    
    def create_concept_nodes(self):
        """
        Create concept nodes in the graph.
        
        Concept Node Attributes:
            - type: "entity" or "document"
            - id: Concept name (e.g., "baltimore orioles")
            - source_passages: List of passage IDs where concept appears
            - source_docs: List of source datasets
            - occurrence_count: How many times concept appears
            - file_id: Comma-separated passage IDs (for compatibility)
        
        Deduplication:
            Same concept in multiple passages → One node
            Example:
                "baltimore orioles" in passage_0
                "baltimore orioles" in passage_5
                → Only ONE node: entity_123
                → source_passages: [passage_0, passage_5]
        """
        if not self.config.graph.create_concept_nodes:
            logger.info("Skipping concept node creation (disabled in config)")
            return
        
        logger.info("Creating concept nodes...")
        
        # Get unique concepts (same name+type = same concept)
        # Drop duplicates to avoid creating multiple nodes for same concept
        unique_concepts = self.concepts_df.drop_duplicates(subset=['name', 'type'])
        logger.info(f"Found {len(unique_concepts)} unique concepts (after deduplication)")
        
        # Pre-group concepts for efficient lookup
        # Groups all rows with same (name, type) together
        concept_groups = self.concepts_df.groupby(['name', 'type'])
        
        # Create one node per unique concept
        for _, concept in tqdm(unique_concepts.iterrows(), 
                              total=len(unique_concepts),
                              desc="Creating concept nodes"):
            
            # Generate node ID: type_conceptID (e.g., "entity_123")
            node_id = f"{concept['type']}_{concept['concept_id']}"
            
            # Get all occurrences of this concept (across all passages)
            same_concepts = concept_groups.get_group((concept['name'], concept['type']))
            
            # Collect all passages where this concept appears
            source_passages = same_concepts['passage_id'].unique().tolist()
            source_docs = same_concepts['source_doc'].unique().tolist()
            
            # Create file_id (comma-separated passage IDs, limited to 100)
            file_id = ','.join([str(pid) for pid in source_passages[:100]])
            
            # Build node attributes
            node_attrs = {
                'type': concept['type'],  # "entity" or "document"
                'id': concept['name'],  # Concept name
                'source_passages': source_passages[:100],  # Limit to prevent huge lists
                'source_docs': list(set(source_docs))[:50],  # Unique sources
                'occurrence_count': len(same_concepts),  # How many times it appears
                'file_id': file_id
            }
            
            # Add node to graph
            self.graph.add_node(node_id, **node_attrs)
        
        logger.info(f"✓ Created {len(unique_concepts)} concept nodes")
    
    def create_has_passage_edges(self):
        """
        Create has_passage edges from concepts to their source passages.
        
        Edge Properties:
            - Direction: concept → passage (concept points to passage)
            - Relation: "has_passage"
            - Meaning: "This concept was extracted from this passage"
        
        For Each Concept:
            Creates one edge to each passage it appears in
        
        
        Example:
            Concept "baltimore orioles" appears in passage_0
            → Edge: entity_123 → passage_0 (relation="has_passage")
        
        Count:
            Usually ≈ number of concepts (one edge per concept)
            Can be more if concept appears in multiple passages
        """
        if not self.config.graph.create_has_passage_edges:
            logger.info("Skipping has_passage edge creation (disabled in config)")
            return
        
        logger.info("Creating has_passage edges (concept → passage)...")
        
        edge_count = 0
        
        # Iterate through every concept-passage pair
        for _, concept in tqdm(self.concepts_df.iterrows(), 
                              total=len(self.concepts_df),
                              desc="Creating has_passage edges"):
            
            # Build node IDs
            concept_node_id = f"{concept['type']}_{concept['concept_id']}"
            passage_node_id = str(concept['passage_id'])
            
            # Verify both nodes exist in graph
            if self.graph.has_node(concept_node_id) and self.graph.has_node(passage_node_id):
                # Create directed edge: concept → passage
                self.graph.add_edge(
                    concept_node_id,  # Source
                    passage_node_id,  # Target
                    relation="has_passage"  # Edge type
                )
                edge_count += 1
        
        logger.info(f"✓ Created {edge_count} has_passage edges")
    
    def create_cooccurrence_edges(self):
        """
        Create co-occurrence edges between concepts in the same passage.
        
        Co-occurrence:
            Two concepts "co-occur" if they appear in the same passage
            Used for multi-hop reasoning (connect related concepts)
        
        Edge Properties:
            - Direction: Bidirectional (concept1 ↔ concept2)
            - Relation: "co_occur"
            - Passage_id: Which passage they co-occur in
            - Meaning: "These concepts appear together"
        
        Edge Creation:
            For each passage:
                Get all concepts in that passage
                Create edge between every pair of concepts
            
            Example:
                Passage has concepts: [A, B, C]
                Creates edges: A↔B, A↔C, B↔C (6 edges if bidirectional)
        
        Bidirectional:
            config.graph.cooccur_bidirectional = true (default)
            → Creates A→B AND B→A
            
            Why: Some algorithms need both directions
        
        Can be disabled in config.yaml:
            graph:
              create_cooccur_edges: false
              cooccur_bidirectional: true/false
              max_concepts_per_passage: 500
        
        Example:
            Passage_0 contains:
                - "baltimore orioles"
                - "mlb"
                - "professional baseball"
            
            Creates edges:
                entity_123 ↔ entity_456 (baltimore orioles ↔ mlb)
                entity_123 ↔ document_789 (baltimore orioles ↔ professional baseball)
                entity_456 ↔ document_789 (mlb ↔ professional baseball)
            
            Total: 6 edges (3 pairs × 2 directions)
        
        Count:
            Can be VERY large!
            100 concepts per passage → ~10,000 edges per passage
            Limited by max_concepts_per_passage (default: 500)
        """
        if not self.config.graph.create_cooccur_edges:
            logger.info("Skipping co-occurrence edge creation (disabled in config)")
            return
        
        logger.info("Creating co-occurrence edges (concept ↔ concept)...")
        
        # Expand passage_ids (handle comma-separated values from merged concepts)
        expanded_concepts = []
        for _, row in self.concepts_df.iterrows():
            passage_ids = str(row['passage_id']).split(',')
            for passage_id in passage_ids:
                passage_id = passage_id.strip()
                if passage_id:
                    row_copy = row.copy()
                    row_copy['passage_id'] = passage_id
                    expanded_concepts.append(row_copy)
        
        expanded_df = pd.DataFrame(expanded_concepts)
        logger.info(f"Expanded passage IDs: {len(self.concepts_df)} → {len(expanded_df)} concept-passage relations")
        
        # Group concepts by passage
        passage_groups = expanded_df.groupby('passage_id')
        
        cooccur_edge_count = 0
        max_concepts = self.config.graph.max_concepts_per_passage
        bidirectional = self.config.graph.cooccur_bidirectional
        
        logger.info(f"Settings: max_concepts_per_passage={max_concepts}, bidirectional={bidirectional}")
        
        # For each passage, create edges between all concept pairs
        for passage_id, group in tqdm(passage_groups, desc="Creating co-occurrence edges"):
            
            # Get unique concepts in this passage
            unique_concepts_in_passage = group.drop_duplicates(subset=['name', 'type'])
            
            # Build list of (node_id, name) tuples
            concepts_list = [
                (f"{row['type']}_{row['concept_id']}", row['name'])
                for _, row in unique_concepts_in_passage.iterrows()
            ]
            
            # Limit to prevent explosion (100 concepts → 5,000 edges!)
            if len(concepts_list) > max_concepts:
                concepts_list = concepts_list[:max_concepts]
                logger.debug(f"Passage {passage_id}: Limited to {max_concepts} concepts")
            
            # Create edges between all pairs
            for i in range(len(concepts_list)):
                for j in range(i + 1, len(concepts_list)):
                    node1, name1 = concepts_list[i]
                    node2, name2 = concepts_list[j]
                    
                    # Check nodes exist and edge doesn't already exist
                    if (self.graph.has_node(node1) and 
                        self.graph.has_node(node2) and
                        not self.graph.has_edge(node1, node2) and
                        not self.graph.has_edge(node2, node1)):
                        
                        # Create edge: node1 → node2
                        self.graph.add_edge(
                            node1, node2,
                            relation="co_occur",
                            passage_id=passage_id
                        )
                        cooccur_edge_count += 1
                        
                        # Create reverse edge if bidirectional: node2 → node1
                        if bidirectional:
                            self.graph.add_edge(
                                node2, node1,
                                relation="co_occur",
                                passage_id=passage_id
                            )
                            cooccur_edge_count += 1
        
        logger.info(f"✓ Created {cooccur_edge_count} co-occurrence edges")
    
    def build_graph(self, concepts_file: str, passages_file: str):
        """
        Build complete knowledge graph (main entry point).
        
        Complete Workflow:
            1. Load CSV data
            2. Create all nodes (passages + concepts)
            3. Create all edges (has_passage + co_occur)
        
        Args:
            concepts_file: Path to concepts_*.csv from Step 1
            passages_file: Path to passages_*.csv from Step 1
        
        Result:
            self.graph contains the complete knowledge graph
        """
        logger.info("=" * 80)
        logger.info("Building knowledge graph (Step 2)...")
        logger.info("=" * 80)
        
        # Step 1: Load data from CSV files
        self.load_data(concepts_file, passages_file)
        
        # Step 2: Create all nodes
        self.create_passage_nodes()
        self.create_concept_nodes()
        
        # Step 3: Create all edges
        self.create_has_passage_edges()
        self.create_cooccurrence_edges()
        
        # Summary
        logger.info(f"\n✓ Graph construction complete!")
        logger.info(f"  Total nodes: {self.graph.number_of_nodes()}")
        logger.info(f"  Total edges: {self.graph.number_of_edges()}")
        logger.info("=" * 80)
    
    def export_to_graphml(self, output_file: str):
        """
        Export graph to GraphML format.
        
        GraphML Format:
            - XML-based graph format
            - Stores nodes, edges, and all attributes
            - Supported by: NetworkX, Neo4j, Gephi, Cytoscape
            - Human-readable (can view in text editor)
        """
        logger.info(f"Exporting graph to GraphML: {output_file}")
        
        # Create GraphML root element
        root = ET.Element("graphml")
        root.set("xmlns", "http://graphml.graphdrawing.org/xmlns")
        root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
        root.set("xsi:schemaLocation", 
                "http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd")
        
        # Define attribute keys (schema for node/edge attributes)
        keys = [
            # Node attributes
            ("type", "node", "type", "string"),
            ("id", "node", "id", "string"),
            ("file_id", "node", "file_id", "string"),
            ("text", "node", "text", "string"),
            ("title", "node", "title", "string"),
            ("source_doc", "node", "source_doc", "string"),
            ("occurrence_count", "node", "occurrence_count", "int"),
            ("chunk_id", "node", "chunk_id", "string"),
            ("word_count", "node", "word_count", "int"),
            ("source_passages", "node", "source_passages", "string"),
            ("source_docs", "node", "source_docs", "string"),
            # Edge attributes
            ("relation", "edge", "relation", "string"),
            ("passage_id", "edge", "passage_id", "string"),
        ]
        
        for key_id, for_type, attr_name, attr_type in keys:
            key_elem = ET.SubElement(root, "key")
            key_elem.set("id", key_id)
            key_elem.set("for", for_type)
            key_elem.set("attr.name", attr_name)
            key_elem.set("attr.type", attr_type)
        
        # Create graph element
        graph_elem = ET.SubElement(root, "graph")
        graph_elem.set("id", "knowledge_graph")
        graph_elem.set("edgedefault", "directed")
        
        # Add all nodes
        valid_node_attrs = ["type", "id", "text", "title", "source_doc",
                           "occurrence_count", "chunk_id", "file_id", 
                           "word_count", "source_passages", "source_docs"]
        
        for node_id, node_data in self.graph.nodes(data=True):
            node_elem = ET.SubElement(graph_elem, "node")
            node_elem.set("id", node_id)
            
            # Add node attributes
            for attr_name, value in node_data.items():
                if attr_name in valid_node_attrs:
                    data_elem = ET.SubElement(node_elem, "data")
                    data_elem.set("key", attr_name)
                    
                    # Convert value to string
                    if value is None:
                        data_elem.text = ""
                    elif isinstance(value, (list, dict)):
                        # Truncate long lists to 500 chars
                        data_elem.text = str(value)[:500]
                    else:
                        data_elem.text = str(value)
        
        # Add all edges
        valid_edge_attrs = ["relation", "passage_id"]
        edge_id = 0
        
        for source, target, edge_data in self.graph.edges(data=True):
            edge_elem = ET.SubElement(graph_elem, "edge")
            edge_elem.set("id", f"e{edge_id}")
            edge_elem.set("source", source)
            edge_elem.set("target", target)
            edge_id += 1
            
            # Add edge attributes
            for attr_name, value in edge_data.items():
                if attr_name in valid_edge_attrs:
                    data_elem = ET.SubElement(edge_elem, "data")
                    data_elem.set("key", attr_name)
                    data_elem.text = str(value) if value is not None else ""
        
        # Pretty-print XML
        rough_string = ET.tostring(root, 'utf-8')
        reparsed = minidom.parseString(rough_string)
        pretty_xml = reparsed.toprettyxml(indent="  ")
        
        # Save to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(pretty_xml)
        
        logger.info(f"✓ GraphML file saved: {output_file}")
        logger.info(f"  File size: {Path(output_file).stat().st_size / 1024:.1f} KB")
    
    def print_statistics(self, output_file: Optional[str] = None):
        """
        Print and optionally save detailed graph statistics.
        
        Statistics Include:
            - Basic counts (nodes, edges)
            - Node type distribution (passage vs entity vs document)
            - Edge type distribution (has_passage vs co_occur)
            - Node connections (which types connect to which)
            - Degree statistics (average/max in-degree and out-degree per type)
            - Connectivity (number of components, largest component size)
        """
        stats_data = {}
        
        logger.info("=" * 80)
        logger.info("Knowledge Graph Statistics")
        logger.info("=" * 80)
        logger.info(f"Total nodes: {self.graph.number_of_nodes()}")
        logger.info(f"Total edges: {self.graph.number_of_edges()}")
        
        # Basic stats
        stats_data['basic_stats'] = {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'timestamp': datetime.now().isoformat()
        }
        
        # Node type distribution
        node_types = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            node_types[data.get('type', 'unknown')] += 1
        
        stats_data['node_types'] = dict(node_types)
        
        logger.info("\nNode type distribution:")
        for node_type, count in node_types.items():
            logger.info(f"  {node_type}: {count}")
        
        # Edge type distribution
        edge_types = defaultdict(int)
        for _, _, data in self.graph.edges(data=True):
            edge_types[data.get('relation', 'unknown')] += 1
        
        stats_data['edge_types'] = dict(edge_types)
        
        logger.info("\nEdge type distribution:")
        for edge_type, count in edge_types.items():
            logger.info(f"  {edge_type}: {count}")
        
        # Node type connections (which types connect to which)
        logger.info("\nNode type connections (source → target):")
        connection_stats = defaultdict(lambda: defaultdict(int))
        
        for source, target, edge_data in self.graph.edges(data=True):
            source_type = self.graph.nodes[source].get('type', 'unknown')
            target_type = self.graph.nodes[target].get('type', 'unknown')
            connection_stats[source_type][target_type] += 1
        
        stats_data['node_type_connections'] = {}
        for source_type in connection_stats:
            stats_data['node_type_connections'][source_type] = dict(connection_stats[source_type])
            for target_type in connection_stats[source_type]:
                count = connection_stats[source_type][target_type]
                logger.info(f"  {source_type} → {target_type}: {count}")
        
        # Degree statistics (in-degree = incoming edges, out-degree = outgoing edges)
        logger.info("\nDegree statistics:")
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        
        type_in_degrees = defaultdict(list)
        type_out_degrees = defaultdict(list)
        
        for node_id, data in self.graph.nodes(data=True):
            node_type = data.get('type', 'unknown')
            type_in_degrees[node_type].append(in_degrees[node_id])
            type_out_degrees[node_type].append(out_degrees[node_id])
        
        stats_data['degree_stats'] = {}
        
        for node_type in sorted(type_in_degrees.keys()):
            avg_in = sum(type_in_degrees[node_type]) / len(type_in_degrees[node_type])
            avg_out = sum(type_out_degrees[node_type]) / len(type_out_degrees[node_type])
            max_in = max(type_in_degrees[node_type])
            max_out = max(type_out_degrees[node_type])
            
            stats_data['degree_stats'][node_type] = {
                'avg_in_degree': round(avg_in, 2),
                'avg_out_degree': round(avg_out, 2),
                'max_in_degree': max_in,
                'max_out_degree': max_out
            }
            
            logger.info(f"  {node_type}:")
            logger.info(f"    Average in-degree: {avg_in:.2f}, Max: {max_in}")
            logger.info(f"    Average out-degree: {avg_out:.2f}, Max: {max_out}")
        
        # Connectivity (how connected is the graph?)
        logger.info("\nConnectivity:")
        if self.graph.number_of_nodes() > 0:
            # Convert to undirected for connectivity analysis
            undirected_graph = self.graph.to_undirected()
            connected_components = list(nx.connected_components(undirected_graph))
            
            stats_data['connectivity_stats'] = {
                'connected_components_count': len(connected_components),
                'largest_component_size': max(len(comp) for comp in connected_components),
                'largest_component_ratio': max(len(comp) for comp in connected_components) / self.graph.number_of_nodes() * 100
            }
            
            logger.info(f"  Connected components: {len(connected_components)}")
            logger.info(f"  Largest component: {stats_data['connectivity_stats']['largest_component_size']} nodes ({stats_data['connectivity_stats']['largest_component_ratio']:.2f}%)")
        
        logger.info("=" * 80)
        
        # Save statistics to JSON file
        if output_file:
            stats_file = str(Path(output_file).with_suffix('.stats.json'))
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats_data, f, ensure_ascii=False, indent=2)
            logger.info(f"✓ Statistics saved to: {stats_file}")