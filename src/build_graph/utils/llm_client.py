"""
LLM Client for Graph Construction Pipeline

This module provides a unified interface for calling Large Language Models (LLMs)
via OpenAI-compatible APIs. Supports both local (Ollama) and cloud (OpenAI) providers.

What This File Does:
    1. Connects to LLM API (Ollama locally or OpenAI in cloud)
    2. Sends extraction prompts to LLM
    3. Handles retries when API fails
    4. Processes multiple passages in parallel for speed
    5. Tracks token usage for cost estimation

Key Concepts:
    
    OpenAI-Compatible API:
        - Standard format used by many LLM providers
        - Same request/response format as OpenAI's API
        - Allows switching between providers without code changes
        - Examples: OpenAI, Ollama, Groq, Together AI, DeepInfra
    
    Chat Completions Format:
        Request:
            {
              "model": "llama3.1:8b-instruct",
              "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "Extract entities from: [text]"}
              ],
              "max_tokens": 1024,
              "temperature": 0.1
            }
        
        Response:
            {
              "choices": [
                {"message": {"content": "ENTITIES: Baltimore Orioles, MLB"}}
              ],
              "usage": {
                "prompt_tokens": 150,
                "completion_tokens": 20,
                "total_tokens": 170
              }
            }
    
    Temperature (Randomness Control):
        - Range: 0.0 to 1.0
        - Low (0.0-0.3): Deterministic, consistent outputs
        - Medium (0.4-0.7): Balanced creativity and consistency
        - High (0.8-1.0): Creative, varied outputs
        
        For extraction: Use 0.1 (we want consistent, predictable results)
        For creative writing: Use 0.7-0.9
    
    Max Tokens (Output Length Limit):
        - Limits how long the LLM's response can be
        - For extraction: 1024 tokens (enough for entity lists)
        - For long articles: 4096+ tokens
        
        If LLM hits max_tokens, response gets cut off mid-sentence
    
    Retry Logic (Exponential Backoff):
        - API calls can fail (network issues, rate limits, timeouts)
        - Retry automatically with increasing wait times
        - Wait sequence: 2s → 4s → 8s → 16s → 30s (max)
    
    Parallel Processing (ThreadPoolExecutor):
        - Send multiple API calls simultaneously
        - max_workers=1: Process one at a time
        - max_workers=3: Process 3 at once
"""

import time
import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential


class LLMClient:
    """
    LLM client for concept extraction with unified API interface.
    
    Supports:
        - Ollama (local): llama3.1:8b-instruct-q4_K_M
        - OpenAI (cloud): gpt-4o-mini, gpt-4o
    
    Features:
        - Automatic retries on failure
        - Parallel processing for speed
        - Token usage tracking
        - Timeout handling
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
        timeout: int = 260,
        max_retries: int = 5
    ):
        """
        Initialize LLM client.
        
        Args:
            api_key: API key for authentication
                    - Ollama: Not needed (empty string or "not-needed")
                    - OpenAI: Your OpenAI API key
            
            base_url: API endpoint URL
                     - Ollama: "http://localhost:11434/v1"
                     - OpenAI: "https://api.openai.com/v1"
            
            model_name: Model to use
                       - Ollama: "llama3.1:8b-instruct-q4_K_M"
                       - OpenAI: "gpt-4o-mini"
            
            timeout: Seconds to wait before giving up on request (default: 260)
                    Ollama local inference can be slow, so higher timeout
            
            max_retries: How many times to retry failed requests (default: 5)
                        Built into OpenAI client, handles network issues automatically
        """
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Initialize OpenAI client (works for Ollama too - OpenAI-compatible!)
        self.client = OpenAI(
            api_key=api_key if api_key else "not-needed",  # Ollama doesn't check key
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries
        )
        
        # Load extraction prompts from prompts.yaml
        self.prompts = self._load_prompts()
    
    def _load_prompts(self) -> Dict[str, Any]:
        """
        Load prompt templates from prompts.yaml file.
        
        Returns:
            Dictionary with prompt templates
        
        Expected prompts.yaml structure:
            concept_extraction:
              system_message: "Extract named entities (NER) and document-level concepts..."
              passage_prompt: "Extract from the following passages: ..."
        """
        # Get absolute path to this file
        current_file = Path(__file__).resolve()
        
        # Navigate up to project root
        # From: root/src/build_graph/graph/utils/llm_client.py
        # To:   root/
        # Steps: utils -> graph -> build_graph -> src -> root
        project_root = current_file.parent.parent.parent.parent.parent
        
        # Build path to prompts.yaml
        prompts_path = project_root / "config" / "prompts.yaml"
        
        if prompts_path.exists():
            with open(prompts_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        
        # Return defaults if file not found
        print(f"Warning: prompts.yaml not found at {prompts_path}, using defaults")
        return {
            "concept_extraction": {
                "system_message": "Extract named entities (NER) and document-level concepts. Output only the core content in structured format.",
                "passage_prompt": ""
            }
        }
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30)
    )
    def _single_request(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        return_usage: bool = False
    ) -> Union[str, Tuple[str, Dict[str, Any]]]:
        """
        Make a single API request with automatic retry logic.
        
        Args:
            messages: Conversation messages
                     Format: [
                       {"role": "system", "content": "You are..."},
                       {"role": "user", "content": "Extract from..."}
                     ]
            
            max_new_tokens: Maximum length of LLM response
                           1024 = short responses (entity lists)
                           4096 = long responses (detailed explanations)
            
            temperature: Randomness (0.0 = deterministic, 1.0 = creative)
                        0.1 = consistent extraction (recommended)
                        0.7 = creative writing
            
            return_usage: If True, also return token usage statistics
                         Useful for cost tracking and optimization
        
        Returns:
            If return_usage=False: Just the text response
            If return_usage=True: Tuple of (text, usage_dict)
        
        Usage Dictionary Contains:
            - prompt_tokens: Tokens in your request
            - completion_tokens: Tokens in LLM's response
            - total_tokens: Sum of both
            - time: Seconds taken for this request
        
        Example:
            messages = [
                {"role": "system", "content": "Extract entities"},
                {"role": "user", "content": "Baltimore Orioles play in MLB"}
            ]
            
            # Without usage
            text = client._single_request(messages)
            # "ENTITIES: Baltimore Orioles, MLB"
            
            # With usage
            text, usage = client._single_request(messages, return_usage=True)
            # text = "ENTITIES: Baltimore Orioles, MLB"
            # usage = {
            #     "prompt_tokens": 25,
            #     "completion_tokens": 8,
            #     "total_tokens": 33,
            #     "time": 2.5
            # }
        """
        start_time = time.time()
        
        # Make API call (OpenAI format, works for Ollama too)
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            timeout=self.timeout
        )
        
        # Calculate time taken
        time_cost = time.time() - start_time
        
        # Extract text response
        content = response.choices[0].message.content
        
        if return_usage:
            # Build usage dictionary
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "time": time_cost
            }
            return content, usage
        else:
            return content
    
    def generate_response(
        self,
        messages: Union[List[Dict[str, str]], List[List[Dict[str, str]]]],
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        return_text_only: bool = True,
        max_workers: int = 3,
        **kwargs
    ) -> Union[List[str], List[Tuple[str, Dict[str, Any]]]]:
        """
        Generate responses for single or multiple passages (batch processing).
        
        This is the main method used by ConceptExtractor
        
        Parallel Processing:
            Uses ThreadPoolExecutor to send multiple API calls simultaneously
            
            max_workers=1:
                - Processes one passage at a time
 
            max_workers=3:
                - Processes 3 passages simultaneously

        
        Args:
            messages: Either single message or batch of messages
                     Single: [{"role": "system", ...}, {"role": "user", ...}]
                     Batch: [
                       [{"role": "system", ...}, {"role": "user", ...}],  # Passage 1
                       [{"role": "system", ...}, {"role": "user", ...}],  # Passage 2
                       ...
                     ]
            
            max_new_tokens: Max response length per passage
            temperature: Randomness setting
            return_text_only: If False, also return usage statistics
            max_workers: Number of parallel API calls
                        1 = Sequential (Ollama)
                        3 = Parallel (Cloud)
            
        Returns:
            List of responses (one per passage)
            If return_text_only=True: ["response1", "response2", ...]
            If return_text_only=False: [("response1", usage1), ("response2", usage2), ...]
        """
        # Detect if single message or batch
        is_batch = isinstance(messages[0], list)
        if not is_batch:
            # Convert single to batch format
            messages = [messages]
        
        results = []
        
        # Create thread pool for parallel processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            
            def process_single(msg_list):
                """Process one passage (called by each thread)."""
                try:
                    return self._single_request(
                        msg_list,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        return_usage=not return_text_only
                    )
                except Exception as e:
                    # On error, return empty result
                    print(f"Request failed: {e}")
                    if return_text_only:
                        return ""
                    else:
                        return "", {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "time": 0.0
                        }
            
            # Submit all passages to thread pool
            futures = [executor.submit(process_single, msg) for msg in messages]
            
            # Wait for all to complete and collect results
            results = [future.result() for future in futures]
        
        return results