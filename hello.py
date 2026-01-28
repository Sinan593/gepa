"""
auto_prompt_update.py - Automated Prompt Update to External Flow
Sends optimized prompts to an external API/flow after GEPA optimization
"""

import requests
import json
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class PromptUpdateClient:
    """Client to send optimized prompts to external flow"""
    
    def __init__(self, flow_url: str, timeout: int = 30):
        """
        Initialize the client
        
        Args:
            flow_url: The external flow endpoint URL
            timeout: Request timeout in seconds
        """
        self.flow_url = flow_url
        self.timeout = timeout
        self.headers = {
            "Content-Type": "application/json"
        }
    
    def send_optimization_result(
        self,
        run_id: str,
        prompt_name: str,
        original_prompt: str,
        optimized_prompt: str,
        all_generations: List[Dict[str, Any]],
        final_metrics: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Send optimization results to external flow
        
        Args:
            run_id: Unique optimization run ID
            prompt_name: Name of the prompt being optimized
            original_prompt: Original prompt text
            optimized_prompt: Optimized prompt text
            all_generations: List of generation statistics
            final_metrics: Final fitness metrics
            metadata: Additional metadata
            
        Returns:
            Response from the external flow
        """
        
        # Build the payload
        payload = {
            "run_id": run_id,
            "prompt_name": prompt_name,
            "original_prompt": original_prompt,
            "optimized_prompt": optimized_prompt,
            "all_generations": all_generations
        }
        
        # Add final metrics if provided
        if final_metrics:
            payload["final_metrics"] = final_metrics
        
        # Add metadata if provided
        if metadata:
            payload["metadata"] = metadata
        
        try:
            logger.info(f"Sending optimization result to flow: {self.flow_url}")
            logger.info(f"Run ID: {run_id}")
            logger.info(f"Prompt: {prompt_name}")
            
            response = requests.post(
                self.flow_url,
                json=payload,
                headers=self.headers,
                timeout=self.timeout
            )
            
            # Log the response
            if response.status_code == 200 or response.status_code == 202:
                logger.info(f"Successfully sent to flow: with status code {response.status_code}")
            else:
                logger.warning(f"Flow returned non-200 status: {response.status_code}")
            
            
            # Return response data
            try:
                return {
                    "status": "success" if response.status_code == 200 or response.status_code == 202 else "error",
                    "status_code": response.status_code,
                    "response": response.json() if response.text else None,
                    "raw_response": response.text
                }
            except json.JSONDecodeError:
                return {
                    "status": "success" if response.status_code == 200 else "error",
                    "status_code": response.status_code,
                    "response": None,
                    "raw_response": response.text
                }
        
        except requests.exceptions.Timeout:
            logger.error(f"Timeout sending to flow: {self.flow_url}")
            return {
                "status": "error",
                "error": "timeout",
                "message": f"Request timed out after {self.timeout} seconds"
            }
        
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error sending to flow: {e}")
            return {
                "status": "error",
                "error": "connection_error",
                "message": str(e)
            }
        
        except Exception as e:
            logger.error(f"Error sending to flow: {e}")
            return {
                "status": "error",
                "error": "unknown",
                "message": str(e)
            }
    
    def format_generations_for_flow(
        self,
        generation_stats: List[Any]
    ) -> List[Dict[str, Any]]:
        """
        Format generation statistics for the flow
        
        Args:
            generation_stats: List of GenerationStats objects
            
        Returns:
            Formatted list of generation data
        """
        formatted = []
        
        for gen_stat in generation_stats:
            # Extract key metrics
            gen_data = {
                "generation": gen_stat.generation,
                "best_fitness": round(gen_stat.best_fitness, 4),
                "avg_fitness": round(gen_stat.avg_fitness, 4),
                "worst_fitness": round(gen_stat.worst_fitness, 4),
                "population_size": len(gen_stat.population)
            }
            
            # Add top 3 individuals if needed
            if gen_stat.population:
                top_3 = sorted(gen_stat.population, key=lambda x: x.fitness, reverse=True)[:3]
                gen_data["top_3_individuals"] = [
                    {
                        "id": ind.id,
                        "fitness": round(ind.fitness, 4),
                        "core_accuracy": round(ind.core_accuracy, 4),
                        "new_accuracy": round(ind.new_accuracy, 4),
                        "null_precision": round(ind.null_precision, 4),
                        "regression_score": round(ind.regression_score, 4)
                    }
                    for ind in top_3
                ]
            
            formatted.append(gen_data)
        
        return formatted


# Standalone function for direct use
def send_optimization_to_flow(
    flow_url: str,
    run_id: str,
    prompt_name: str,
    original_prompt: str,
    optimized_prompt: str,
    all_generations: List[Dict[str, Any]],
    final_metrics: Optional[Dict[str, float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    timeout: int = 30
) -> Dict[str, Any]:
    """
    Convenience function to send optimization results
    
    Usage:
        result = send_optimization_to_flow(
            flow_url="https://your-flow-url.com/api/prompt-update",
            run_id="gepa_20260121_123456",
            prompt_name="PRODUCT_MATCHING",
            original_prompt="...",
            optimized_prompt="...",
            all_generations=[...],
            final_metrics={"fitness": 0.94, "core_accuracy": 0.86}
        )
    """
    client = PromptUpdateClient(flow_url, timeout)
    return client.send_optimization_result(
        run_id=run_id,
        prompt_name=prompt_name,
        original_prompt=original_prompt,
        optimized_prompt=optimized_prompt,
        all_generations=all_generations,
        final_metrics=final_metrics,
        metadata=metadata
    )


