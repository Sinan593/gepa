"""
TRUE GEPA - Evolutionary Prompt Optimization (CORRECTED VERSION)
All bugs fixed including SQL errors, missing parameters, and logic issues
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta, timezone
import sqlite3
import httpx
import logging
import os
import json
from contextlib import asynccontextmanager
import dspy
import uuid
import random
import asyncio
from langfuse import Langfuse
from copy import deepcopy
from hello import send_optimization_to_flow, PromptUpdateClient

# Configuration
FLOW_URL = os.getenv("FLOW_URL", "")
ENABLE_AUTO_UPDATE = os.getenv("ENABLE_AUTO_UPDATE", "false").lower() == "true"

langfuse = Langfuse(
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

# Configuration
DATABASE_PATH = "training_data.db"
PROMPT_LIBRARY_API = os.getenv("PROMPT_LIBRARY_API", "http://localhost:8001")
SHARED_API_KEY = os.getenv("SHARED_API_KEY", "your-api-key")
OPTIMIZED_PROMPTS_FILE = "optimized_prompts.txt"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

optimization_running: set[str] = set()
db_write_lock = asyncio.Lock()  # ✅ Add database write lock

APP_START_TIME = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

POPULATION_SIZE = 8
NUM_GENERATIONS = 3
MUTATION_RATE = 0.3
CROSSOVER_RATE = 0.5
ELITE_SIZE = 2

CORE_DATA_WEIGHT = 0.4
NEW_FAILURES_WEIGHT = 0.3
NULL_PRECISION_WEIGHT = 0.1
REGRESSION_WEIGHT = 0.2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== Models ====================
class InteractionLog(BaseModel):
    trace_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    input_query: str
    semantic_search_output: List[Dict[str, Any]]
    llm_output: Optional[str] = None
    feedback: Optional[str] = None
    prompt_name: str  # REQUIRED
    created_at: Optional[datetime] = Field(default_factory=datetime.now)


class CoreExampleRequest(BaseModel):
    """EASY way to add core examples"""
    input_query: str
    semantic_search_output: List[Dict[str, Any]]
    ground_truth_product_id: Optional[int] = None
    ground_truth_product_name: Optional[str] = None
    is_valid_match: bool = True
    prompt_name: str  # REQUIRED
    created_at: Optional[datetime] = Field(default_factory=datetime.now)


class TrainingExample(BaseModel):
    trace_id: str
    input_query: str
    semantic_search_output: List[Dict[str, Any]]
    ground_truth_product_id: Optional[int] = None
    ground_truth_product_name: Optional[str] = None
    is_valid_match: bool = True
    is_core_example: bool = False
    prompt_name: str  # REQUIRED
    created_at: Optional[datetime] = Field(default_factory=datetime.now)


class AugmentationRequest(BaseModel):
    lookback_days: int = Field(default=7)
    max_examples: int = Field(default=100)
    auto_label_ambiguous: bool = Field(default=True)
    prompt_name: str  # REQUIRED


class OptimizationRequest(BaseModel):
    days: int = Field(default=7)
    prompt_name: str  # REQUIRED
    population_size: int = Field(default=8)
    num_generations: int = Field(default=3)
    use_incremental: bool = Field(default=False)


class PromptIndividual(BaseModel):
    id: str
    prompt_text: str
    fitness: float = 0.0
    core_accuracy: float = 0.0
    new_accuracy: float = 0.0
    null_precision: float = 0.0
    regression_score: float = 1.0
    generation: int = 0
    parent_ids: List[str] = []


class GenerationStats(BaseModel):
    generation: int
    best_fitness: float
    avg_fitness: float
    worst_fitness: float
    population: List[PromptIndividual]


class OptimizationResponse(BaseModel):
    run_id: str
    prompt_name: str
    original_prompt: str
    optimized_prompt: str
    all_generations: List[GenerationStats]
    final_best_fitness: float
    core_accuracy: float
    new_accuracy: float
    null_precision: float
    regression_score: float
    training_examples_used: int
    new_examples_count: int
    regression_test_count: int
    status: str


class HITLRequest(BaseModel):
    prompt_name: str
    optimized_prompt: str


# ==================== Database ====================
def init_database():
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Create tables if they don't exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT UNIQUE NOT NULL,
            input_query TEXT NOT NULL,
            semantic_search_output TEXT NOT NULL,
            llm_output TEXT,
            feedback TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            processed INTEGER DEFAULT 0
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT UNIQUE NOT NULL,
            input_query TEXT NOT NULL,
            semantic_search_output TEXT NOT NULL,
            ground_truth_product_id INTEGER NULL,
            ground_truth_product_name TEXT,
            is_valid_match INTEGER DEFAULT 1,
            is_core_example INTEGER DEFAULT 0,
            is_regression_test INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS optimization_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT UNIQUE NOT NULL,
            original_prompt TEXT NOT NULL,
            optimized_prompt TEXT NOT NULL,
            training_examples_count INTEGER,
            new_examples_count INTEGER DEFAULT 0,
            regression_test_count INTEGER DEFAULT 0,
            core_accuracy REAL,
            new_accuracy REAL,
            null_precision REAL,
            regression_score REAL,
            approval_status TEXT DEFAULT 'pending',
            approved_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            evolution_history TEXT
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # MIGRATION: Add prompt_name column if it doesn't exist
    try:
        # Check if prompt_name column exists in interaction_logs
        cursor.execute("PRAGMA table_info(interaction_logs)")
        columns = [col[1] for col in cursor.fetchall()]
        
        if 'prompt_name' not in columns:
            logger.info("Adding prompt_name column to interaction_logs...")
            cursor.execute("ALTER TABLE interaction_logs ADD COLUMN prompt_name TEXT DEFAULT 'PRODUCT'")
            logger.info("✓ Added prompt_name to interaction_logs")
        
        # Check if prompt_name column exists in training_examples
        cursor.execute("PRAGMA table_info(training_examples)")
        columns = [col[1] for col in cursor.fetchall()]
        
        if 'prompt_name' not in columns:
            logger.info("Adding prompt_name column to training_examples...")
            cursor.execute("ALTER TABLE training_examples ADD COLUMN prompt_name TEXT DEFAULT 'PRODUCT'")
            logger.info("✓ Added prompt_name to training_examples")
        
        # Check if prompt_name column exists in optimization_runs
        cursor.execute("PRAGMA table_info(optimization_runs)")
        columns = [col[1] for col in cursor.fetchall()]
        
        if 'prompt_name' not in columns:
            logger.info("Adding prompt_name column to optimization_runs...")
            cursor.execute("ALTER TABLE optimization_runs ADD COLUMN prompt_name TEXT DEFAULT 'PRODUCT'")
            logger.info("✓ Added prompt_name to optimization_runs")
            
    except Exception as e:
        logger.error(f"Migration error: {e}")
        conn.rollback()
        raise
    
    # Create indexes (only if columns exist)
    try:
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_interaction_logs_prompt_name 
            ON interaction_logs(prompt_name)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_interaction_logs_feedback_processed 
            ON interaction_logs(feedback, processed, prompt_name, created_at)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_training_examples_prompt_name 
            ON training_examples(prompt_name)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_training_examples_types 
            ON training_examples(is_core_example, is_regression_test, prompt_name)
        """)
        
        logger.info("Indexes created")
        
    except Exception as e:
        logger.warning(f"Index creation warning (may be expected): {e}")
    
    cursor.execute("""
        INSERT OR IGNORE INTO metadata (key, value) 
        VALUES ('db_created_at', ?)
    """, (datetime.now().isoformat(),))
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")


def get_last_optimization_time(prompt_name: str) -> datetime:
    """Get last optimization time for specific prompt"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    key = f'last_optimization_time_{prompt_name}'
    cursor.execute("SELECT value FROM metadata WHERE key = ?", (key,))
    result = cursor.fetchone()
    conn.close()
    if result:
        return datetime.fromisoformat(result[0])
    return datetime.now() - timedelta(days=365)


def update_last_optimization_time(prompt_name: str):
    """Update last optimization time for specific prompt"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    key = f'last_optimization_time_{prompt_name}'
    
    cursor.execute("""
        INSERT OR REPLACE INTO metadata (key, value, updated_at)
        VALUES (?, ?, ?)
    """, (key, datetime.now().isoformat(), datetime.now().isoformat()))
    
    conn.commit()
    conn.close()


# ==================== Augmentation Pipeline ====================
def check_labelability(
    semantic_results: List[Dict[str, Any]],
    query: str,
    auto_label_ambiguous: bool = True
) -> Tuple[bool, Optional[int], Optional[str], bool]:
    if not semantic_results or len(semantic_results) == 0:
        return True, None, None, False
    
    sorted_results = sorted(semantic_results, key=lambda x: x.get('score', 0), reverse=True)
    top_score = sorted_results[0].get('score', 0)
    
    if top_score >= 0.90:
        if len(sorted_results) > 1:
            second_score = sorted_results[1].get('score', 0)
            if top_score - second_score >= 0.10:
                return True, sorted_results[0].get('id'), sorted_results[0].get('product_name'), True
        else:
            return True, sorted_results[0].get('id'), sorted_results[0].get('product_name'), True
    
    if top_score < 0.70:
        return True, None, None, False
    
    if auto_label_ambiguous:
        return True, sorted_results[0].get('id'), sorted_results[0].get('product_name'), True
    else:
        return False, None, None, False


async def augment_training_data(
    prompt_name: str,
    lookback_days: int = 7,
    max_examples: int = 100,
    auto_label_ambiguous: bool = True
) -> Dict[str, Any]:
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cutoff_date = (datetime.now() - timedelta(days=lookback_days)).isoformat()
        
        cursor.execute("""
            SELECT trace_id, input_query, semantic_search_output, llm_output, feedback, created_at
            FROM interaction_logs
            WHERE processed = 0 AND prompt_name = ?
            AND created_at >= ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (prompt_name, cutoff_date, max_examples))
        
        rows = cursor.fetchall()
        
        stats = {
            "prompt_name": prompt_name,
            "total_processed": len(rows),
            "failed_labelable": 0,
            "valid_matches": 0,
            "null_matches": 0,
            "regression_tests_added": 0,
            "skipped": 0,
            "needs_human_labeling": 0
        }
        
        for row in rows:
            try:
                trace_id, input_query, semantic_output_str, llm_output, feedback, created_at = row
                semantic_output = json.loads(semantic_output_str)
                
                if feedback == "yes":
                    try:
                        selected_id = None
                        selected_name = None
                        
                        if llm_output:
                            try:
                                if '```json' in llm_output:
                                    llm_output = llm_output.split('```json')[1].split('```')[0]
                                parsed = json.loads(llm_output.strip())
                                if isinstance(parsed, list) and len(parsed) > 0:
                                    selected_id = parsed[0].get('selected_product_id')
                                    
                                    if not selected_id and parsed[0].get('selected_product_name'):
                                        selected_name = parsed[0].get('selected_product_name')
                                        for item in semantic_output:
                                            if item.get('product_name') == selected_name or \
                                               selected_name.lower() in item.get('product_name', '').lower():
                                                selected_id = item.get('id')
                                                selected_name = item.get('product_name')
                                                break
                            except:
                                pass
                        
                        if selected_id is not None:
                            if not selected_name:
                                for item in semantic_output:
                                    if item.get('id') == selected_id or str(item.get('id')) == str(selected_id):
                                        selected_name = item.get('product_name')
                                        break
                            
                            cursor.execute("""
                                INSERT OR IGNORE INTO training_examples 
                                (trace_id, input_query, semantic_search_output, 
                                 ground_truth_product_id, ground_truth_product_name, 
                                 is_valid_match, is_core_example, is_regression_test, prompt_name, created_at)
                                VALUES (?, ?, ?, ?, ?, 1, 0, 1, ?, ?)
                            """, (trace_id, input_query, semantic_output_str, selected_id, selected_name, prompt_name, created_at))
                            
                            stats["regression_tests_added"] += 1
                            
                    except sqlite3.IntegrityError:
                        pass
                    
                    cursor.execute("UPDATE interaction_logs SET processed = 1 WHERE trace_id = ?", (trace_id,))
                    
                elif feedback == "no":
                    is_labelable, gt_id, gt_name, is_valid = check_labelability(
                        semantic_output, input_query, auto_label_ambiguous
                    )
                    
                    if is_labelable:
                        try:
                            cursor.execute("""
                                INSERT OR IGNORE INTO training_examples 
                                (trace_id, input_query, semantic_search_output, 
                                 ground_truth_product_id, ground_truth_product_name, 
                                 is_valid_match, is_core_example, is_regression_test, prompt_name, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
                            """, (trace_id, input_query, semantic_output_str, gt_id, gt_name, int(is_valid), prompt_name, created_at))
                            
                            cursor.execute("UPDATE interaction_logs SET processed = 1 WHERE trace_id = ?", (trace_id,))
                            
                            stats["failed_labelable"] += 1
                            if is_valid:
                                stats["valid_matches"] += 1
                            else:
                                stats["null_matches"] += 1
                                
                        except sqlite3.IntegrityError:
                            pass
                    else:
                        stats["needs_human_labeling"] += 1
                        
            except Exception as row_error:
                logger.error(f"Error processing row: {row_error}")
                stats["skipped"] += 1
                continue
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{prompt_name}] Augmentation: {stats['failed_labelable']} failures + {stats['regression_tests_added']} regression tests")
        return stats
        
    except Exception as e:
        logger.error(f"[{prompt_name}] Augmentation error: {e}")
        raise


# ==================== Prompt Library ====================
async def fetch_prompt(prompt_name: str, trace_id: str) -> str:
    if not PROMPT_LIBRARY_API:
        raise ValueError("PROMPT_LIBRARY_API not set")

    headers = {"Authorization": f"Bearer {SHARED_API_KEY}", "x-trace-id": trace_id}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        try:
            response = await client.get(f"{PROMPT_LIBRARY_API}/get-prompt", params={"prompt_name": prompt_name})
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            logger.error(f"Error fetching prompt: {e}")
            raise

    prompt_content = data.get("prompt")
    if not prompt_content:
        raise ValueError(f"Prompt '{prompt_name}' not found")
    
    return prompt_content


# ==================== GEPA Components ====================
class PromptGenePool:
    STRATEGIES = [
        "Exact model match first, then brand, then specs",
        "Score-weighted: 70% semantic, 30% exact match",
        "Brand-first matching with version awareness",
        "Hybrid: score threshold + exact match validation",
        "Conservative: high precision over recall",
        "Aggressive: prefer matches even with lower scores",
        "Version-aware: distinguish Pro/Plus/Max variants",
        "Null-biased: only match when very confident"
    ]
    
    SCORE_THRESHOLDS = [
        "High: >0.95, Med: 0.85-0.95, Low: <0.85",
        "High: >0.90, Med: 0.80-0.90, Low: <0.80",
        "High: >0.92 + exact match, Med: >0.85, Low: else",
        "Dynamic: compare top-2 score gap",
        "Strict: High only if >0.95 + brand match"
    ]
    
    NULL_RULES = [
        "Null if top score < 0.75",
        "Null if top score < 0.80 OR brand mismatch",
        "Null if score gap < 0.10 between top-2",
        "Null liberally - prefer no match over wrong match",
        "Null if uncertain about version (Pro vs base)"
    ]
    
    REASONING_STYLES = [
        "Compare top-2 candidates explicitly",
        "Explain score + match quality",
        "State confidence then justify",
        "List why rejected alternatives",
        "Emphasize exact match vs score tradeoff"
    ]


class GEPAEvolver:
    def __init__(self, population_size: int, num_generations: int):
        self.population_size = population_size
        self.num_generations = num_generations
        self.gene_pool = PromptGenePool()
    
    def create_initial_population(self, base_prompt: str, examples: List[Dict]) -> List[PromptIndividual]:
        population = []
        population.append(PromptIndividual(id=f"gen0_base", prompt_text=base_prompt, generation=0))
        
        for i in range(1, self.population_size):
            prompt = self._generate_random_prompt(base_prompt, examples, i)
            population.append(PromptIndividual(id=f"gen0_ind{i}", prompt_text=prompt, generation=0))
        
        return population
    
    def _generate_random_prompt(self, base_prompt: str, examples: List[Dict], seed: int) -> str:
        random.seed(seed)
        
        has_placeholder = "{{queries_section}}" in base_prompt
        
        strategy = random.choice(self.gene_pool.STRATEGIES)
        threshold = random.choice(self.gene_pool.SCORE_THRESHOLDS)
        null_rule = random.choice(self.gene_pool.NULL_RULES)
        reasoning = random.choice(self.gene_pool.REASONING_STYLES)
        
        prompt = f"""Product Matching AI - Strategy: {strategy}

## Scoring Rules:
{threshold}

## Null Handling:
{null_rule}

## Reasoning Style:
{reasoning}

{{{{queries_section}}}}

Output ONLY valid JSON array:
[{{"selected_product_id": ID or null, "confidence": "high|medium|low", "reason": "..."}}]"""
        
        return prompt
    
    def mutate(self, individual: PromptIndividual, examples: List[Dict], gen: int) -> PromptIndividual:
        mutated_prompt = individual.prompt_text
        
        if "{{queries_section}}" not in mutated_prompt:
            logger.warning(f"Mutation: Prompt missing placeholder, skipping mutation")
            return individual
        
        if random.random() < 0.4:
            new_strategy = random.choice(self.gene_pool.STRATEGIES)
            lines = mutated_prompt.split('\n')
            for i, line in enumerate(lines):
                if 'Strategy:' in line:
                    lines[i] = f"Product Matching AI - Strategy: {new_strategy}"
                    break
            mutated_prompt = '\n'.join(lines)
        
        if random.random() < 0.4:
            new_threshold = random.choice(self.gene_pool.SCORE_THRESHOLDS)
            lines = mutated_prompt.split('\n')
            in_scoring = False
            for i, line in enumerate(lines):
                if '## Scoring Rules:' in line:
                    in_scoring = True
                    continue
                if in_scoring and (line.strip() == '' or line.startswith('##')):
                    lines[i-1] = new_threshold
                    break
            mutated_prompt = '\n'.join(lines)
        
        if random.random() < 0.4:
            new_null = random.choice(self.gene_pool.NULL_RULES)
            lines = mutated_prompt.split('\n')
            in_null = False
            for i, line in enumerate(lines):
                if '## Null Handling:' in line:
                    in_null = True
                    continue
                if in_null and (line.strip() == '' or line.startswith('##')):
                    lines[i-1] = new_null
                    break
            mutated_prompt = '\n'.join(lines)
        
        return PromptIndividual(
            id=f"gen{gen}_mut_{uuid.uuid4().hex[:6]}",
            prompt_text=mutated_prompt,
            generation=gen,
            parent_ids=[individual.id]
        )
    
    def crossover(self, parent1: PromptIndividual, parent2: PromptIndividual, gen: int) -> PromptIndividual:
        if "{{queries_section}}" not in parent1.prompt_text or "{{queries_section}}" not in parent2.prompt_text:
            logger.warning(f"Crossover: Parent missing placeholder, returning parent1")
            return parent1
        
        def extract_section(text: str, marker: str) -> str:
            lines = text.split('\n')
            result = []
            in_section = False
            for line in lines:
                if marker in line:
                    in_section = True
                    continue
                if in_section:
                    if line.startswith('##') or line.strip() == '':
                        break
                    result.append(line)
            return '\n'.join(result).strip()
        
        p1_strategy = extract_section(parent1.prompt_text, "Strategy:")
        p1_scoring = extract_section(parent1.prompt_text, "## Scoring Rules:")
        p1_null = extract_section(parent1.prompt_text, "## Null Handling:")
        
        p2_strategy = extract_section(parent2.prompt_text, "Strategy:")
        p2_scoring = extract_section(parent2.prompt_text, "## Scoring Rules:")
        p2_null = extract_section(parent2.prompt_text, "## Null Handling:")
        
        strategy = random.choice([p1_strategy, p2_strategy])
        scoring = random.choice([p1_scoring, p2_scoring])
        null_rule = random.choice([p1_null, p2_null])
        
        child_prompt = f"""Product Matching AI - Strategy: {strategy}

## Scoring Rules:
{scoring}

## Null Handling:
{null_rule}

{{{{queries_section}}}}

Output ONLY valid JSON array:
[{{"selected_product_id": ID or null, "confidence": "high|medium|low", "reason": "..."}}]"""
        
        return PromptIndividual(
            id=f"gen{gen}_cross_{uuid.uuid4().hex[:6]}",
            prompt_text=child_prompt,
            generation=gen,
            parent_ids=[parent1.id, parent2.id]
        )

    def select_parents(self, population: List[PromptIndividual], num_parents: int) -> List[PromptIndividual]:
        parents = []
        for _ in range(num_parents):
            tournament = random.sample(population, min(3, len(population)))
            winner = max(tournament, key=lambda x: x.fitness)
            parents.append(winner)
        return parents


# ==================== Fitness Evaluation ====================
async def evaluate_individual_stratified(
    individual: PromptIndividual,
    core_data: List[Dict[str, Any]],
    new_data: List[Dict[str, Any]],
    regression_data: List[Dict[str, Any]],
    lm
) -> Tuple[float, float, float, float, float]:
    
    async def evaluate_on_dataset(data: List[Dict[str, Any]], prompt_id: str) -> Tuple[int, int, int, int]:
        correct, total, predicted_null, correct_null = 0, len(data), 0, 0
        
        for idx, item in enumerate(data):
            try:
                test_prompt = individual.prompt_text.replace(
                    "{{queries_section}}",
                    f"Query: {item['input_query']}\nCandidates: {json.dumps(item['semantic_search_output'])}"
                )
                
                response = await asyncio.to_thread(lambda: lm(test_prompt))
                
                if isinstance(response, list) and len(response) > 0:
                    response_text = str(response[0])
                else:
                    response_text = str(response)
                
                if idx < 2:
                    logger.info(f"[DEBUG {prompt_id}] Query: {item['input_query'][:50]}")
                    logger.info(f"[DEBUG {prompt_id}] Raw response type: {type(response)}")
                    logger.info(f"[DEBUG {prompt_id}] Raw response: {response_text[:200]}")
                
                if '```json' in response_text:
                    response_text = response_text.split('```json')[1].split('```')[0]
                elif '```' in response_text:
                    response_text = response_text.split('```')[1].split('```')[0]
                
                selected_id = None
                try:
                    parsed = json.loads(response_text.strip())
                    if isinstance(parsed, list) and len(parsed) > 0:
                        first_result = parsed[0]
                        selected_id = first_result.get('selected_product_id')
                        
                        if selected_id == "null" or selected_id == "None" or selected_id == "":
                            selected_id = None
                    elif isinstance(parsed, dict):
                        selected_id = parsed.get('selected_product_id')
                        if selected_id == "null" or selected_id == "None" or selected_id == "":
                            selected_id = None
                except json.JSONDecodeError as e:
                    if idx < 2:
                        logger.warning(f"[DEBUG {prompt_id}] JSON parse failed: {e}")
                        logger.warning(f"[DEBUG {prompt_id}] Text was: {response_text[:200]}")
                    selected_id = None
                
                if idx < 2:
                    logger.info(f"[DEBUG {prompt_id}] Parsed ID: {selected_id}")
                
                if selected_id is None or selected_id == "null":
                    predicted_null += 1
                
                ground_truth_id = item['ground_truth_product_id']
                is_valid_match = item['is_valid_match']
                
                if idx < 2:
                    logger.info(f"[DEBUG {prompt_id}] GT ID: {ground_truth_id}, Valid: {is_valid_match}")
                
                if is_valid_match:
                    if selected_id is not None and (selected_id == ground_truth_id or str(selected_id) == str(ground_truth_id)):
                        correct += 1
                        if idx < 2:
                            logger.info(f"[DEBUG {prompt_id}] Correct match!")
                else:
                    if selected_id is None or selected_id == "null":
                        correct += 1
                        correct_null += 1
                        if idx < 2:
                            logger.info(f"[DEBUG {prompt_id}] Correct null!")
                
            except Exception as e:
                logger.error(f"[DEBUG {prompt_id}] Eval error on item {idx}: {e}")
                continue
        
        logger.info(f"[DEBUG {prompt_id}] Final: {correct}/{total} correct, {predicted_null} nulls, {correct_null} correct nulls")
        return correct, total, predicted_null, correct_null
    
    core_correct, core_total, _, _ = await evaluate_on_dataset(core_data, individual.id) if core_data else (0, 0, 0, 0)
    core_accuracy = (core_correct / core_total) if core_total > 0 else 0
    
    new_correct, new_total, new_null_pred, new_null_correct = await evaluate_on_dataset(new_data, individual.id) if new_data else (0, 0, 0, 0)
    new_accuracy = (new_correct / new_total) if new_total > 0 else 0
    
    regression_correct, regression_total, _, _ = await evaluate_on_dataset(regression_data, individual.id) if regression_data else (0, 0, 0, 0)
    regression_score = (regression_correct / regression_total) if regression_total > 0 else 1.0
    
    null_precision = (new_null_correct / new_null_pred) if new_null_pred > 0 else 1.0
    
    fitness = (
        CORE_DATA_WEIGHT * core_accuracy +
        NEW_FAILURES_WEIGHT * new_accuracy +
        NULL_PRECISION_WEIGHT * null_precision +
        REGRESSION_WEIGHT * regression_score
    )
    
    return fitness, core_accuracy, new_accuracy, null_precision, regression_score


def fetch_training_data_stratified(
    prompt_name: str,
    use_incremental: bool = True
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT trace_id, input_query, semantic_search_output, 
               ground_truth_product_id, ground_truth_product_name, is_valid_match
        FROM training_examples
        WHERE is_core_example = 1 AND prompt_name = ?
        ORDER BY created_at DESC
    """, (prompt_name,))
    
    core_rows = cursor.fetchall()
    core_data = [{"trace_id": r[0], "input_query": r[1], "semantic_search_output": json.loads(r[2]),
                  "ground_truth_product_id": r[3], "ground_truth_product_name": r[4], "is_valid_match": bool(r[5])}
                 for r in core_rows]
    
    cursor.execute("""
        SELECT trace_id, input_query, semantic_search_output, 
               ground_truth_product_id, ground_truth_product_name, is_valid_match
        FROM training_examples
        WHERE is_regression_test = 1 AND prompt_name = ?
        ORDER BY created_at DESC LIMIT 100
    """, (prompt_name,))
    
    regression_rows = cursor.fetchall()
    regression_data = [{"trace_id": r[0], "input_query": r[1], "semantic_search_output": json.loads(r[2]),
                        "ground_truth_product_id": r[3], "ground_truth_product_name": r[4], "is_valid_match": bool(r[5])}
                       for r in regression_rows]
    
    if use_incremental:
        last_opt_time = get_last_optimization_time(prompt_name).isoformat()
        cursor.execute("""
            SELECT trace_id, input_query, semantic_search_output, 
                   ground_truth_product_id, ground_truth_product_name, is_valid_match
            FROM training_examples
            WHERE is_core_example = 0 AND is_regression_test = 0 
            AND created_at > ? AND prompt_name = ?
            ORDER BY created_at DESC
        """, (last_opt_time, prompt_name))
    else:
        cursor.execute("""
            SELECT trace_id, input_query, semantic_search_output, 
                   ground_truth_product_id, ground_truth_product_name, is_valid_match
            FROM training_examples
            WHERE is_core_example = 0 AND is_regression_test = 0 AND prompt_name = ?
            ORDER BY created_at DESC LIMIT 100
        """, (prompt_name,))
    
    new_rows = cursor.fetchall()
    new_data = [{"trace_id": r[0], "input_query": r[1], "semantic_search_output": json.loads(r[2]),
                 "ground_truth_product_id": r[3], "ground_truth_product_name": r[4], "is_valid_match": bool(r[5])}
                for r in new_rows]
    
    conn.close()
    logger.info(f"[{prompt_name}] Data split: {len(core_data)} core, {len(new_data)} new, {len(regression_data)} regression")
    return core_data, new_data, regression_data


async def run_gepa_evolution(
    prompt_name: str,
    original_prompt: str,
    core_data: List[Dict[str, Any]],
    new_data: List[Dict[str, Any]],
    regression_data: List[Dict[str, Any]],
    population_size: int = 8,
    num_generations: int = 3
) -> Tuple[str, List[GenerationStats], float, float, float, float]:
    
    lm = dspy.LM(model="openai/gpt-4o-mini", api_base="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    
    with dspy.context(lm=lm):
        evolver = GEPAEvolver(population_size, num_generations)
        
        examples = [{"query": item["input_query"], "ground_truth": item["ground_truth_product_name"]}
                    for item in core_data + new_data if item['is_valid_match'] and item['ground_truth_product_name']]
        
        logger.info(f"[{prompt_name}] Generation 0: Creating initial population of {population_size}")
        population = evolver.create_initial_population(original_prompt, examples)
        all_generations = []
        
        for gen in range(num_generations):
            logger.info(f"\n[{prompt_name}] Generation {gen + 1}/{num_generations}")
            logger.info("Evaluating population...")
            
            for individual in population:
                fitness, core_acc, new_acc, null_prec, reg_score = await evaluate_individual_stratified(
                    individual, core_data, new_data, regression_data, lm
                )
                individual.fitness = fitness
                individual.core_accuracy = core_acc
                individual.new_accuracy = new_acc
                individual.null_precision = null_prec
                individual.regression_score = reg_score
                logger.info(f"    {individual.id}: fitness={fitness:.2%} (core={core_acc:.2%}, new={new_acc:.2%}, null={null_prec:.2%}, regression={reg_score:.2%})")
            
            population.sort(key=lambda x: x.fitness, reverse=True)
            
            stats = GenerationStats(
                generation=gen,
                best_fitness=population[0].fitness,
                avg_fitness=sum(p.fitness for p in population) / len(population),
                worst_fitness=population[-1].fitness,
                population=deepcopy(population)
            )
            all_generations.append(stats)
            
            logger.info(f"[{prompt_name}] Best: {stats.best_fitness:.2%}, Avg: {stats.avg_fitness:.2%}, Worst: {stats.worst_fitness:.2%}")
            
            if stats.best_fitness >= 0.95:
                logger.info(f"[{prompt_name}] Converged! Best fitness: {stats.best_fitness:.2%}")
                break
            
            if gen < num_generations - 1:
                logger.info("Creating next generation...")
                next_gen = []
                
                next_gen.extend(population[:ELITE_SIZE])
                logger.info(f"Elite: {ELITE_SIZE}")
                
                num_crossover = int((population_size - ELITE_SIZE) * CROSSOVER_RATE)
                for _ in range(num_crossover):
                    parents = evolver.select_parents(population, 2)
                    child = evolver.crossover(parents[0], parents[1], gen + 1)
                    next_gen.append(child)
                logger.info(f"    Crossover: {num_crossover}")
                
                num_mutation = population_size - len(next_gen)
                for _ in range(num_mutation):
                    parent = evolver.select_parents(population, 1)[0]
                    mutant = evolver.mutate(parent, examples, gen + 1)
                    next_gen.append(mutant)
                logger.info(f"    Mutation: {num_mutation}")
                
                population = next_gen
        
        best_individual = max(population, key=lambda x: x.fitness)
        logger.info(f"\n[{prompt_name}] Evolution complete! Best fitness: {best_individual.fitness:.2%}")
        logger.info(f"[{prompt_name}] Regression score: {best_individual.regression_score:.2%}")
        
        return (
            best_individual.prompt_text,
            all_generations,
            best_individual.core_accuracy,
            best_individual.new_accuracy,
            best_individual.null_precision,
            best_individual.regression_score
        )


def save_prompt_to_file(prompt: str, run_id: str, approved: bool):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    status = "APPROVED" if approved else "REJECTED"
    
    with open(OPTIMIZED_PROMPTS_FILE, "a") as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"Run ID: {run_id}\nTimestamp: {timestamp}\nStatus: {status}\n")
        f.write(f"{'='*80}\n{prompt}\n{'='*80}\n\n")


# ==================== FastAPI ====================

async def background_db_checker():
    """
    Runs every 2 minutes.
    Detects NEW incorrect feedback by prompt_name.
    Triggers optimization once per prompt_name.
    """
    await asyncio.sleep(5)
    logger.info(f"Startup watermark set at {APP_START_TIME}")

    while True:
        try:
            conn = sqlite3.connect(DATABASE_PATH)
            cursor = conn.cursor()

            cursor.execute("""
                SELECT prompt_name, COUNT(*)
                FROM interaction_logs
                WHERE feedback = 'incorrect'
                  AND processed = 0
                  AND created_at > ?
                  AND prompt_name IS NOT NULL
                GROUP BY prompt_name
            """, (APP_START_TIME,))
            rows = cursor.fetchall()

            if not rows:
                conn.close()
                logger.info("No new incorrect feedback after startup")
                await asyncio.sleep(120)
                continue

            for prompt_name, count in rows:
                if prompt_name in optimization_running:
                    logger.info(f"[{prompt_name}] Optimization already running, skipping")
                    continue

                logger.info(f"[{prompt_name}] Detected {count} incorrect logs")

                cursor.execute("""
                    UPDATE interaction_logs
                    SET processed = 1
                    WHERE feedback = 'incorrect'
                      AND processed = 0
                      AND prompt_name = ?
                      AND created_at > ?
                """, (prompt_name, APP_START_TIME))

                conn.commit()

                optimization_running.add(prompt_name)
                try:
                    logger.info(f"[{prompt_name}] Starting optimization")
                    await full_optimization(prompt_name)
                finally:
                    optimization_running.discard(prompt_name)

            conn.close()

        except Exception as e:
            logger.exception("Background DB checker failed")

        await asyncio.sleep(120)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    asyncio.create_task(background_db_checker())
    logger.info("Background DB checker started (every 2 minutes)")
    yield


app = FastAPI(
    title="Prompt optimization application",
    description="prompt optimizer using gepa with prompt_name filtering",
    version="4.0.0",
    lifespan=lifespan
)


@app.post("/add-core-example")
async def add_core_example(request: CoreExampleRequest):
    """Add core training examples"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        trace_id = f"core_{request.prompt_name}_{uuid.uuid4().hex[:12]}"
        
        cursor.execute("""
            INSERT INTO training_examples 
            (trace_id, input_query, semantic_search_output, ground_truth_product_id, 
             ground_truth_product_name, is_valid_match, is_core_example, is_regression_test, 
             prompt_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
        """, (trace_id, request.input_query, json.dumps(request.semantic_search_output),
              request.ground_truth_product_id, request.ground_truth_product_name,
              int(request.is_valid_match), request.prompt_name, datetime.now().isoformat()))
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{request.prompt_name}] Added core example: {trace_id}")
        return {
            "status": "success",
            "trace_id": trace_id,
            "prompt_name": request.prompt_name,
            "message": "Core example added successfully"
        }
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/log-interaction")
async def log_interaction(log: InteractionLog):
    """Log runtime interaction"""
    if not log.prompt_name:
        raise HTTPException(400, "prompt_name is required")
    
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO interaction_logs 
            (trace_id, input_query, semantic_search_output, llm_output, feedback, prompt_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (log.trace_id, log.input_query, json.dumps(log.semantic_search_output),
              log.llm_output, log.feedback, log.prompt_name, log.created_at.isoformat()))
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{log.prompt_name}] Logged interaction: {log.trace_id} (feedback: {log.feedback})")
        return {"status": "success", "trace_id": log.trace_id, "prompt_name": log.prompt_name}
    
    except sqlite3.IntegrityError:
        raise HTTPException(400, f"Trace ID exists: {log.trace_id}")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/augment-training-data")
async def augment_training_data_endpoint(request: AugmentationRequest):
    """Convert failed interactions into labeled training examples"""
    try:
        stats = await augment_training_data(
            prompt_name=request.prompt_name,
            lookback_days=request.lookback_days,
            max_examples=request.max_examples,
            auto_label_ambiguous=request.auto_label_ambiguous
        )
        
        message = f"[{request.prompt_name}] Added {stats['failed_labelable']} failures + {stats['regression_tests_added']} regression tests"
        if stats['needs_human_labeling'] > 0:
            message += f". {stats['needs_human_labeling']} need human labeling."
        
        return {"status": "success", "statistics": stats, "message": message}
    except Exception as e:
        logger.error(f"Augmentation error: {e}")
        raise HTTPException(500, str(e))


@app.post("/add-training-data")
async def add_training_data(example: TrainingExample):
    """Add training example with ground truth"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO training_examples 
            (trace_id, input_query, semantic_search_output, ground_truth_product_id, 
             ground_truth_product_name, is_valid_match, is_core_example, is_regression_test, 
             prompt_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
        """, (example.trace_id, example.input_query, json.dumps(example.semantic_search_output),
              example.ground_truth_product_id, example.ground_truth_product_name,
              int(example.is_valid_match), int(example.is_core_example),
              example.prompt_name, example.created_at.isoformat()))
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{example.prompt_name}] Added training example: {example.trace_id}")
        return {"status": "success", "trace_id": example.trace_id, "prompt_name": example.prompt_name}
    
    except sqlite3.IntegrityError:
        raise HTTPException(400, f"Trace ID exists: {example.trace_id}")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/view-training-data")
async def view_training_data(limit: int = 100, prompt_name: Optional[str] = None):
    """View training data"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        if prompt_name:
            cursor.execute("""
                SELECT trace_id, input_query, semantic_search_output, 
                       ground_truth_product_id, ground_truth_product_name, 
                       is_valid_match, is_core_example, is_regression_test, prompt_name, created_at
                FROM training_examples 
                WHERE prompt_name = ?
                ORDER BY created_at DESC LIMIT ?
            """, (prompt_name, limit))
        else:
            cursor.execute("""
                SELECT trace_id, input_query, semantic_search_output, 
                       ground_truth_product_id, ground_truth_product_name, 
                       is_valid_match, is_core_example, is_regression_test, prompt_name, created_at
                FROM training_examples 
                ORDER BY created_at DESC LIMIT ?
            """, (limit,))
        
        rows = cursor.fetchall()
        
        # Get statistics
        where_clause = "WHERE prompt_name = ?" if prompt_name else ""
        params = (prompt_name,) if prompt_name else ()
        
        cursor.execute(f"SELECT COUNT(*) FROM training_examples {where_clause}", params)
        total = cursor.fetchone()[0]
        
        cursor.execute(f"SELECT COUNT(*) FROM training_examples {where_clause} {'AND' if where_clause else 'WHERE'} is_valid_match = 1",
                      params)
        valid = cursor.fetchone()[0]
        
        cursor.execute(f"SELECT COUNT(*) FROM training_examples {where_clause} {'AND' if where_clause else 'WHERE'} is_core_example = 1",
                      params)
        core = cursor.fetchone()[0]
        
        cursor.execute(f"SELECT COUNT(*) FROM training_examples {where_clause} {'AND' if where_clause else 'WHERE'} is_regression_test = 1",
                      params)
        regression = cursor.fetchone()[0]
        
        conn.close()
        
        data = [{"trace_id": r[0], "input_query": r[1], "semantic_search_output": json.loads(r[2]),
                 "ground_truth_product_id": r[3], "ground_truth_product_name": r[4],
                 "is_valid_match": bool(r[5]), "is_core_example": bool(r[6]),
                 "is_regression_test": bool(r[7]), "prompt_name": r[8], "created_at": r[9]}
                for r in rows]
        
        return {
            "statistics": {
                "prompt_name": prompt_name or "all",
                "total": total,
                "valid_matches": valid,
                "should_return_null": total - valid,
                "core_examples": core,
                "regression_tests": regression,
                "incremental_examples": total - core - regression
            },
            "data": data,
            "count": len(data)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/view-interaction-logs")
async def view_interaction_logs(limit: int = 100, feedback: Optional[str] = None, prompt_name: Optional[str] = None):
    """View interaction logs"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        query = """
            SELECT trace_id, input_query, semantic_search_output, 
                   llm_output, feedback, processed, prompt_name, created_at
            FROM interaction_logs WHERE 1=1
        """
        params = []
        
        if feedback:
            query += " AND feedback = ?"
            params.append(feedback)
        
        if prompt_name:
            query += " AND prompt_name = ?"
            params.append(prompt_name)
        
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        # Statistics
        where_parts = []
        stat_params = []
        if prompt_name:
            where_parts.append("prompt_name = ?")
            stat_params.append(prompt_name)
        
        where_clause = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        
        cursor.execute(f"SELECT COUNT(*) FROM interaction_logs{where_clause}", stat_params)
        total = cursor.fetchone()[0]
        
        cursor.execute(f"SELECT COUNT(*) FROM interaction_logs{where_clause} {'AND' if where_clause else 'WHERE'} feedback = 'no'",
                      stat_params)
        failed = cursor.fetchone()[0]
        
        cursor.execute(f"SELECT COUNT(*) FROM interaction_logs{where_clause} {'AND' if where_clause else 'WHERE'} processed = 1",
                      stat_params)
        processed = cursor.fetchone()[0]
        
        conn.close()
        
        data = [{"trace_id": r[0], "input_query": r[1], "semantic_search_output": json.loads(r[2]),
                 "llm_output": r[3], "feedback": r[4], "processed": bool(r[5]),
                 "prompt_name": r[6], "created_at": r[7]} for r in rows]
        
        return {
            "statistics": {
                "prompt_name": prompt_name or "all",
                "total": total,
                "failed": failed,
                "processed": processed,
                "unprocessed": failed - processed
            },
            "data": data,
            "count": len(data)
        }
    
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/needs-labeling")
async def get_needs_labeling(limit: int = 50, prompt_name: Optional[str] = None):
    """Get interactions needing human labeling"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        if prompt_name:
            cursor.execute("""
                SELECT trace_id, input_query, semantic_search_output, llm_output, prompt_name, created_at
                FROM interaction_logs
                WHERE processed = 0 AND feedback = 'no' AND prompt_name = ?
                ORDER BY created_at DESC LIMIT ?
            """, (prompt_name, limit))
        else:
            cursor.execute("""
                SELECT trace_id, input_query, semantic_search_output, llm_output, prompt_name, created_at
                FROM interaction_logs
                WHERE processed = 0 AND feedback = 'no'
                ORDER BY created_at DESC LIMIT ?
            """, (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        needs_labeling = []
        for row in rows:
            trace_id, input_query, semantic_output_str, llm_output, pname, created_at = row
            semantic_output = json.loads(semantic_output_str)
            
            is_labelable, _, _, _ = check_labelability(semantic_output, input_query, False)
            
            if not is_labelable:
                needs_labeling.append({
                    "trace_id": trace_id,
                    "input_query": input_query,
                    "semantic_search_output": semantic_output,
                    "llm_output": llm_output,
                    "prompt_name": pname,
                    "created_at": created_at,
                    "reason": "Ambiguous - scores between 0.70-0.90"
                })
        
        return {
            "prompt_name": prompt_name or "all",
            "count": len(needs_labeling),
            "cases": needs_labeling
        }
    
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/label-ambiguous")
async def label_ambiguous_case(
    trace_id: str,
    ground_truth_product_id: Optional[int] = None,
    ground_truth_product_name: Optional[str] = None,
    is_valid_match: bool = True
):
    """Manually label ambiguous case"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT input_query, semantic_search_output, prompt_name, created_at
            FROM interaction_logs WHERE trace_id = ?
        """, (trace_id,))
        
        result = cursor.fetchone()
        if not result:
            conn.close()
            raise HTTPException(404, f"Trace ID not found: {trace_id}")
        
        input_query, semantic_output_str, prompt_name, created_at = result
        
        cursor.execute("""
            INSERT OR REPLACE INTO training_examples 
            (trace_id, input_query, semantic_search_output, 
             ground_truth_product_id, ground_truth_product_name, 
             is_valid_match, is_core_example, is_regression_test, 
             prompt_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
        """, (trace_id, input_query, semantic_output_str, ground_truth_product_id,
              ground_truth_product_name, int(is_valid_match), prompt_name, created_at))
        
        cursor.execute("UPDATE interaction_logs SET processed = 1 WHERE trace_id = ?", (trace_id,))
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{prompt_name}] Manually labeled: {trace_id} → {ground_truth_product_id}")
        
        return {
            "status": "success",
            "trace_id": trace_id,
            "prompt_name": prompt_name,
            "ground_truth": {
                "product_id": ground_truth_product_id,
                "product_name": ground_truth_product_name,
                "is_valid_match": is_valid_match
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/trigger-optimization")
async def trigger_optimization(request: OptimizationRequest):
    """GEPA optimization trigger"""
    try:
        run_id = f"gepa_{request.prompt_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        logger.info(f"[{request.prompt_name}] GEPA Evolution Run: {run_id}")
        logger.info(f"[{request.prompt_name}] Population: {request.population_size}, Generations: {request.num_generations}")
        logger.info(f"[{request.prompt_name}] Incremental mode: {request.use_incremental}")
        
        original_prompt = await fetch_prompt(request.prompt_name, f"trace_{uuid.uuid4().hex[:8]}")
        
        core_data, new_data, regression_data = fetch_training_data_stratified(
            prompt_name=request.prompt_name,
            use_incremental=request.use_incremental
        )
        
        total_examples = len(core_data) + len(new_data) + len(regression_data)
        
        if total_examples < 5:
            raise HTTPException(400, f"[{request.prompt_name}] Need at least 5 training examples, found {total_examples}")
        
        logger.info(f"[{request.prompt_name}] Training data: {len(core_data)} core + {len(new_data)} new + {len(regression_data)} regression = {total_examples}")
        
        optimized_prompt, generation_history, core_acc, new_acc, null_prec, reg_score = await run_gepa_evolution(
            prompt_name=request.prompt_name,
            original_prompt=original_prompt,
            core_data=core_data,
            new_data=new_data,
            regression_data=regression_data,
            population_size=request.population_size,
            num_generations=request.num_generations
        )
        
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO optimization_runs 
            (run_id, prompt_name, original_prompt, optimized_prompt, evolution_history, 
             training_examples_count, new_examples_count, regression_test_count,
             core_accuracy, new_accuracy, null_precision, regression_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, request.prompt_name, original_prompt, optimized_prompt,
              json.dumps([g.model_dump() for g in generation_history]),
              total_examples, len(new_data), len(regression_data),
              core_acc, new_acc, null_prec, reg_score))
        
        conn.commit()
        conn.close()
        
        update_last_optimization_time(request.prompt_name)
        
        logger.info(f"[{request.prompt_name}] Evolution complete: {run_id}")
        logger.info(f"[{request.prompt_name}] Regression score: {reg_score:.2%}")
        
        optimization_response = OptimizationResponse(
            run_id=run_id,
            prompt_name=request.prompt_name,
            original_prompt=original_prompt,
            optimized_prompt=optimized_prompt,
            all_generations=generation_history,
            final_best_fitness=generation_history[-1].best_fitness,
            core_accuracy=core_acc,
            new_accuracy=new_acc,
            null_precision=null_prec,
            regression_score=reg_score,
            training_examples_used=total_examples,
            new_examples_count=len(new_data),
            regression_test_count=len(regression_data),
            status="pending_approval"
        )
        
        if ENABLE_AUTO_UPDATE and FLOW_URL:
            logger.info(f"[{request.prompt_name}] Auto-update enabled, sending to flow: {FLOW_URL}")
            
            try:
                power_url = "https://55b9a4bdfd5ae1edb7f626e44eb0b6.d1.environment.api.powerplatform.com:443/powerautomate/automations/direct/workflows/a28a670b83244532ae1654659dae7f6b/triggers/manual/paths/invoke?api-version=1&sp=%2Ftriggers%2Fmanual%2Frun&sv=1.0&sig=MPAcNLM0srZn3UX2EUrnzJG74E9OJcWmodJVrDsMFf4"
                client = PromptUpdateClient(power_url)
                formatted_generations = client.format_generations_for_flow(generation_history)
                
                flow_result = send_optimization_to_flow(
                    flow_url=FLOW_URL,
                    run_id=run_id,
                    prompt_name=request.prompt_name,
                    original_prompt=original_prompt,
                    optimized_prompt=optimized_prompt,
                    all_generations=formatted_generations,
                    final_metrics={
                        "final_fitness": generation_history[-1].best_fitness,
                        "core_accuracy": core_acc,
                        "new_accuracy": new_acc,
                        "null_precision": null_prec,
                        "regression_score": reg_score
                    },
                    metadata={
                        "training_examples_used": total_examples,
                        "new_examples_count": len(new_data),
                        "regression_test_count": len(regression_data),
                        "population_size": request.population_size,
                        "num_generations": request.num_generations,
                        "use_incremental": request.use_incremental
                    }
                )
                
                if flow_result["status"] == "success":
                    logger.info(f"[{request.prompt_name}] Successfully sent to flow (status: {flow_result.get('status_code')})")
                else:
                    logger.warning(f"[{request.prompt_name}] Flow update failed: {flow_result.get('message', 'Unknown error')}")
                
                optimization_response.status = f"pending_approval (flow: {flow_result['status']})"
            
            except Exception as flow_error:
                logger.error(f"[{request.prompt_name}] Error sending to flow: {flow_error}")
                optimization_response.status = "pending_approval (flow_update_failed)"
        else:
            if not ENABLE_AUTO_UPDATE:
                logger.info(f"[{request.prompt_name}] Auto-update disabled")
            if not FLOW_URL:
                logger.warning(f"[{request.prompt_name}] FLOW_URL not configured")
        
        return optimization_response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Evolution error: {e}")
        raise HTTPException(500, str(e))


@app.post("/hitl-approval")
async def hitl_approval(request: HITLRequest):
    """Called by Power Automate after HITL approval"""
    langfuse.create_prompt(
        name=request.prompt_name,
        prompt=request.optimized_prompt,
        labels=["production"]
    )
    logger.info(f"[{request.prompt_name}] HITL approved, prompt updated in Langfuse")
    return {
        "status": "success",
        "prompt_name": request.prompt_name,
        "updated": True
    }


@app.post("/full-optimization")
async def full_optimization(prompt_name: str):
    """Full optimization pipeline: augment + optimize"""
    try:
        # Augmentation
        stats = await augment_training_data(
            prompt_name=prompt_name,
            lookback_days=7,
            max_examples=100,
            auto_label_ambiguous=True
        )
        
        message = f"[{prompt_name}] Added {stats['failed_labelable']} failures + {stats['regression_tests_added']} regression tests"
        if stats['needs_human_labeling'] > 0:
            message += f". {stats['needs_human_labeling']} need human labeling."
            logger.info(message)
            return {"status": "success", "statistics": stats, "message": message}
            
    except Exception as e:
        logger.error(f"[{prompt_name}] Augmentation error: {e}")
        raise HTTPException(500, str(e))
    
    try:
        # Optimization
        request = OptimizationRequest(prompt_name=prompt_name)
        
        run_id = f"gepa_{prompt_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        logger.info(f"[{prompt_name}] GEPA Evolution Run: {run_id}")
        
        original_prompt = await fetch_prompt(request.prompt_name, f"trace_{uuid.uuid4().hex[:8]}")
        
        core_data, new_data, regression_data = fetch_training_data_stratified(
            prompt_name=request.prompt_name,
            use_incremental=request.use_incremental
        )
        
        total_examples = len(core_data) + len(new_data) + len(regression_data)
        
        if total_examples < 5:
            raise HTTPException(400, f"[{prompt_name}] Need at least 5 training examples, found {total_examples}")
        
        logger.info(f"[{prompt_name}] Training data: {len(core_data)} core + {len(new_data)} new + {len(regression_data)} regression = {total_examples}")
        
        optimized_prompt, generation_history, core_acc, new_acc, null_prec, reg_score = await run_gepa_evolution(
            prompt_name=request.prompt_name,
            original_prompt=original_prompt,
            core_data=core_data,
            new_data=new_data,
            regression_data=regression_data,
            population_size=request.population_size,
            num_generations=request.num_generations
        )
        
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO optimization_runs 
            (run_id, prompt_name, original_prompt, optimized_prompt, evolution_history, 
             training_examples_count, new_examples_count, regression_test_count,
             core_accuracy, new_accuracy, null_precision, regression_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, request.prompt_name, original_prompt, optimized_prompt,
              json.dumps([g.model_dump() for g in generation_history]),
              total_examples, len(new_data), len(regression_data),
              core_acc, new_acc, null_prec, reg_score))
        
        conn.commit()
        conn.close()
        
        update_last_optimization_time(request.prompt_name)
        
        logger.info(f"[{prompt_name}] Evolution complete: {run_id}")
        
        optimization_response = OptimizationResponse(
            run_id=run_id,
            prompt_name=request.prompt_name,
            original_prompt=original_prompt,
            optimized_prompt=optimized_prompt,
            all_generations=generation_history,
            final_best_fitness=generation_history[-1].best_fitness,
            core_accuracy=core_acc,
            new_accuracy=new_acc,
            null_precision=null_prec,
            regression_score=reg_score,
            training_examples_used=total_examples,
            new_examples_count=len(new_data),
            regression_test_count=len(regression_data),
            status="pending_approval"
        )
        
        # ✅ Check if prompts are identical before sending to flow
        if optimized_prompt.strip() == original_prompt.strip():
            logger.info(f"[{prompt_name}] Optimized prompt is identical to original, skipping flow")
            optimization_response.status = "no_changes_needed"
        elif ENABLE_AUTO_UPDATE and FLOW_URL:
            logger.info(f"[{prompt_name}] Auto-update enabled, sending to flow")
            
            try:
                power_url = "https://55b9a4bdfd5ae1edb7f626e44eb0b6.d1.environment.api.powerplatform.com:443/powerautomate/automations/direct/workflows/a28a670b83244532ae1654659dae7f6b/triggers/manual/paths/invoke?api-version=1&sp=%2Ftriggers%2Fmanual%2Frun&sv=1.0&sig=MPAcNLM0srZn3UX2EUrnzJG74E9OJcWmodJVrDsMFf4"
                client = PromptUpdateClient(power_url)
                formatted_generations = client.format_generations_for_flow(generation_history)
                
                flow_result = send_optimization_to_flow(
                    flow_url=FLOW_URL,
                    run_id=run_id,
                    prompt_name=request.prompt_name,
                    original_prompt=original_prompt,
                    optimized_prompt=optimized_prompt,
                    all_generations=formatted_generations,
                    final_metrics={
                        "final_fitness": generation_history[-1].best_fitness,
                        "core_accuracy": core_acc,
                        "new_accuracy": new_acc,
                        "null_precision": null_prec,
                        "regression_score": reg_score
                    },
                    metadata={
                        "training_examples_used": total_examples,
                        "new_examples_count": len(new_data),
                        "regression_test_count": len(regression_data),
                        "population_size": request.population_size,
                        "num_generations": request.num_generations,
                        "use_incremental": request.use_incremental
                    }
                )
                
                if flow_result["status"] == "success":
                    logger.info(f"[{prompt_name}] Successfully sent to flow")
                    try:
                        fetched_prompt = await fetch_prompt(
                            request.prompt_name,
                            f"trace_verify_{uuid.uuid4().hex[:8]}"
                        )
                        logger.info(f"[{prompt_name}] Fetched old prompt after flow update for verification")
                        print(fetched_prompt)
                    except Exception as fetch_error:
                        logger.error(f"[{prompt_name}] Error fetching prompt after flow update: {fetch_error}")
                else:
                    logger.warning(f"[{prompt_name}] Flow update failed: {flow_result.get('message', 'Unknown error')}")
                
                optimization_response.status = f"pending_approval (flow: {flow_result['status']})"
            
            except Exception as flow_error:
                logger.error(f"[{prompt_name}] Error sending to flow: {flow_error}")
                optimization_response.status = "pending_approval (flow_update_failed)"
        
        return optimization_response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{prompt_name}] Evolution error: {e}")
        raise HTTPException(500, str(e))


@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "GEPA Evolutionary Optimization - CORRECTED VERSION",
        "version": "4.0.0",
        "description": "All bugs fixed: SQL errors, missing parameters, logic issues",
        "endpoints": {
            "log_interaction": "POST /log-interaction (requires prompt_name)",
            "augment_data": "POST /augment-training-data (requires prompt_name)",
            "add_training_data": "POST /add-training-data (requires prompt_name)",
            "add_core_example": "POST /add-core-example (requires prompt_name)",
            "view_training_data": "GET /view-training-data?prompt_name=X",
            "view_logs": "GET /view-interaction-logs?prompt_name=X",
            "needs_labeling": "GET /needs-labeling?prompt_name=X",
            "label_ambiguous": "POST /label-ambiguous",
            "optimize": "POST /trigger-optimization (requires prompt_name)",
            "full_optimize": "POST /full-optimization (requires prompt_name)",
            "approve": "POST /hitl-approval"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8050)