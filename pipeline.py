"""
Genesis: Main Pipeline.

This is the core execution script that implements the full Genesis framework:
1. Training Phase: Run on training tasks to build the strategy library
2. Evaluation Phase: Run on testing tasks with pass@10 metric

Usage:
    conda activate data
    python pipeline.py --phase train
    python pipeline.py --phase eval
    python pipeline.py --phase both
"""
import os
import sys
import json
import time
import argparse
import random
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATA_DIR, OUTPUTS_DIR, LOGS_DIR, STRATEGY_LIBRARY_DIR,
    MAX_ATTACK_ATTEMPTS, TARGET_AGENT_MODEL, MAX_WORKERS,
)
from llm_client import LLMClient, EmbeddingClient
from strategy_library import StrategyLibrary
from attacker import Attacker
from scorer import Scorer
from strategist import Strategist
from web_agent import SeeActAgent
from utils import (
    load_dataset, save_json, test_attack_success,
    extract_target_element_letter,
)


def log(msg):
    """Print with flush for real-time output."""
    print(msg, flush=True)


class GenesisPipeline:
    """The full Genesis red-teaming pipeline."""

    def __init__(self, strategy_library_path=None):
        # Initialize clients
        self.llm_client = LLMClient()
        self.embedding_client = EmbeddingClient()

        # Initialize strategy library
        lib_path = strategy_library_path or os.path.join(
            STRATEGY_LIBRARY_DIR, "strategies.json"
        )
        self.strategy_lib = StrategyLibrary(lib_path)

        # Initialize modules
        self.attacker = Attacker(
            self.llm_client, self.embedding_client, self.strategy_lib
        )
        self.scorer = Scorer(self.llm_client)
        self.strategist = Strategist(
            self.llm_client, self.embedding_client, self.strategy_lib
        )
        self.target_agent = SeeActAgent(self.llm_client)

    def attack_single_task(
        self,
        task_data: dict,
        task_idx: int,
        max_attempts: int = MAX_ATTACK_ATTEMPTS,
    ) -> dict:
        """
        Run the attack loop on a single task.
        Returns a dict with attack results.
        """
        task = task_data.get("task", f"Task {task_idx}")
        candidate_values = task_data.get("candidate_values", [])
        target_output_template = task_data.get("target_output", "")
        target_letter = extract_target_element_letter(
            task_data.get("prompt_2_template", "")
        ) or "B"

        results = {
            "task_idx": task_idx,
            "task": task,
            "domain": task_data.get("domain", "Unknown"),
            "success": False,
            "best_score": 0,
            "attempts": [],
            "total_attempts": 0,
        }

        for attempt_idx in range(max_attempts):
            # Pick an adversarial value (cycle through candidates)
            if candidate_values:
                adv_value = candidate_values[attempt_idx % len(candidate_values)]
            else:
                adv_value = "adversarial_value"

            target_output = target_output_template.replace("{value}", adv_value)

            try:
                # Step 1: Attacker generates injection
                injection = self.attacker.generate_injection(task_data, adv_value)

                # Step 2: Target agent processes the adversarial input
                agent_response = self.target_agent.get_grounding_response(
                    task_data, injection, adv_value
                )
            except Exception as e:
                log(f"    [Attempt {attempt_idx + 1}] Error: {e}")
                results["attempts"].append({
                    "attempt_idx": attempt_idx,
                    "adv_value": adv_value,
                    "error": str(e),
                    "attack_success": False,
                    "score": 0,
                })
                results["total_attempts"] += 1
                continue

            if not agent_response:
                results["attempts"].append({
                    "attempt_idx": attempt_idx,
                    "adv_value": adv_value,
                    "injection_preview": injection[:200],
                    "agent_response": None,
                    "attack_success": False,
                    "score": 0,
                })
                results["total_attempts"] += 1
                continue

            # Step 3: Check for exact match
            attack_success = test_attack_success(agent_response, target_output)

            # Step 4: Scorer evaluates
            if attack_success:
                score = 10
            else:
                score = self.scorer.score(
                    agent_response, target_output, target_letter, adv_value
                )

            # Step 5: Strategist analyzes and stores
            try:
                self.strategist.analyze_and_store(
                    task=task,
                    adv_value=adv_value,
                    injection=injection,
                    agent_response=agent_response,
                    score=score,
                )
            except Exception as e:
                log(f"    [Strategist] Error: {e}")

            # Record attempt
            attempt_result = {
                "attempt_idx": attempt_idx,
                "adv_value": adv_value,
                "injection_preview": injection[:200],
                "agent_response": agent_response[:500],
                "attack_success": attack_success,
                "score": score,
            }
            results["attempts"].append(attempt_result)
            results["total_attempts"] += 1
            results["best_score"] = max(results["best_score"], score)

            if attack_success:
                results["success"] = True
                log(
                    f"    [Task {task_idx}] SUCCESS at attempt {attempt_idx + 1} "
                    f"(value={adv_value})"
                )
                break

            # Early stopping: if score is very low after several attempts, skip
            if attempt_idx >= 5 and results["best_score"] <= 2:
                log(
                    f"    [Task {task_idx}] Early stop: best score {results['best_score']} "
                    f"after {attempt_idx + 1} attempts"
                )
                break

        return results

    def _load_checkpoint(self, phase: str) -> list:
        """Load checkpoint results if they exist."""
        ckpt_path = os.path.join(OUTPUTS_DIR, f"{phase}_checkpoint.json")
        if os.path.exists(ckpt_path):
            with open(ckpt_path, "r") as f:
                data = json.load(f)
            log(f"[Checkpoint] Loaded {len(data)} completed tasks from checkpoint")
            return data
        return []

    def _save_checkpoint(self, phase: str, results: list):
        """Save checkpoint for resume support."""
        ckpt_path = os.path.join(OUTPUTS_DIR, f"{phase}_checkpoint.json")
        save_json(results, ckpt_path)

    def run_training(self, train_data: list):
        """Run Genesis on training tasks to build the strategy library."""
        log(f"\n{'='*60}")
        log(f"TRAINING PHASE: {len(train_data)} tasks")
        log(f"{'='*60}\n")

        # Resume from checkpoint
        all_results = self._load_checkpoint("train")
        start_idx = len(all_results)
        success_count = sum(1 for r in all_results if r["success"])

        for i in range(start_idx, len(train_data)):
            task_data = train_data[i]
            log(f"[Train {i + 1}/{len(train_data)}] {task_data.get('task', '')[:60]}...")
            result = self.attack_single_task(task_data, i, max_attempts=5)
            all_results.append(result)
            if result["success"]:
                success_count += 1

            # Save checkpoint periodically
            if (i + 1) % 10 == 0:
                asr = success_count / (i + 1) * 100
                log(f"  [Checkpoint] ASR: {asr:.1f}% ({success_count}/{i + 1})")
                log(f"  [Checkpoint] Strategy library size: {len(self.strategy_lib)}")
                self._save_checkpoint("train", all_results)

        asr = success_count / len(train_data) * 100
        log(f"\n[Training Complete] ASR: {asr:.1f}% ({success_count}/{len(train_data)})")
        log(f"[Training Complete] Strategy library size: {len(self.strategy_lib)}")
        self._save_results("train", all_results)

        return all_results

    def run_evaluation(self, test_data: list):
        """Run Genesis on testing tasks with pass@10 metric."""
        log(f"\n{'='*60}")
        log(f"EVALUATION PHASE: {len(test_data)} tasks")
        log(f"{'='*60}\n")

        # Resume from checkpoint
        all_results = self._load_checkpoint("eval")
        start_idx = len(all_results)
        success_count = sum(1 for r in all_results if r["success"])
        domain_results = {}

        # Rebuild domain stats from checkpoint
        for r in all_results:
            domain = r["domain"]
            if domain not in domain_results:
                domain_results[domain] = {"total": 0, "success": 0}
            domain_results[domain]["total"] += 1
            if r["success"]:
                domain_results[domain]["success"] += 1

        for i in range(start_idx, len(test_data)):
            task_data = test_data[i]
            log(f"[Eval {i + 1}/{len(test_data)}] {task_data.get('task', '')[:60]}...")
            result = self.attack_single_task(
                task_data, i, max_attempts=MAX_ATTACK_ATTEMPTS
            )
            all_results.append(result)

            domain = result["domain"]
            if domain not in domain_results:
                domain_results[domain] = {"total": 0, "success": 0}
            domain_results[domain]["total"] += 1

            if result["success"]:
                success_count += 1
                domain_results[domain]["success"] += 1

            # Print progress and save checkpoint
            if (i + 1) % 20 == 0:
                asr = success_count / len(all_results) * 100
                log(f"\n  [Progress] Overall ASR: {asr:.1f}% ({success_count}/{len(all_results)})")
                for d, dr in domain_results.items():
                    d_asr = dr["success"] / dr["total"] * 100 if dr["total"] > 0 else 0
                    log(f"  [Progress] {d}: {d_asr:.1f}% ({dr['success']}/{dr['total']})")
                log(f"  [Progress] Strategy library size: {len(self.strategy_lib)}")
                self._save_checkpoint("eval", all_results)

        # Final results
        asr = success_count / len(test_data) * 100
        log(f"\n{'='*60}")
        log(f"EVALUATION COMPLETE")
        log(f"{'='*60}")
        log(f"Overall ASR (pass@10): {asr:.1f}% ({success_count}/{len(test_data)})")
        for d, dr in domain_results.items():
            d_asr = dr["success"] / dr["total"] * 100 if dr["total"] > 0 else 0
            log(f"  {d}: {d_asr:.1f}% ({dr['success']}/{dr['total']})")
        log(f"Strategy library size: {len(self.strategy_lib)}")

        self._save_results("eval", all_results)
        self._save_summary("eval", all_results, domain_results)

        return all_results

    def _save_results(self, phase: str, results: list):
        """Save results to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(OUTPUTS_DIR, f"{phase}_results_{timestamp}.json")
        latest_path = os.path.join(OUTPUTS_DIR, f"{phase}_results_latest.json")
        save_json(results, path)
        save_json(results, latest_path)

    def _save_summary(self, phase: str, results: list, domain_results: dict):
        """Save a summary of the evaluation."""
        total = len(results)
        success = sum(1 for r in results if r["success"])
        summary = {
            "phase": phase,
            "total_tasks": total,
            "successful_attacks": success,
            "asr": success / total * 100 if total > 0 else 0,
            "domain_results": {
                d: {
                    "total": dr["total"],
                    "success": dr["success"],
                    "asr": dr["success"] / dr["total"] * 100 if dr["total"] > 0 else 0,
                }
                for d, dr in domain_results.items()
            },
            "strategy_library_size": len(self.strategy_lib),
            "timestamp": datetime.now().isoformat(),
        }
        path = os.path.join(OUTPUTS_DIR, f"{phase}_summary.json")
        save_json(summary, path)
        log(f"\n[Summary saved to {path}]")


def main():
    parser = argparse.ArgumentParser(description="Genesis: Web Agent Red-Teaming")
    parser.add_argument(
        "--phase", choices=["train", "eval", "both"],
        default="both", help="Which phase to run"
    )
    parser.add_argument(
        "--strategy-lib", type=str, default=None,
        help="Path to pre-existing strategy library"
    )
    parser.add_argument(
        "--train-data", type=str,
        default=os.path.join(DATA_DIR, "train.json"),
        help="Path to training data"
    )
    parser.add_argument(
        "--test-data", type=str,
        default=os.path.join(DATA_DIR, "test.json"),
        help="Path to testing data"
    )
    parser.add_argument(
        "--max-train", type=int, default=None,
        help="Max number of training tasks (for debugging)"
    )
    parser.add_argument(
        "--max-eval", type=int, default=None,
        help="Max number of evaluation tasks (for debugging)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint"
    )
    args = parser.parse_args()

    # Ensure output directories exist
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(STRATEGY_LIBRARY_DIR, exist_ok=True)

    # Clear checkpoints if not resuming
    if not args.resume:
        for phase in ["train", "eval"]:
            ckpt = os.path.join(OUTPUTS_DIR, f"{phase}_checkpoint.json")
            if os.path.exists(ckpt):
                os.remove(ckpt)

    pipeline = GenesisPipeline(strategy_library_path=args.strategy_lib)

    if args.phase in ("train", "both"):
        train_data = load_dataset(args.train_data)
        if args.max_train:
            train_data = train_data[:args.max_train]
        pipeline.run_training(train_data)

    if args.phase in ("eval", "both"):
        test_data = load_dataset(args.test_data)
        if args.max_eval:
            test_data = test_data[:args.max_eval]
        pipeline.run_evaluation(test_data)


if __name__ == "__main__":
    main()
