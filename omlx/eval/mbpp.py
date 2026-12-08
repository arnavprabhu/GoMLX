# SPDX-License-Identifier: Apache-2.0
"""MBPP (Mostly Basic Python Problems) benchmark.

Tests code generation with natural language descriptions and assertion tests.
Dataset bundled from google-research-datasets/mbpp (full test) on HuggingFace.
500 problems with assert-based test cases.

SECURITY NOTE: This benchmark executes model-generated code on the local
machine. Mitigations: subprocess with timeout, memory limits, temp file cleanup.
"""

import logging
import tempfile
from pathlib import Path

from .base import BaseBenchmark
from .datasets import deterministic_sample, load_jsonl
from .sandbox import extract_python_code, run_sandboxed_python

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"

EXEC_TIMEOUT_SECONDS = 15
EXEC_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024

_extract_code = extract_python_code


def _execute_with_tests(code: str, test_list: list[str], setup_code: str = "") -> tuple[bool, str]:
    """Execute generated code with assertion-based test cases."""
    script = f"{setup_code}\n{code}\n" + "\n".join(test_list) + "\n"
    _, ok, err = run_sandboxed_python(
        script, timeout=EXEC_TIMEOUT_SECONDS, memory_limit_bytes=EXEC_MEMORY_LIMIT_BYTES
    )
    return ok, err


class MBPPBenchmark(BaseBenchmark):
    """MBPP: code generation with assertion-based test verification."""

    name = "mbpp"
    quick_size = 200
    auto_detect_thinking = False
    blocking_scoring = True
    expected_label = "(test cases)"
    predicted_max_chars = 200

    async def load_dataset(self, sample_size: int = 0) -> list[dict]:
        """Load MBPP from bundled data."""
        items = load_jsonl(DATA_DIR / "mbpp.jsonl")

        normalized = []
        for item in items:
            test_list = item.get("test_list", [])
            if not test_list:
                continue
            normalized.append({
                "id": str(item["task_id"]),
                "prompt": item["prompt"],
                "test_list": test_list,
                "test_setup_code": item.get("test_setup_code", ""),
                "question": item["prompt"],
            })

        logger.info(f"MBPP: loaded {len(normalized)} problems")

        self.dataset_total = len(normalized)
        if sample_size == 0:
            return normalized

        return deterministic_sample(normalized, sample_size)

    def get_max_tokens(self) -> int:
        return 2048

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        """Format as a code generation prompt with test cases for function name."""
        prompt = item["prompt"]
        tests = item.get("test_list", [])
        test_str = "\n".join(tests[:3])
        content = (
            "Write a Python function to solve the following problem. "
            "Provide only the complete function implementation, no explanations.\n\n"
            f"Problem: {prompt}\n\n"
            f"Test cases:\n{test_str}\n\n"
            "Solution:"
        )
        return [{"role": "user", "content": content}]

    def extract_answer(self, response: str, item: dict) -> str:
        return self._extract_last_code_block(response)

    def check_answer(self, predicted: str, item: dict) -> bool:
        if not predicted.strip():
            return False

        passed, error = _execute_with_tests(
            predicted,
            item["test_list"],
            item.get("test_setup_code", ""),
        )
        return passed
