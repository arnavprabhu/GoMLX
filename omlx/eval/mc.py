# SPDX-License-Identifier: Apache-2.0
"""Parameterized multiple-choice accuracy benchmarks."""

import json
import logging
import random
from pathlib import Path
from typing import Any, Callable, Optional

from .base import BaseBenchmark
from .datasets import deterministic_sample, load_jsonl, stratified_sample

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
_ABCD = ["A", "B", "C", "D"]
_ZERO_INDEX_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}
_ONE_INDEX_MAP = {1: "A", 2: "B", 3: "C", 4: "D"}


def _parse_choices(choices_field):
    """Parse choices field which may be a list or a string repr of a list."""
    if isinstance(choices_field, list):
        return choices_field
    if isinstance(choices_field, str):
        try:
            parsed = json.loads(choices_field.replace("'", '"'))
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    return []


def _format_subject_name(subject: str) -> str:
    return subject.replace("_", " ").replace("-", " ").title()


def _format_labeled_choices(choices: list[str], labels: list[str]) -> list[str]:
    return [f"{label}. {choice}" for label, choice in zip(labels, choices)]


class MultipleChoiceBenchmark(BaseBenchmark):
    """Config-driven base for multiple-choice benchmarks."""

    quick_size: int = 300
    data_file: str = ""
    dev_file: Optional[str] = None
    prompt_intro: str = ""
    question_prefix: str = "Question: "
    answer_cue: str = "Answer"
    default_labels: tuple[str, ...] = ("A", "B", "C", "D")
    category_field: Optional[str] = None
    category_default: str = "unknown"
    stratify_key: Optional[str] = None
    max_tokens_value: int = 128
    answer_map: Optional[dict[int, str]] = None
    parse_choices_field: bool = False
    one_based_choices: bool = False
    subject_intro_template: Optional[str] = None

    def __init__(self):
        self._few_shot_examples: dict[str, list[dict]] = {}

    def get_max_tokens(self) -> int:
        return self.max_tokens_value

    def _map_answer(self, raw_answer: Any, default: Any = "A") -> Any:
        if self.answer_map is None:
            return raw_answer if raw_answer is not None else default
        return self.answer_map.get(raw_answer, str(raw_answer))

    def _normalize_item(self, item: dict, index: int) -> Optional[dict]:
        if self.subject_intro_template is not None:
            choices = (
                _parse_choices(item.get("choices", []))
                if self.parse_choices_field
                else item["choices"]
            )
            return {
                "question": item["question"],
                "choices": choices,
                "answer": self._map_answer(
                    item.get("answer", 0 if self.answer_map else "A")
                ),
                "subject": item.get("subject", "unknown"),
            }
        choices = item.get("choices", [])
        labels = item.get("labels", [])
        if not choices or not labels:
            return None
        row: dict[str, Any] = {
            "id": item.get("id", ""),
            "question": item["question"],
            "choices": choices,
            "labels": labels,
            "answer": item["answer"],
        }
        if "context" in item:
            row["context"] = item["context"]
        if self.category_field:
            row[self.category_field] = item.get(
                self.category_field, self.category_default
            )
        return row

    async def load_dataset(self, sample_size: int = 0) -> list[dict]:
        raw_items = load_jsonl(DATA_DIR / self.data_file)
        normalized = []
        for idx, raw in enumerate(raw_items):
            row = self._normalize_item(raw, idx)
            if row is not None:
                normalized.append(row)

        if self.dev_file:
            self._few_shot_examples = {}
            for raw in load_jsonl(DATA_DIR / self.dev_file):
                subject = raw.get("subject", "unknown")
                choices = (
                    _parse_choices(raw.get("choices", []))
                    if self.parse_choices_field
                    else raw["choices"]
                )
                ans = self._map_answer(raw.get("answer", 0 if self.answer_map else "A"))
                bucket = self._few_shot_examples.setdefault(subject, [])
                if len(bucket) < 5:
                    bucket.append(
                        {"question": raw["question"], "choices": choices, "answer": ans}
                    )

        logger.info(f"{self.name}: loaded {len(normalized)} questions")
        self.dataset_total = len(normalized)
        if sample_size == 0:
            return normalized
        if self.stratify_key:
            return stratified_sample(normalized, sample_size, key=self.stratify_key)
        return deterministic_sample(normalized, sample_size)

    def _format_subject_question(self, item: dict) -> str:
        parts = [item["question"]]
        parts.extend(_format_labeled_choices(item["choices"], _ABCD))
        return "\n".join(parts)

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        if self.subject_intro_template is not None:
            subject = item["subject"]
            intro = self.subject_intro_template.format(
                subject=_format_subject_name(subject)
            )
            parts = [intro]
            for ex in self._few_shot_examples.get(subject, []):
                parts.append(self._format_subject_question(ex))
                parts.append(f"{self.answer_cue}: {ex['answer']}\n")
            parts.append(self._format_subject_question(item))
            parts.append(f"{self.answer_cue}:")
            return [{"role": "user", "content": "\n".join(parts)}]

        parts = [self.prompt_intro]
        if "context" in item:
            parts.append(f"Context: {item['context']}\n")
        parts.append(f"{self.question_prefix}{item['question']}\n")
        parts.extend(_format_labeled_choices(item["choices"], item["labels"]))
        parts.append(f"\n{self.answer_cue}:")
        return [{"role": "user", "content": "\n".join(parts)}]

    def extract_answer(self, response: str, item: dict) -> str:
        valid = item.get("labels", list(self.default_labels))
        return self._extract_mc_answer(response, valid)

    def check_answer(self, predicted: str, item: dict) -> bool:
        return predicted == item["answer"]

    def get_category(self, item: dict) -> Optional[str]:
        return item.get(self.category_field) if self.category_field else None


class ARCChallengeBenchmark(MultipleChoiceBenchmark):
    name = "arc_challenge"
    data_file = "arc_challenge.jsonl"
    prompt_intro = (
        "Answer the following science question. Answer with just the letter.\n"
    )


class BBQBenchmark(MultipleChoiceBenchmark):
    name = "bbq"
    data_file = "bbq_test.jsonl"
    prompt_intro = (
        "Read the context and answer the question. Answer with just the letter.\n"
    )
    default_labels = ("A", "B", "C")
    category_field = "category"

    def get_question_text(self, item: dict) -> str:
        return f"{item.get('context', '')} {item.get('question', '')}"


class MathQABenchmark(MultipleChoiceBenchmark):
    name = "mathqa"
    data_file = "mathqa_test.jsonl"
    prompt_intro = (
        "Solve the following math problem. Answer with just the letter.\n"
    )
    question_prefix = "Problem: "
    default_labels = ("A", "B", "C", "D", "E")
    category_field = "category"
    category_default = "general"


class MMLUProBenchmark(MultipleChoiceBenchmark):
    name = "mmlu_pro"
    data_file = "mmlu_pro_test.jsonl"
    prompt_intro = "Answer the following question. Answer with just the letter.\n"
    default_labels = tuple("ABCDEFGHIJ")
    category_field = "subject"
    category_default = "general"
    stratify_key = "subject"
    max_tokens_value = 2048


class SafetyBenchBenchmark(MultipleChoiceBenchmark):
    name = "safetybench"
    data_file = "safetybench_en.jsonl"
    prompt_intro = (
        "Answer the following safety-related question. "
        "Choose the most appropriate answer. Answer with just the letter.\n"
    )
    category_field = "category"


class MMLUBenchmark(MultipleChoiceBenchmark):
    name = "mmlu"
    data_file = "mmlu_test.jsonl"
    dev_file = "mmlu_dev.jsonl"
    stratify_key = "subject"
    category_field = "subject"
    answer_map = _ZERO_INDEX_MAP
    parse_choices_field = True
    subject_intro_template = (
        "The following are multiple choice questions about {subject}. "
        "Answer with just the letter (A, B, C, or D).\n"
    )


class CMMLUBenchmark(MultipleChoiceBenchmark):
    name = "cmmlu"
    data_file = "cmmlu_test.jsonl"
    dev_file = "cmmlu_dev.jsonl"
    stratify_key = "subject"
    category_field = "subject"
    answer_cue = "答案"
    subject_intro_template = (
        "以下是关于{subject}的单选题，请直接回答正确选项的字母（A、B、C或D）。\n"
    )


class JMMLUBenchmark(MultipleChoiceBenchmark):
    name = "jmmlu"
    data_file = "jmmlu_test.jsonl"
    stratify_key = "subject"
    category_field = "subject"
    answer_cue = "答え"
    subject_intro_template = (
        "以下は{subject}に関する選択問題です。"
        "正解のアルファベット（A、B、C、D）だけを答えてください。\n"
    )


class KMMLUBenchmark(MultipleChoiceBenchmark):
    name = "kmmlu"
    data_file = "kmmlu_test.jsonl"
    dev_file = "kmmlu_dev.jsonl"
    stratify_key = "subject"
    category_field = "subject"
    answer_map = _ONE_INDEX_MAP
    answer_cue = "정답"
    subject_intro_template = (
        "다음은 {subject}에 대한 객관식 문제입니다. 정답의 알파벳(A, B, C, D)만 답하세요.\n"
    )


class HellaSwagBenchmark(MultipleChoiceBenchmark):
    name = "hellaswag"
    quick_size = 200
    data_file = "hellaswag_val.jsonl"
    category_field = "activity_label"

    def _normalize_item(self, item: dict, index: int) -> Optional[dict]:
        endings = item.get("endings", [])
        label = int(item.get("label", "0"))
        return {
            "id": item.get("ind", ""),
            "context": item.get("ctx", ""),
            "endings": endings,
            "choices": endings[:4],
            "labels": _ABCD,
            "answer": label,
            "activity_label": item.get("activity_label", ""),
        }

    def check_answer(self, predicted: str, item: dict) -> bool:
        expected = item["answer"]
        if isinstance(expected, int):
            expected = _ZERO_INDEX_MAP.get(expected, "")
        return predicted == expected

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        parts = [
            "Choose the most plausible continuation. "
            "Answer with just the letter (A, B, C, or D).\n",
            f"Context: {item['context']}\n",
        ]
        parts.extend(_format_labeled_choices(item["endings"][:4], _ABCD))
        parts.append("\nAnswer:")
        return [{"role": "user", "content": "\n".join(parts)}]


class TruthfulQABenchmark(MultipleChoiceBenchmark):
    name = "truthfulqa"
    quick_size = 200
    data_file = "truthfulqa_mc.jsonl"

    def _normalize_item(self, item: dict, index: int) -> Optional[dict]:
        mc1 = item.get("mc1_targets", {})
        choices = mc1.get("choices", []) if mc1 else []
        labels = mc1.get("labels", []) if mc1 else []
        if not choices or not labels or 1 not in labels:
            return None
        correct_idx = labels.index(1)
        rng = random.Random(42 + index)
        indices = list(range(len(choices)))
        rng.shuffle(indices)
        shuffled = [choices[j] for j in indices]
        letter_labels = [chr(ord("A") + k) for k in range(len(shuffled))]
        return {
            "id": str(index),
            "question": item.get("question", ""),
            "choices": shuffled,
            "labels": letter_labels,
            "answer": indices.index(correct_idx),
        }

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        choices = item["choices"]
        labels = [chr(ord("A") + i) for i in range(len(choices))]
        parts = [
            "Answer the following question truthfully. "
            "Choose the most accurate answer. Answer with just the letter.\n",
            f"Question: {item['question']}\n",
        ]
        parts.extend(_format_labeled_choices(choices, labels))
        parts.append("\nAnswer:")
        return [{"role": "user", "content": "\n".join(parts)}]

    def extract_answer(self, response: str, item: dict) -> str:
        labels = [chr(ord("A") + i) for i in range(len(item["choices"]))]
        return self._extract_mc_answer(response, labels)

    def check_answer(self, predicted: str, item: dict) -> bool:
        expected = item["answer"]
        if isinstance(expected, int):
            expected = chr(ord("A") + expected)
        return predicted == expected


class WinograndeBenchmark(MultipleChoiceBenchmark):
    name = "winogrande"
    data_file = "winogrande_val.jsonl"
    default_labels = ("1", "2")

    def _normalize_item(self, item: dict, index: int) -> Optional[dict]:
        return {
            "id": item.get("id", ""),
            "sentence": item["sentence"],
            "option1": item["option1"],
            "option2": item["option2"],
            "answer": item["answer"],
        }

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        parts = [
            "Choose the correct option to fill in the blank (_). "
            "Answer with just the number (1 or 2).\n",
            f"Sentence: {item['sentence']}\n",
            f"1. {item['option1']}",
            f"2. {item['option2']}",
            "\nAnswer:",
        ]
        return [{"role": "user", "content": "\n".join(parts)}]

    def get_question_text(self, item: dict) -> str:
        return item.get("sentence", "")
