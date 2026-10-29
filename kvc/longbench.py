"""LongBench prompts and metrics"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path

from rouge import Rouge
from thefuzz import fuzz

HERE = Path(__file__).parent
PROMPTS = json.loads((HERE / "dataset2prompt.json").read_text())
MAXGEN = json.loads((HERE / "dataset2maxlen.json").read_text())
NO_CHAT = {"trec", "triviaqa", "samsum", "lcc"}
FIRST_LINE = {"trec", "triviaqa", "samsum"}
PUNCT = set(string.punctuation)


def load_task(data_dir, task):
    with open(Path(data_dir) / f"{task}.jsonl") as f:
        return [json.loads(line) for line in f]


def build_input_ids(tokenizer, task, obj, max_len):
    prompt = PROMPTS[task].format(**obj)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_len:
        half = max_len // 2
        prompt = (tokenizer.decode(ids[:half], skip_special_tokens=True)
                  + tokenizer.decode(ids[-half:], skip_special_tokens=True))
    if task not in NO_CHAT and tokenizer.chat_template:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True)
        return tokenizer(text, add_special_tokens=False).input_ids
    return tokenizer(prompt, add_special_tokens=True).input_ids


def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def retrieval_score(prediction, ground_truth, **kwargs):
    ground_truth_id = re.findall(r"Paragraph (\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for n in numbers if str(n) == str(ground_truth_id))
    return 0.0 if len(numbers) == 0 else right_num / len(numbers)


def code_sim_score(prediction, ground_truth, **kwargs):
    all_lines = prediction.lstrip("\n").split("\n")
    prediction = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            prediction = line
            break
    return fuzz.ratio(prediction, ground_truth) / 100


def classification_score(prediction, ground_truth, **kwargs):
    em_match_list = [c for c in kwargs["all_classes"] if c in prediction]
    # same quirk as official scorer
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    return 1.0 / len(em_match_list) if ground_truth in em_match_list else 0.0


def rouge_score(prediction, ground_truth, **kwargs):
    try:
        scores = Rouge().get_scores([prediction], [ground_truth], avg=True)
    except Exception:
        return 0.0
    return scores["rouge-l"]["f"]


def qa_f1_score(prediction, ground_truth, **kwargs):
    pred, gold = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    num_same = sum((Counter(pred) & Counter(gold)).values())
    if num_same == 0:
        return 0
    precision, recall = num_same / len(pred), num_same / len(gold)
    return 2 * precision * recall / (precision + recall)


METRIC = {
    "qasper": qa_f1_score, "hotpotqa": qa_f1_score, "multifieldqa_en": qa_f1_score,
    "2wikimqa": qa_f1_score, "triviaqa": qa_f1_score, "gov_report": rouge_score,
    "samsum": rouge_score, "trec": classification_score,
    "passage_retrieval_en": retrieval_score, "lcc": code_sim_score,
}


def score_example(task, prediction, answers, all_classes):
    if task in FIRST_LINE:
        prediction = prediction.lstrip("\n").split("\n")[0]
    return max(METRIC[task](prediction, gt, all_classes=all_classes) for gt in answers)
