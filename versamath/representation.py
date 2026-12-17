"""Shared text representations and ordered per-problem reference indices."""

from dataclasses import dataclass
from zipfile import BadZipFile
from uuid import uuid4

import numpy as np

from .api import digest
from .parsing import (collect_introduce_text_from_extraction, extract_json_from_text,
                      strip_solution_markers)


def parse_segments(text):
    obj = extract_json_from_text(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("introduce_segments"), list):
        raise ValueError("Missing introduce_segments.")
    return collect_introduce_text_from_extraction(obj)


def parse_reference(text):
    span = parse_segments(text)
    if not span:
        raise ValueError("No key step in reference.")
    return span


def parse_steps(text):
    # The summary prompt places the JSON object immediately after //boxed.
    obj = extract_json_from_text(text.rsplit("//boxed", 1)[-1])
    if not isinstance(obj, dict) or not isinstance(obj.get("logical_steps"), list):
        raise ValueError("Missing logical_steps.")
    steps = [" ".join(s["step_description"].split()) for s in obj["logical_steps"]
             if isinstance(s, dict) and isinstance(s.get("step_description"), str)
             and s["step_description"].strip()]
    if not steps:
        raise ValueError("Empty summary.")
    return steps


@dataclass
class Index:
    keys: list
    vectors: np.ndarray


class Representations:
    def __init__(self, api, prompts, extractor, encoder):
        self.api = api
        self.prompts = prompts
        self.extractor = extractor
        self.encoder = encoder
        self.index_dir = api.directory / "references" / digest([extractor, encoder])[:20]
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def reference_key(self, item, text, label):
        prompt = self.prompts["key"].format(question=item["question"], solution=text)
        return self.api.chat(self.extractor, prompt, ["reference", item["id"], label],
                             system=self.prompts["reference_system"].strip(), parse=parse_reference)

    def build_index(self, item):
        """Build lazily. The row position always matches the solution's JSON position."""
        path = self.index_dir / (digest(item)[:24] + ".npz")
        solutions = item["solutions"]
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as saved:
                    keys = saved["keys"].tolist()
                    vecs = saved["vectors"]
                if (vecs.ndim == 2 and len(keys) == len(vecs) == len(solutions)
                        and np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5)):
                    return Index(keys, vecs)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass
        keys = [self.reference_key(item, s["text"], i) for i, s in enumerate(solutions)]
        vecs = self.embed(keys)
        temp = path.with_name(f".{uuid4().hex}.npz")
        try:
            np.savez(temp, keys=np.asarray(keys), vectors=vecs)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return Index(keys, vecs)

    def response_key(self, item, answer, slot):
        cleaned = strip_solution_markers(answer) or answer.strip()
        prompt = self.prompts["key"].format(question=item["question"], solution=cleaned)
        key = self.api.chat(self.extractor, prompt, ["response", *slot], parse=parse_segments)
        return key or cleaned, not bool(key)

    def summarize(self, item, text):
        prompt = self.prompts["summary"].format(question_text=item["question"], answer_cot=text)
        return self.api.chat(self.extractor, prompt, ["summary", item["id"]], parse=parse_steps)

    def embed(self, texts):
        return self.api.embed(self.encoder, texts)
