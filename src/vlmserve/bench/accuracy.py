"""Accuracy check as in FlexGen's Table 5: does a configuration change the model's answers?

    LAMBADA      last-word prediction; score = share of passages whose last word greedy decoding gets exactly right
    WikiText-2   perplexity on 512-token windows (each starting with BOS), per token and per word

Only compression (4/8-bit) can change accuracy: streaming moves weights but does the same arithmetic.
"""
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from ..engines import Engine


class AccuracyBenchmark:
    def __init__(self, engine: Engine, data_dir: Path = Path("data")):
        self.engine, self.data_dir = engine, data_dir
        self.tokenizer = engine.processor.tokenizer
        self.bos = torch.tensor([[self.tokenizer.bos_token_id]])          # the tokenizer does not add Gemma's BOS

    def lambada(self) -> list[str]:
        path = hf_hub_download("EleutherAI/lambada_openai", "data/lambada_test.jsonl", repo_type="dataset",
                               local_dir=self.data_dir)
        return [json.loads(line)["text"] for line in open(path)]

    def wikitext(self) -> str:
        import pyarrow.parquet
        path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                               repo_type="dataset", local_dir=self.data_dir)
        return "".join(pyarrow.parquet.read_table(path).column("text").to_pylist())

    def _logits(self, ids):
        return self.engine.model(input_ids=ids.to(self.engine.device)).logits[0]

    @torch.inference_mode()
    def lambada_accuracy(self, passages) -> float:
        correct = 0
        for text in passages:
            context, word = text.rsplit(" ", 1)
            context_ids = torch.cat([self.bos, self.tokenizer(context, add_special_tokens=False, return_tensors="pt").input_ids], 1)
            target = self.tokenizer(" " + word, add_special_tokens=False, return_tensors="pt").input_ids
            logits = self._logits(torch.cat([context_ids, target], dim=1))
            predicted = logits[context_ids.shape[1] - 1: -1].argmax(dim=-1).cpu()   # prediction for token k sits before it
            correct += bool((predicted == target[0]).all())
        return correct / len(passages)

    @torch.inference_mode()
    def wikitext_perplexity(self, text: str, window: int = 512):
        body = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        nll, tokens = 0.0, 0
        for start in range(0, len(body), window):
            chunk = body[start:start + window]
            ids = torch.cat([self.bos[0], chunk]).unsqueeze(0)
            logits = self._logits(ids)[:-1].float()
            nll += F.cross_entropy(logits, ids[0, 1:].to(logits.device), reduction="sum").item()
            tokens += len(chunk)
        return math.exp(nll / tokens), math.exp(nll / len(text.split())), tokens

    def run(self, out: Path, limit: int | None = None, window: int = 512) -> Path:
        passages = self.lambada()[:limit]
        wiki = self.wikitext()[:limit * 1000 if limit else None]
        rows, start = [], time.time()
        acc = self.lambada_accuracy(passages)
        rows.append({"task": "lambada", "metric": "accuracy", "value": round(acc, 4), "examples": len(passages),
                     "seconds": round(time.time() - start, 1)})
        print(f"LAMBADA accuracy {acc:.4f} on {len(passages)} passages", flush=True)
        start = time.time()
        per_token, per_word, tokens = self.wikitext_perplexity(wiki, window)
        seconds = round(time.time() - start, 1)
        rows += [{"task": "wikitext2", "metric": "perplexity_per_token", "value": round(per_token, 3), "examples": tokens, "seconds": seconds},
                 {"task": "wikitext2", "metric": "perplexity_per_word", "value": round(per_word, 3), "examples": len(wiki.split()), "seconds": seconds}]
        print(f"WikiText-2 perplexity {per_token:.3f} per token, {per_word:.3f} per word ({tokens} tokens)", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "accuracy.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["config", "task", "metric", "value", "examples", "window", "seconds"])
            if new:
                writer.writeheader()
            for row in rows:
                writer.writerow({"config": self.engine.config.describe(), "window": window, **row})
        return path
