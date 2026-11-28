"""Autoregressive simulator draws without temperature, rejection or word decoding heads."""

from dataclasses import dataclass

import torch

from .data import Dataset, tokenize
from .models import WordModel
from .quantum import fixed_spectral_bases, seed_random


def encode_prompt(dataset: Dataset, text: str) -> list[int]:
    if dataset.byte_pairs is not None:
        return dataset.byte_pairs.encode(text)
    lookup = {word: index for index, word in enumerate(dataset.vocabulary)}
    return [lookup.get(word, 0) for word in tokenize(text)]


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: tuple[int, ...]
    non_text_outcomes: int


def generate(
    dataset: Dataset,
    model: WordModel,
    text: str,
    steps: int = 64,
    seed: int = 42,
    argmax: bool = False,
) -> Generation:
    ids = encode_prompt(dataset, text)
    if not ids or steps < 1:
        raise ValueError("Supply a nonempty prompt and positive generation length")
    seed_random(seed)
    model.eval()
    window = dataset.window
    history = ids[-window:]
    tokens = torch.full((window + steps,), -1, dtype=torch.int64, device=model.device)
    tokens[window - len(history) : window] = torch.as_tensor(history, device=model.device)
    with fixed_spectral_bases():
        for step in range(steps):
            probabilities = model(tokens[None, step : step + window])[0]
            selected = probabilities.argmax() if argmax else torch.multinomial(probabilities, 1)[0]
            tokens[window + step] = selected
    drawn = [int(token) for token in tokens[window:].cpu().numpy()]
    ids.extend(drawn)
    if dataset.byte_pairs is None:
        return Generation(
            " ".join(dataset.vocabulary[token] for token in ids), tuple(drawn), drawn.count(0)
        )
    pieces = dataset.byte_pairs.pieces
    # Preserve every outcome. Invalid text outcomes stay explicit, including in future contexts.
    fragments = [pieces[token] or dataset.vocabulary[token].encode("utf-8") for token in drawn]
    rendered = (text.encode("utf-8") + b"".join(fragments)).decode("utf-8", errors="replace")
    return Generation(rendered, tuple(drawn), sum(not pieces[token] for token in drawn))
