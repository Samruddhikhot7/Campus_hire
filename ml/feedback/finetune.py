"""Optional fine-tuning of BertForSequenceClassification for aspect sentiment.

Input pairs are encoded as [CLS] sentence [SEP] aspect [SEP] (the tokenizer's sentence-pair
form). Three labels: positive, neutral, negative. Enabled only when at least
finetune.min_labelled_rows labelled rows exist (configs/feedback.json, default 500); below
that, FineTuneRefusedError says how many more are needed. Runs offline from
ml/feedback/evaluate.py inside stratified cross-validation; the API never fits anything.

The weights are the local bert-base-uncased (local_files_only): no download.
"""

from collections.abc import Sequence
from typing import Any

LABELS = ("positive", "neutral", "negative")


class FineTuneRefusedError(RuntimeError):
    pass


def check_enough(n_labelled: int, cfg: dict[str, Any]) -> None:
    needed = int(cfg["finetune"]["min_labelled_rows"])
    if n_labelled < needed:
        raise FineTuneRefusedError(
            f"fine-tuning refused: {n_labelled} labelled rows, at least {needed} are needed "
            f"({needed - n_labelled} more)"
        )


def fit_predict(
    train: Sequence[dict[str, str]], test: Sequence[dict[str, str]], cfg: dict[str, Any], seed: int
) -> list[str]:
    """Fine-tune on `train` rows ({sentence, aspect, sentiment}) and label `test`."""
    import torch
    from transformers import AutoTokenizer, BertForSequenceClassification

    ft = cfg["finetune"]
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(ft["model_dir"], local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        ft["model_dir"], num_labels=len(LABELS), local_files_only=True
    )

    def encode(rows: Sequence[dict[str, str]]) -> Any:
        return tokenizer(
            [r["sentence"] for r in rows],
            [r["aspect"].replace("_", " ") for r in rows],
            truncation=True,
            max_length=int(ft["max_length"]),
            padding=True,
            return_tensors="pt",
        )

    optimiser = torch.optim.AdamW(model.parameters(), lr=float(ft["learning_rate"]))
    y = torch.tensor([LABELS.index(r["sentiment"]) for r in train])
    batch = int(ft["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(int(ft["epochs"])):
        order = torch.randperm(len(train), generator=generator).tolist()
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            inputs = encode([train[i] for i in idx])
            loss = model(**inputs, labels=y[idx]).loss
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    out: list[str] = []
    with torch.no_grad():
        for start in range(0, len(test), batch):
            logits = model(**encode(test[start : start + batch])).logits
            out.extend(LABELS[int(i)] for i in logits.argmax(dim=1))
    return out
