"""Run a seeded experiment and write one JSON object per completed round."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import torch
from torch.utils.data import TensorDataset

from .adaptation import adapt, validation_dropped
from .continual import DeviceMemory, ReplayRound
from .data import synthetic_data, synthetic_practice
from .delay import modeled_federated_delay_seconds
from .fedavg import ClientUpdateWork, classifier, train_round
from .scenario import schedule


METHODS = ("fedavg", "self_evolution", "continual", "combined")


@dataclass(frozen=True)
class DelayConfig:
    client_cycles_per_presentation: list[float]
    client_cycles_per_second: list[float]
    upload_bits_per_second: list[float]
    aggregation_cycles_per_bit: float
    server_cycles_per_second: float


@dataclass(frozen=True)
class Config:
    seeds: list[int]
    rounds: int
    devices: int
    samples_per_device: int
    validation_size: int
    test_size: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    validation_drop: float = 0.10
    practice_examples: int = 64
    memory_capacity: int = 16
    replay_per_batch: int = 4
    distillation_weight: float = 0.5
    delay: DelayConfig | None = None

    def __post_init__(self):
        if not self.seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in self.seeds):
            raise ValueError("Provide at least one nonnegative 63-bit integer seed.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be distinct.")
        for key in ("rounds", "devices", "samples_per_device", "validation_size",
                    "test_size", "local_epochs", "batch_size", "practice_examples"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive.")
        if not 0 < self.validation_drop <= 1:
            raise ValueError("validation_drop must be in (0, 1].")
        for key in ("memory_capacity", "replay_per_batch"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer.")
        if self.distillation_weight < 0 or not math.isfinite(self.distillation_weight):
            raise ValueError("distillation_weight must be finite and nonnegative.")
        if self.delay is not None:
            for rates in (self.delay.client_cycles_per_presentation, self.delay.client_cycles_per_second,
                          self.delay.upload_bits_per_second):
                if len(rates) != self.devices:
                    raise ValueError("Each delay parameter list must have one entry per device.")

    def as_dict(self):
        values = asdict(self)
        if self.delay is None:
            del values["delay"]  # Preserve the saved configuration format of untimed runs.
        return values

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as source:
            values = tomllib.load(source)
        if "delay" in values:
            values["delay"] = DelayConfig(**values["delay"])
        return cls(**values)


@torch.inference_mode()
def accuracy(model: torch.nn.Module, data: TensorDataset) -> float:
    model.eval()
    features, labels = data.tensors
    return (model(features).argmax(dim=1) == labels).sum().item() / len(labels)


def records(config: Config, *, method="fedavg", dataset_factory=synthetic_data,
            round_method=train_round, model_factory=classifier, practice_factory=synthetic_practice,
            detailed_work=False, schedule_factory=schedule, practice_from_counts=None,
            record_memory_work=False, matched_practice_rounds=None):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    steps = schedule_factory(config.rounds)
    for seed in config.seeds:
        data = dataset_factory(steps, seed, config.devices, config.samples_per_device,
                               config.validation_size, config.test_size)
        torch.manual_seed(seed)
        model = model_factory(data.input_size, data.classes)
        generator = torch.Generator().manual_seed(seed)
        seen = []
        reference = None
        memories = []
        if method in ("continual", "combined"):
            memories = [DeviceMemory(config.memory_capacity, seed, i) for i in range(config.devices)]
        for number, step in enumerate(steps, start=1):
            condition = data.conditions[step.condition]
            clients = condition.training_shards(step)
            replay = None
            training_options = dict(local_epochs=config.local_epochs, batch_size=config.batch_size,
                                    learning_rate=config.learning_rate, generator=generator)
            if memories:
                replay = ReplayRound(model, memories, step, config.replay_per_batch, config.distillation_weight)
                training_options["replay"] = replay
            resources = config.delay
            client_work: list[ClientUpdateWork] = []
            if resources is not None:
                training_options["client_work"] = client_work
            loss = round_method(model, clients, **training_options)
            timing = {}
            if resources is not None:
                delay_inputs = [
                    (w.ordinary_presentations + w.replay_presentations, cycles, compute_rate, w.uploaded_bits, upload_rate)
                    for w, cycles, compute_rate, upload_rate in zip(
                        client_work, resources.client_cycles_per_presentation, resources.client_cycles_per_second,
                        resources.upload_bits_per_second, strict=True)
                ]
                timing["federated_delay_seconds"] = modeled_federated_delay_seconds(
                    delay_inputs, aggregation_cycles_per_bit=resources.aggregation_cycles_per_bit,
                    server_cycles_per_second=resources.server_cycles_per_second,
                )
                timing["client_update_work"] = [asdict(w) for w in client_work]
            before = accuracy(model, condition.validation)
            past_scores = [
                accuracy(model, data.conditions[name].validation)
                for name in seen if name != step.condition
            ]
            past_validation_accuracy_pre = sum(past_scores) / len(past_scores) if past_scores else before
            if matched_practice_rounds is None:
                triggered = method in ("self_evolution", "combined") and validation_dropped(
                    reference, before, config.validation_drop
                )
            else:
                # A paired control inherits a schedule selected by the reference arm's validation.
                triggered = number in matched_practice_rounds
            after = before
            extra_examples = extra_steps = 0
            practice_info = {}
            if triggered:
                if practice_from_counts is None:
                    practice = practice_factory(step, seed, number, config.practice_examples)
                else:
                    # Each simulated client reports only its label histogram.
                    counts = sum(torch.bincount(c.tensors[1], minlength=data.classes) for c in clients)
                    practice, provenance = practice_from_counts(counts, seed, number, config.practice_examples)
                    practice_info["practice_provenance"] = provenance
                extra_examples, extra_steps = adapt(model, practice, config.batch_size, config.learning_rate)
                after = accuracy(model, condition.validation)
            if step.condition not in seen:
                seen.append(step.condition)
            scores = {name: accuracy(model, data.conditions[name].test) for name in seen}
            work = replay.metrics(extra_optimizer_steps=extra_steps) if replay else {}
            if method == "combined" or detailed_work:
                work.update(
                    extra_training_presentations=work.get("replay_presentations", 0) + extra_examples,
                    replay_forward_passes=replay.student_forwards if replay else 0,
                    teacher_forward_passes=replay.teacher_forwards if replay else 0,
                    extra_validation_presentations=len(condition.validation) if triggered else 0,
                )
                if not replay:
                    work.update(replay_presentations=0, teacher_presentations=0, extra_optimizer_steps=extra_steps)
            if record_memory_work:
                work.update(
                    memory_candidates_cumulative=sum(m.seen_examples for m in memories),
                    memory_writes_cumulative=sum(m.writes for m in memories),
                    memory_capacity_per_device=config.memory_capacity if memories else 0,
                    memory_size_by_device=[len(m.entries) for m in memories] if memories else [0] * config.devices,
                )
            yield {
                "method": method,
                "round": number,
                "scenario": step.scenario,
                "condition": step.condition,
                "seed": seed,
                "training_loss": loss,
                "ordinary_examples": config.local_epochs * sum(map(len, clients)),
                "ordinary_steps": config.local_epochs * sum(math.ceil(len(c) / config.batch_size) for c in clients),
                "validation_reference": reference,
                "validation_before_adaptation": before,
                "past_validation_accuracy_pre": past_validation_accuracy_pre,
                "validation_after_adaptation": after,
                "adaptation_triggered": triggered,
                "adaptation_examples": extra_examples,
                "adaptation_steps": extra_steps,
                "current_test_accuracy": scores[step.condition],
                "test_accuracy_by_condition": scores,
                **timing,
                **work,
                **practice_info,
            }
            reference = after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=METHODS, default="fedavg")
    args = parser.parse_args()
    config = Config.load(args.config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as workdir:
        pending = Path(workdir) / "rounds.jsonl"
        with pending.open("w", encoding="utf-8") as output:
            for row in records(config, method=args.method):
                output.write(json.dumps(row, allow_nan=False) + "\n")
        # Only publish a complete run, including when replacing a previous result.
        pending.replace(args.output)
    print(f"Wrote {config.rounds * len(config.seeds)} rounds to {args.output}")


if __name__ == "__main__":
    main()
