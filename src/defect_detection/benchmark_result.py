import csv
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Self

METHODS = ("padim", "patchcore")
COUNTS = ("true_positive", "false_positive", "true_negative", "false_negative")
MACRO_METRICS = (
    "image_auroc",
    "image_ap",
    "precision",
    "recall",
    "f1",
    "false_alarm_rate",
    "pixel_ap",
    "pixel_aupro",
    "pixel_iou",
    "inference_ms_p50",
    "inference_ms_p95",
)
SCHEMA_VERSION = 1


def decision_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


@dataclass(frozen=True)
class CategoryMetrics:
    category: str
    method: str
    image_size: int
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    image_auroc: float
    image_ap: float
    pixel_ap: float | None
    pixel_aupro: float | None
    pixel_iou: float | None
    image_threshold: float
    pixel_threshold: float
    inference_ms_p50: float
    inference_ms_p95: float
    checkpoint_bytes: int

    def __post_init__(self):
        if not isinstance(self.category, str) or not self.category or self.method not in METHODS:
            raise ValueError("Invalid category or method in benchmark result")
        counts = [getattr(self, name) for name in COUNTS]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Invalid confusion counts in benchmark result")
        if not self.normal or not self.defective:
            raise ValueError("Benchmark results require both test classes")

    @property
    def normal(self) -> int:
        return self.true_negative + self.false_positive

    @property
    def defective(self) -> int:
        return self.true_positive + self.false_negative

    def to_record(self) -> dict:
        measured = {item.name: getattr(self, item.name) for item in fields(self)}
        counts = [getattr(self, key) for key in COUNTS]
        return {
            **measured,
            "test_images": self.normal + self.defective,
            "normal": self.normal,
            "defective": self.defective,
            **decision_metrics(*counts),
        }

    @classmethod
    def from_record(cls, row: dict) -> Self:
        try:
            result = cls(**{item.name: row[item.name] for item in fields(cls)})
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid benchmark category row: {error}") from error
        counts = result.to_record()
        for key in ("test_images", "normal", "defective"):
            if key in row and row[key] != counts[key]:
                raise ValueError(f"Confusion counts do not match {key} for {result.category}")
        return result


@dataclass(frozen=True)
class BenchmarkResult:
    protocol: dict
    categories: tuple[CategoryMetrics, ...]
    runs: dict
    source_results: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        pairs = {}
        test_sizes = {}
        for row in self.categories:
            methods = pairs.setdefault(row.category, set())
            if row.method in methods:
                raise ValueError(f"Duplicate benchmark result for {row.category} / {row.method}")
            methods.add(row.method)
            size = (row.normal, row.defective, row.image_size)
            if test_sizes.setdefault(row.category, size) != size:
                raise ValueError(f"Test counts or image sizes differ for {row.category}")
        if not pairs or any(methods != set(METHODS) for methods in pairs.values()):
            raise ValueError("Benchmark results require one pair of methods per category")
        for category, methods in pairs.items():
            provenance = self.runs.get(category)
            if not isinstance(provenance, dict) or set(provenance) != methods:
                raise ValueError(f"Missing run provenance for {category}")

    def to_record(self) -> dict:
        rows = [category.to_record() for category in self.categories]
        aggregate = []
        for method in METHODS:
            selected = [row for row in rows if row["method"] == method]
            counts = {key: sum(row[key] for row in selected) for key in COUNTS}
            metrics = {}
            for metric in MACRO_METRICS:
                values = [row[metric] for row in selected if row[metric] is not None]
                metrics[f"macro_{metric}"] = mean(values) if values else None
            micro = decision_metrics(*(counts[key] for key in COUNTS))
            aggregate.append(
                {
                    "method": method,
                    "categories": len(selected),
                    **counts,
                    **metrics,
                    **{f"micro_{key}": value for key, value in micro.items()},
                }
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol": self.protocol,
            "categories": rows,
            "aggregate": aggregate,
            "runs": self.runs,
            "source_results": self.source_results,
        }

    @classmethod
    def load(cls, path: Path) -> Self:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version", 0) not in (0, SCHEMA_VERSION):
            raise ValueError(f"Unsupported benchmark schema: {path}")
        if any(
            not isinstance(value.get(key), kind)
            for key, kind in (
                ("protocol", dict),
                ("categories", list),
                ("runs", dict),
            )
        ):
            raise ValueError(f"Invalid benchmark result: {path}")
        rows = tuple(CategoryMetrics.from_record(row) for row in value["categories"])
        saved_sources = value.get("source_results", {})
        if not isinstance(saved_sources, dict) or any(
            not isinstance(origin, str) for origin in saved_sources.values()
        ):
            raise ValueError(f"Invalid benchmark source paths: {path}")
        return cls(
            value["protocol"],
            rows,
            value["runs"],
            {row.category: saved_sources.get(row.category, str(path.resolve())) for row in rows},
        )

    def write(self, directory: Path) -> None:
        result = self.to_record()
        write_csv(directory / "categories.csv", result["categories"])
        write_csv(directory / "aggregate.csv", result["aggregate"])
        (directory / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def merge_benchmarks(paths: list[Path], output: Path) -> BenchmarkResult:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not paths:
        raise ValueError("Supply at least one benchmark result")
    inputs = [BenchmarkResult.load(path) for path in paths]
    protocol = inputs[0].protocol
    if any(result.protocol != protocol for result in inputs[1:]):
        raise ValueError("Benchmark protocols differ. Combine compatible runs")
    categories = tuple(
        sorted(
            (row for item in inputs for row in item.categories),
            key=lambda row: (row.category, row.method),
        )
    )
    runs = {name: run for item in inputs for name, run in item.runs.items()}
    sources = {name: path for item in inputs for name, path in item.source_results.items()}
    merged = BenchmarkResult(protocol, categories, runs, sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory) / "benchmark"
        staging.mkdir()
        merged.write(staging)
        staging.rename(output)
    return merged
