"""Categorical search space shared by all optimizers."""

from dataclasses import dataclass
import math
from typing import Sequence


SEARCH_SPACE_VERSION = "5"
STEM_CHOICES = (
    "resnet", "patchify", "light", "inception", "fasternet", "repvit",
    "mobilenetv4", "unireplknet",
)
STAGE_CHOICES = (
    "residual", "resnest", "fused_mbconv", "mbconv", "regnet", "convnext",
    "convnextv2", "fasternet", "repvit", "unireplknet", "mobilenetv4_uib",
    "mobilenetv4_mqa", "ghost_bottleneck", "shufflenetv2", "mixnet", "pplcnetv2",
)
CHOICES = (STEM_CHOICES,) + (STAGE_CHOICES,) * 4
GENES = ("stem", "stage1", "stage2", "stage3", "stage4")
LEGACY_STAGE_CHOICES = ("separable", "dense", "repghost")
REGISTERED_CHOICES = (STEM_CHOICES,) + (
    STAGE_CHOICES + LEGACY_STAGE_CHOICES,
) * 4
ALL_CHOICES = CHOICES


def resolve_choices(config=None):
    """Return active defaults; legacy blocks are accepted only when explicitly selected."""
    if config is None:
        return CHOICES
    if not isinstance(config, dict) or len(config) != len(GENES):
        raise ValueError(f"search_space must contain exactly {GENES}")
    config = {f"stage{key[-1]}" if key in ("stage_1", "stage_2", "stage_3", "stage_4") else key: value
              for key, value in config.items()}
    if len(config) != len(GENES) or set(config) != set(GENES):
        raise ValueError(f"search_space must contain exactly {GENES} without duplicate aliases")
    result = []
    for gene, registered in zip(GENES, REGISTERED_CHOICES):
        values = config[gene]
        if isinstance(values, dict):
            unknown = set(values) - {"enabled", "candidates", "fixed"}
            if unknown or type(values.get("enabled")) is not bool:
                raise ValueError(f"Invalid settings for {gene}")
            if values["enabled"]:
                if "fixed" in values:
                    raise ValueError(f"Enabled {gene} cannot specify fixed")
                values = values.get("candidates")
            else:
                if "fixed" not in values or "candidates" in values:
                    raise ValueError(f"Disabled {gene} requires only a fixed candidate")
                values = [values["fixed"]]
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or value not in registered for value in values)
                or len(values) != len(set(values))):
            raise ValueError(f"Invalid candidate list for {gene}")
        result.append(tuple(values))
    return tuple(result)


def validate_choices(choices):
    if not isinstance(choices, (tuple, list)) or len(choices) != len(GENES):
        raise ValueError(f"choices must contain exactly {len(GENES)} gene lists")
    normalized = []
    for index, (gene, options, registered) in enumerate(
            zip(GENES, choices, REGISTERED_CHOICES)):
        if (not isinstance(options, (tuple, list)) or not options
                or any(not isinstance(value, str) or value not in registered for value in options)
                or len(options) != len(set(options))):
            raise ValueError(f"Invalid candidate list for {gene} at index {index}")
        normalized.append(tuple(options))
    return tuple(normalized)


def validate_genome(genome, choices=CHOICES):
    choices = validate_choices(choices)
    if not isinstance(genome, Genome):
        raise ValueError("Candidate must be a Genome")
    for gene, value, options in zip(GENES, genome.values(), choices):
        if value not in options:
            raise ValueError(f"{gene} candidate {value!r} is not in the active search space")
    return genome


@dataclass(frozen=True)
class Genome:
    stem: str
    stage1: str
    stage2: str
    stage3: str
    stage4: str

    def __post_init__(self):
        for value, options in zip(self.values(), REGISTERED_CHOICES):
            if not isinstance(value, str) or value not in options:
                raise ValueError(f"Unknown choice {value!r}; expected one of {options}")

    def values(self):
        return (self.stem, self.stage1, self.stage2, self.stage3, self.stage4)

    @classmethod
    def decode(cls, position: Sequence[float], choices=CHOICES):
        try:
            position_length = len(position)
        except TypeError as exc:
            raise ValueError(f"Expected {len(GENES)} coordinates") from exc
        if position_length != len(GENES):
            raise ValueError(f"Expected {len(GENES)} coordinates, got {position_length}")
        choices = validate_choices(choices)
        try:
            coordinates = tuple(float(value) for value in position)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Coordinates must be finite numbers") from exc
        if any(not math.isfinite(value) for value in coordinates):
            raise ValueError("Coordinates must be finite")
        return cls(*(options[min(int(max(0.0, min(1.0, float(x))) * len(options)),
                                 len(options) - 1)]
                     for x, options in zip(coordinates, choices)))

    def encode(self, choices=CHOICES):
        """Return the centre of each categorical bin."""
        choices = validate_choices(choices)
        if any(value not in options for value, options in zip(self.values(), choices)):
            raise ValueError("Genome contains a gene outside the provided active search space")
        return tuple((options.index(value) + 0.5) / len(options)
                     for value, options in zip(self.values(), choices))
