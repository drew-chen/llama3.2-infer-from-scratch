"""Shared end-to-end scenarios for this engine and the vLLM baseline."""

from dataclasses import dataclass

_BASE_PROMPT = (
    "Paged attention improves memory efficiency by storing key and value tensors "
    "in fixed-size cache blocks."
)
_CACHE_PRESSURE_PROMPT = " ".join([_BASE_PROMPT] * 3) + (
    " Additional tokens deliberately create cache pressure during decoding."
)


@dataclass(frozen=True, slots=True)
class EndToEndScenario:
    name: str
    concurrency: int
    prompt: str
    output_tokens: int
    num_kv_blocks: int


END_TO_END_SCENARIOS = (
    EndToEndScenario("single_request", 1, " ".join([_BASE_PROMPT] * 2), 8, 128),
    EndToEndScenario("batch_4", 4, " ".join([_BASE_PROMPT] * 2), 8, 128),
    EndToEndScenario("batch_4_long", 4, " ".join([_BASE_PROMPT] * 8), 32, 128),
    EndToEndScenario("cache_pressure_4", 4, _CACHE_PRESSURE_PROMPT, 8, 18),
)

# vLLM manages its cache capacity dynamically, so the forced-preemption scenario
# is meaningful only for this educational engine.
COMPARABLE_END_TO_END_SCENARIOS = END_TO_END_SCENARIOS[:-1]
