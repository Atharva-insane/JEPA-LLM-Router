"""Independent synthetic LLM routing worlds without quality-in-response leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from jepa_router.data.schemas import ModelRegistry, ModelSpec, RoutingDataset, RoutingRecord

TASKS: tuple[str, ...] = (
    "factual_qa",
    "summarization",
    "code",
    "math",
    "creative",
    "reasoning",
)

RESPONSE_MODES: tuple[str, ...] = ("concise", "step_by_step", "structured")

_TASK_TOPICS: dict[str, tuple[str, ...]] = {
    "factual_qa": ("distributed consensus", "photosynthesis", "TCP congestion", "Bretton Woods"),
    "summarization": ("quarterly earnings call", "clinical study abstract", "RFC specification", "policy memo"),
    "code": ("async rate limiter", "lock-free ring buffer", "SQL query planner", "AST type checker"),
    "math": ("eigenvalue perturbation", "convex duality", "Markov chain mixing", "stochastic integral"),
    "creative": ("noir dialogue", "worldbuilding lore", "product launch narrative", "satirical essay"),
    "reasoning": ("causal counterfactual", "scheduling constraint", "bayesian diagnostic", "game equilibrium"),
}

_OOD_TOPICS: tuple[str, ...] = (
    "protein folding energy landscape",
    "zero-knowledge SNARK circuit",
    "quantum error correction surface code",
    "admiralty maritime arbitration",
)


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass(frozen=True)
class WorldSpec:
    """Configuration defining an independent synthetic routing world."""

    world_id: str
    models: tuple[ModelSpec, ...]
    # Shape (n_models, n_tasks)
    capability_matrix: tuple[tuple[float, ...], ...]
    d_query: int = 64
    d_resp: int = 48
    d_domain: int = 8
    kappa: float = 6.5
    domain_affinity_weight: float = 0.25
    quality_noise_std: float = 0.05
    structural_signal_scale: float = 0.75
    style_scale: float = 0.85
    mode_scale: float = 0.90
    response_noise_std: float = 0.35
    world_seed: int = 101


def _build_default_worlds() -> dict[str, WorldSpec]:
    # World 1: Balanced general-purpose fleet + 1 unseen specialist
    w1_models = (
        ModelSpec("small-8b", "v1", "llama", 8.0, 8192, 0.15, 0.60, 85.0, 4.0, 2000, True, True, ("fast", "cheap")),
        ModelSpec("mid-70b", "v1", "qwen", 70.0, 32768, 0.80, 2.40, 180.0, 9.0, 1000, True, True, ("balanced",)),
        ModelSpec("code-specialist", "v1", "coder", 32.0, 65536, 0.60, 1.80, 140.0, 7.0, 1200, True, True, ("code", "math")),
        ModelSpec("large-frontier", "v1", "frontier", 400.0, 128000, 5.00, 15.00, 320.0, 18.0, 400, True, True, ("frontier",)),
        ModelSpec("new-math-mid", "v1", "reasoner", 34.0, 32768, 0.90, 2.70, 160.0, 10.0, 900, True, False, ("math", "reasoning")),
    )
    w1_caps = (
        # fact, summ, code, math, crea, reas
        (0.86, 0.78, 0.32, 0.22, 0.65, 0.35),
        (0.93, 0.89, 0.68, 0.62, 0.84, 0.70),
        (0.84, 0.76, 0.91, 0.74, 0.52, 0.68),
        (0.98, 0.96, 0.94, 0.93, 0.95, 0.95),
        (0.85, 0.80, 0.76, 0.92, 0.58, 0.89),
    )

    # World 2: Specialist ecosystem (no single mid-tier dominates; sharp task specialization)
    w2_models = (
        ModelSpec("tiny-3b", "v1", "edge", 3.0, 4096, 0.08, 0.25, 55.0, 2.5, 4000, True, True, ("edge",)),
        ModelSpec("writer-27b", "v1", "prose", 27.0, 32768, 0.50, 1.50, 135.0, 7.5, 1200, True, True, ("creative", "summ")),
        ModelSpec("stem-32b", "v1", "stem", 32.0, 32768, 0.70, 2.10, 150.0, 8.5, 1000, True, True, ("code", "math", "reasoning")),
        ModelSpec("frontier-xl", "v1", "frontier", 600.0, 200000, 6.00, 18.00, 380.0, 20.0, 300, True, True, ("frontier",)),
        ModelSpec("new-polyglot-14b", "v1", "hybrid", 14.0, 16384, 0.35, 1.10, 110.0, 5.5, 1500, True, False, ("qa", "code")),
    )
    w2_caps = (
        (0.80, 0.72, 0.20, 0.15, 0.50, 0.25),
        (0.90, 0.92, 0.35, 0.28, 0.93, 0.62),
        (0.82, 0.70, 0.90, 0.89, 0.42, 0.88),
        (0.97, 0.96, 0.95, 0.95, 0.94, 0.96),
        (0.89, 0.84, 0.82, 0.66, 0.70, 0.72),
    )

    # World 3: High multi-modality & heavy style confounding (harder representation world)
    w3_models = (
        ModelSpec("mini-7b", "v1", "mini", 7.0, 16384, 0.12, 0.48, 75.0, 3.8, 2500, True, True, ("cheap",)),
        ModelSpec("chat-70b", "v1", "chat", 70.0, 32768, 0.95, 2.85, 195.0, 9.5, 900, True, True, ("chat",)),
        ModelSpec("reasoner-70b", "v1", "reasoner", 70.0, 65536, 1.20, 3.60, 260.0, 12.0, 600, True, True, ("math", "reasoning")),
        ModelSpec("apex-frontier", "v1", "frontier", 500.0, 128000, 4.50, 14.00, 310.0, 17.0, 450, True, True, ("frontier",)),
        ModelSpec("new-concise-22b", "v1", "efficient", 22.0, 32768, 0.45, 1.35, 120.0, 6.0, 1400, True, False, ("efficient",)),
    )
    w3_caps = (
        (0.84, 0.76, 0.38, 0.24, 0.60, 0.34),
        (0.94, 0.92, 0.66, 0.56, 0.88, 0.68),
        (0.86, 0.78, 0.87, 0.91, 0.55, 0.92),
        (0.98, 0.95, 0.93, 0.92, 0.94, 0.95),
        (0.88, 0.87, 0.80, 0.74, 0.75, 0.78),
    )

    return {
        "balanced_general": WorldSpec("balanced_general", w1_models, w1_caps, world_seed=101),
        "specialist_ecosystem": WorldSpec("specialist_ecosystem", w2_models, w2_caps, world_seed=202),
        "multimodal_shifted": WorldSpec(
            "multimodal_shifted",
            w3_models,
            w3_caps,
            structural_signal_scale=0.60,
            style_scale=1.15,
            mode_scale=1.25,
            response_noise_std=0.45,
            world_seed=303,
        ),
    }


WORLD_SPECS: dict[str, WorldSpec] = _build_default_worlds()


class SyntheticWorldGenerator:
    """Generates multi-world query-response logs with real economics and zero quality leakage."""

    def __init__(self, spec: WorldSpec | str = "balanced_general") -> None:
        self.spec = WORLD_SPECS[spec] if isinstance(spec, str) else spec
        self.registry = ModelRegistry(self.spec.models)
        self.cap_matrix = np.asarray(self.spec.capability_matrix, dtype=np.float32)
        if self.cap_matrix.shape != (len(self.spec.models), len(TASKS)):
            raise ValueError("capability_matrix shape must match (n_models, n_tasks).")

        rng = np.random.default_rng(self.spec.world_seed)
        n_tasks = len(TASKS)
        n_models = len(self.spec.models)
        dq, dr, dd = self.spec.d_query, self.spec.d_resp, self.spec.d_domain

        # Query latent geometry
        self.task_q_centers = rng.normal(0.0, 1.3, size=(n_tasks, dq)).astype(np.float32)
        self.diff_q_dir = _unit(rng.normal(size=dq)).astype(np.float32)
        self.domain_q_proj = rng.normal(0.0, 0.6, size=(dd, dq)).astype(np.float32)
        # Novel unseen task domain clusters at comparable scale to IID task centers
        self.ood_q_centers = rng.normal(0.0, 1.5, size=(len(_OOD_TOPICS), dq)).astype(np.float32)

        # Model domain affinities (orthogonal variation inside each task)
        self.model_domain_aff = _unit(rng.normal(size=(n_models, dd))).astype(np.float32)
        self.model_task_bias = rng.normal(0.0, 0.15, size=(n_models, n_tasks)).astype(np.float32)

        # Response latent geometry: task semantics + model style + multi-modal modes + task-specific competence subspaces
        self.task_r_proj = rng.normal(0.0, 0.7, size=(n_tasks, dr)).astype(np.float32)
        self.domain_r_proj = rng.normal(0.0, 0.4, size=(dd, dr)).astype(np.float32)
        self.model_style_r = rng.normal(0.0, 1.0, size=(n_models, dr)).astype(np.float32)
        self.mode_r = rng.normal(0.0, 1.0, size=(len(RESPONSE_MODES), dr)).astype(np.float32)
        # Task-specific competence bases (orthogonalized per task so no single global quality vector exists)
        self.task_competence_basis = _unit(rng.normal(size=(n_tasks, dr))).astype(np.float32)
        self.model_mode_logits = rng.normal(0.0, 0.8, size=(n_models, len(RESPONSE_MODES))).astype(np.float32)
        self.model_verbosity = rng.uniform(0.75, 1.45, size=n_models).astype(np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    @staticmethod
    def _render_query_text(task: str, topic: str, difficulty: float, q_idx: int) -> str:
        tier = "introductory" if difficulty < 0.35 else ("intermediate" if difficulty < 0.7 else "advanced")
        return f"[{task} | {tier}] Query #{q_idx}: Analyze and solve a problem on {topic}."

    @staticmethod
    def _render_response_text(
        model_id: str,
        task: str,
        topic: str,
        mode: str,
        competence_gap: float,
    ) -> str:
        # Realistic structural differences without leaking numerical quality scores.
        depth = "detailed derivations and edge-case checks" if competence_gap > 0.1 else "high-level summary"
        if mode == "concise":
            return f"({model_id}) Direct {task} response for {topic} with {depth}."
        if mode == "step_by_step":
            return f"({model_id}) Step 1: decompose {topic}. Step 2: apply {task} principles using {depth}."
        return f"({model_id}) Structured outline for {topic} ({task}): - Context - Method - {depth}."

    def generate(
        self,
        n_queries: int,
        *,
        seed: int = 0,
        split_name: str = "unspecified",
        include_unseen_models: bool = False,
        only_models: list[str] | None = None,
        regime: Literal["iid", "task_shift", "difficulty_shift", "ood_shift", "version_shift"] = "iid",
        start_timestamp: float = 0.0,
        time_step: float = 1.0,
        label_rate: float = 1.0,
        quality_provenance: str = "synthetic_oracle",
    ) -> RoutingDataset:
        """Generate paired query-model records under IID or controlled shift regimes."""
        rng = np.random.default_rng(seed)

        if only_models is not None:
            model_indices = [self.registry.index_of(m) for m in only_models]
        elif include_unseen_models:
            model_indices = list(range(len(self.spec.models)))
        else:
            model_indices = [self.registry.index_of(m) for m in self.registry.seen_model_ids]

        # Task distribution under IID vs task shift
        if regime == "task_shift":
            task_probs = np.array([0.06, 0.07, 0.34, 0.33, 0.05, 0.15], dtype=np.float64)
        else:
            task_probs = np.full(len(TASKS), 1.0 / len(TASKS), dtype=np.float64)

        tasks = rng.choice(len(TASKS), size=n_queries, p=task_probs)

        # Difficulty distribution under IID vs difficulty shift
        if regime == "difficulty_shift":
            diffs = np.clip(0.50 + 0.45 * rng.beta(2.5, 1.3, size=n_queries), 0.10, 0.95).astype(np.float32)
        else:
            diffs = rng.uniform(0.08, 0.92, size=n_queries).astype(np.float32)

        domains = rng.normal(0.0, 1.0, size=(n_queries, self.spec.d_domain)).astype(np.float32)
        if regime == "ood_shift":
            centers = self.ood_q_centers[np.arange(n_queries) % len(self.ood_q_centers)]
        else:
            centers = self.task_q_centers[tasks]
        q_embs = (
            centers
            + ((diffs - 0.5) * 2.8)[:, None] * self.diff_q_dir[None, :]
            + domains @ self.domain_q_proj
            + 0.45 * rng.normal(size=(n_queries, self.spec.d_query)).astype(np.float32)
        )

        records: list[RoutingRecord] = []
        for qi in range(n_queries):
            t = int(tasks[qi])
            task_name = TASKS[t]
            d = float(diffs[qi])
            dom = domains[qi]
            q_vec = q_embs[qi].astype(np.float32)
            qid = f"{self.spec.world_id}_{regime}_q{qi:05d}_s{seed}"
            ts = float(start_timestamp + qi * time_step)

            topic = (
                _OOD_TOPICS[qi % len(_OOD_TOPICS)]
                if regime == "ood_shift"
                else _TASK_TOPICS[task_name][qi % len(_TASK_TOPICS[task_name])]
            )
            in_tokens = int(np.clip(45 + 220 * d + rng.integers(-15, 35), 24, 1024))
            q_text = self._render_query_text(task_name, topic, d, qi)

            for m_idx in model_indices:
                mspec = self.spec.models[m_idx]
                cap = float(self.cap_matrix[m_idx, t])
                version = mspec.model_version
                style_vec = self.model_style_r[m_idx]

                # Version shift: mid-tier model upgrades or drifts in capability & style
                if regime == "version_shift" and m_idx == 1:
                    cap = float(np.clip(cap + 0.14 if t in (2, 3) else cap - 0.10, 0.05, 0.99))
                    version = "v2-shifted"
                    style_vec = style_vec + 0.6 * self.task_competence_basis[t]

                affinity = float(np.dot(self.model_domain_aff[m_idx], dom) / np.sqrt(self.spec.d_domain))
                competence_gap = cap - d + self.spec.domain_affinity_weight * affinity
                if regime == "ood_shift":
                    # Smaller models degrade more steeply on unfamiliar OOD topics
                    competence_gap -= 0.28 * (1.0 - cap)

                logit = self.spec.kappa * competence_gap + float(self.model_task_bias[m_idx, t])
                q_noise = float(rng.normal(0.0, self.spec.quality_noise_std))
                quality_val = float(np.clip(_sigmoid(np.array(logit)) + q_noise, 0.0, 1.0))

                is_labelled = bool(rng.random() <= label_rate)
                quality_out: float | None = quality_val if is_labelled else None
                prov = quality_provenance if is_labelled else "none"

                # Multi-modal valid response style selection
                mode_probs = self._softmax(self.model_mode_logits[m_idx])
                mode_idx = int(rng.choice(len(RESPONSE_MODES), p=mode_probs))
                mode_name = RESPONSE_MODES[mode_idx]

                # Mechanistic response embedding WITHOUT direct quality_val injection
                structural_factor = float(np.tanh(2.5 * competence_gap + rng.normal(0.0, 0.25)))
                r_vec = (
                    self.task_r_proj[t]
                    + dom @ self.domain_r_proj
                    + self.spec.style_scale * style_vec
                    + self.spec.mode_scale * self.mode_r[mode_idx]
                    + self.spec.structural_signal_scale * structural_factor * self.task_competence_basis[t]
                    + self.spec.response_noise_std * rng.normal(size=self.spec.d_resp)
                ).astype(np.float32)

                mode_len_mult = 0.7 if mode_name == "concise" else (1.35 if mode_name == "step_by_step" else 1.1)
                out_tokens = int(
                    np.clip(
                        (80 + 260 * d) * self.model_verbosity[m_idx] * mode_len_mult + rng.normal(0, 20),
                        24,
                        2048,
                    )
                )
                latency_ms = float(
                    max(
                        15.0,
                        mspec.base_latency_ms
                        + mspec.ms_per_output_token * out_tokens
                        + rng.normal(0.0, 12.0),
                    )
                )
                cost_usd = mspec.compute_cost_usd(in_tokens, out_tokens)
                r_text = self._render_response_text(mspec.model_id, task_name, topic, mode_name, competence_gap)

                records.append(
                    RoutingRecord(
                        query_id=qid,
                        query_text=q_text,
                        response_text=r_text,
                        model_id=mspec.model_id,
                        model_version=version,
                        quality=quality_out,
                        quality_provenance=prov,
                        latency_ms=latency_ms,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        cost_usd=cost_usd,
                        timestamp=ts,
                        task_category=task_name,
                        difficulty=d,
                        split_group=qid,
                        query_embedding=q_vec,
                        response_embedding=r_vec,
                        metadata={
                            "world_id": self.spec.world_id,
                            "regime": regime,
                            "response_mode": mode_name,
                            **({"latent_quality": quality_val} if quality_out is not None else {}),
                        },
                    )
                )

        return RoutingDataset(records, registry=self.registry, split_name=split_name)
