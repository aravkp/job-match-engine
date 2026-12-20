"""Deterministic generator for the SYNTHETIC smoke evaluation corpus (`tests/fixtures/eval_smoke/`).

All postings, queries, and relevance grades are made up by construction with a fixed seed.
Grades are derived strictly from how each posting was constructed (never human judgment).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from eval.snapshot import (
    EmbeddingModelInfo,
    SnapshotManifest,
    SnapshotPosting,
    write_snapshot_files,
)
from jobmatch.config import load_limits
from jobmatch.embed.handler import compute_embedding_content_hash
from jobmatch.embed.templates import format_document_text
from jobmatch.ingest.normalize import normalize_company
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.models.extraction import Seniority
from jobmatch.models.posting import RemoteType

if TYPE_CHECKING:
    from jobmatch.embed.onnx_encoder import TextEncoder

SMOKE_DIR = Path(__file__).resolve().parent
DEFAULT_SMOKE_SEED = 20261220
_BASE_TIME = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)

_COMPANIES: tuple[str, ...] = (
    "Examplecorp",
    "Acme Labs",
    "Northwind Systems",
    "Synthworks",
    "Kestrel Cloud",
    "Vindhya Data",
    "Banyan Compute",
    "Monsoon AI",
    "Deccan Payments",
    "Indus Robotics",
)


@dataclass(frozen=True)
class _ClusterSpec:
    cluster: str
    titles_by_tier: dict[str, tuple[str, ...]]
    descriptions_by_tier: dict[str, str]
    skills_by_tier: dict[str, list[str]]
    role_family: str
    counts: dict[str, int]


_CLUSTERS: tuple[_ClusterSpec, ...] = (
    _ClusterSpec(
        cluster="ml_entry_india",
        role_family="ml",
        titles_by_tier={
            "ideal": ("Entry-Level ML Engineer", "Junior Machine Learning Engineer", "ML Engineer Intern"),
            "good": ("Data Scientist", "Applied ML Developer", "Backend ML Engineer"),
            "marginal": ("Senior Machine Learning Engineer", "Data Analyst"),
            "trap_us": ("Entry-Level ML Engineer", "Junior ML Engineer"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role building training and inference pipelines with Python, PyTorch, and SQL. "
                "Open to 2026 CS graduates with 0-1 years experience in Bengaluru or Remote India."
            ),
            "good": (
                "SYNTHETIC made-up role supporting applied ML services using Python, SQL, and Scikit-learn "
                "alongside product engineering teams."
            ),
            "marginal": (
                "SYNTHETIC made-up senior analytics and model leadership role requiring 6+ years production "
                "experience across Spark and SQL."
            ),
            "trap_us": (
                "SYNTHETIC made-up role working with Python, PyTorch, and SQL on neural ranking systems. "
                "Remote (US only): candidates must reside and be work-authorized in the United States."
            ),
        },
        skills_by_tier={
            "ideal": ["python", "pytorch", "sql"],
            "good": ["python", "sql", "scikit-learn"],
            "marginal": ["python", "sql", "spark"],
            "trap_us": ["python", "pytorch", "sql"],
        },
        counts={"ideal": 6, "good": 6, "marginal": 4, "trap_us": 5},
    ),
    _ClusterSpec(
        cluster="cpp_systems",
        role_family="systems",
        titles_by_tier={
            "ideal": ("C++ Systems Engineer", "C++ Backend Storage Engineer", "Low-Latency C++ Engineer"),
            "good": ("C++ Quant Developer", "Compiler Engineer (C++)"),
            "trap_csharp": ("C# Backend Engineer", "Senior C# .NET Microservices Engineer"),
            "trap_embedded": ("Embedded C++ Firmware Engineer", "Embedded Systems C++ Developer"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role developing low-latency C++20 distributed storage and gRPC services "
                "on Linux with CMake and PostgreSQL."
            ),
            "good": ("SYNTHETIC made-up role building high-throughput C++ execution and compiler tooling on Linux."),
            "trap_csharp": (
                "SYNTHETIC made-up role architecting C# and .NET 8 cloud APIs with PostgreSQL, Docker, and CI/CD."
            ),
            "trap_embedded": (
                "SYNTHETIC made-up embedded firmware role writing bare-metal C++ for RTOS microcontrollers, "
                "SPI/I2C drivers, and hardware bring-up."
            ),
        },
        skills_by_tier={
            "ideal": ["c++", "linux", "grpc", "cmake", "postgresql"],
            "good": ["c++", "linux", "cmake"],
            "trap_csharp": ["c#", ".net", "postgresql", "docker", "ci/cd"],
            "trap_embedded": ["c++", "c", "linux"],
        },
        counts={"ideal": 6, "good": 5, "trap_csharp": 6, "trap_embedded": 5},
    ),
    _ClusterSpec(
        cluster="llm_eval",
        role_family="ml",
        titles_by_tier={
            "ideal": ("LLM Evaluation Engineer", "AI Model Evaluation Specialist"),
            "good": ("Search Quality & Ranking Engineer", "Retrieval Evaluation Engineer"),
            "marginal": ("Software QA Automation Engineer", "Manual Test Engineer"),
            "trap_us": ("LLM Evaluation Engineer (US Remote)",),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role designing offline benchmarks, golden datasets, and automated eval harnesses "
                "for large language models using Python and statistical testing."
            ),
            "good": (
                "SYNTHETIC made-up role improving hybrid search ranking, nDCG metrics, and retrieval quality "
                "with Python and PostgreSQL."
            ),
            "marginal": (
                "SYNTHETIC made-up QA role writing Selenium and Playwright UI regression suites for web apps."
            ),
            "trap_us": (
                "SYNTHETIC made-up role evaluating LLM reasoning and tool use in Python. "
                "Remote (US only), US work authorization required."
            ),
        },
        skills_by_tier={
            "ideal": ["python", "sql"],
            "good": ["python", "postgresql", "sql"],
            "marginal": ["python", "typescript"],
            "trap_us": ["python", "sql"],
        },
        counts={"ideal": 6, "good": 5, "marginal": 4, "trap_us": 4},
    ),
    _ClusterSpec(
        cluster="go_rust_infra",
        role_family="infrastructure",
        titles_by_tier={
            "ideal": ("Go & Rust Distributed Systems Engineer", "Senior Platform Engineer (Go/Rust)"),
            "good": ("Go Backend Infrastructure Engineer", "Rust Systems Developer"),
            "marginal": ("Cloud DevOps Engineer", "Site Reliability Engineer"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role building fault-tolerant distributed control planes in Go and Rust "
                "running on Kubernetes, Docker, and PostgreSQL."
            ),
            "good": ("SYNTHETIC made-up role maintaining Go microservices and Rust data plane proxies on Linux."),
            "marginal": ("SYNTHETIC made-up role managing Terraform modules, CI/CD pipelines, and AWS monitoring."),
        },
        skills_by_tier={
            "ideal": ["go", "rust", "kubernetes", "docker", "postgresql"],
            "good": ["go", "rust", "linux"],
            "marginal": ["terraform", "aws", "ci/cd"],
        },
        counts={"ideal": 6, "good": 6, "marginal": 5},
    ),
    _ClusterSpec(
        cluster="ts_react_frontend",
        role_family="frontend",
        titles_by_tier={
            "ideal": ("Frontend Engineer (TypeScript/React)", "Senior React TypeScript Developer"),
            "good": ("Full Stack TypeScript Engineer", "Product UI Engineer"),
            "marginal": ("Angular Web Developer", "Technical UI Designer"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role building fast, accessible web interfaces in TypeScript, React, HTML, and CSS."
            ),
            "good": ("SYNTHETIC made-up role delivering full-stack TypeScript, React, and GraphQL features."),
            "marginal": ("SYNTHETIC made-up role creating static HTML/CSS prototypes and design system documentation."),
        },
        skills_by_tier={
            "ideal": ["typescript", "react", "html", "css"],
            "good": ["typescript", "react", "graphql"],
            "marginal": ["html", "css"],
        },
        counts={"ideal": 6, "good": 6, "marginal": 4},
    ),
    _ClusterSpec(
        cluster="data_eng",
        role_family="data",
        titles_by_tier={
            "ideal": ("Data Engineer (Spark/Kafka)", "Streaming Data Platform Engineer"),
            "good": ("Analytics Data Engineer", "Python ETL Engineer"),
            "marginal": ("Business Intelligence Analyst", "SQL Reporting Specialist"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role operating low-latency Kafka and Spark streaming pipelines in Python, "
                "SQL, and AWS."
            ),
            "good": ("SYNTHETIC made-up role building warehouse ingestion jobs with Python, SQL, and PostgreSQL."),
            "marginal": ("SYNTHETIC made-up role preparing weekly executive SQL dashboards and spreadsheet reports."),
        },
        skills_by_tier={
            "ideal": ["python", "sql", "spark", "kafka", "aws"],
            "good": ["python", "sql", "postgresql"],
            "marginal": ["sql"],
        },
        counts={"ideal": 6, "good": 5, "marginal": 4},
    ),
    _ClusterSpec(
        cluster="python_backend_india",
        role_family="backend",
        titles_by_tier={
            "ideal": ("Python FastAPI Backend Engineer", "Backend Engineer (Python/PostgreSQL)"),
            "good": ("Junior Backend Software Engineer", "API Platform Engineer"),
            "marginal": ("Java Spring Boot Backend Engineer", "PHP Web Backend Developer"),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role building FastAPI search APIs, async queues, and PostgreSQL schemas in Python."
            ),
            "good": ("SYNTHETIC made-up role maintaining backend REST services in Python with Docker and SQL."),
            "marginal": ("SYNTHETIC made-up role maintaining enterprise Java Spring Boot services and SQL databases."),
        },
        skills_by_tier={
            "ideal": ["python", "fastapi", "postgresql", "sql"],
            "good": ["python", "docker", "sql"],
            "marginal": ["java", "sql"],
        },
        counts={"ideal": 7, "good": 6, "marginal": 5},
    ),
    _ClusterSpec(
        cluster="fsharp_dotnet",
        role_family="backend",
        titles_by_tier={
            "ideal": ("F# Functional Backend Engineer", "Senior .NET & F# Engineer"),
            "good": (".NET 8 Cloud Platform Engineer",),
        },
        descriptions_by_tier={
            "ideal": (
                "SYNTHETIC made-up role writing functional financial pricing engines in F# and .NET 8 with CI/CD."
            ),
            "good": ("SYNTHETIC made-up role developing .NET 8 services with Azure, PostgreSQL, and automated CI/CD."),
        },
        skills_by_tier={
            "ideal": ["f#", ".net", "ci/cd"],
            "good": [".net", "postgresql", "ci/cd"],
        },
        counts={"ideal": 6, "good": 6},
    ),
    _ClusterSpec(
        cluster="distractor",
        role_family="other",
        titles_by_tier={
            "mobile": ("Android Kotlin Engineer", "iOS Swift Developer"),
            "pm": ("Associate Product Manager", "Technical Program Manager"),
            "sec": ("Application Security Engineer", "Cloud Security Analyst"),
            "salesforce": ("Salesforce CRM Administrator", "Enterprise ERP Consultant"),
        },
        descriptions_by_tier={
            "mobile": "SYNTHETIC made-up mobile product role building native Android and iOS consumer apps.",
            "pm": "SYNTHETIC made-up product management role owning roadmaps, user research, and sprint rituals.",
            "sec": "SYNTHETIC made-up security engineering role conducting threat modeling and SOC2 audits.",
            "salesforce": "SYNTHETIC made-up CRM role configuring Apex workflows and enterprise billing rules.",
        },
        skills_by_tier={
            "mobile": ["kotlin", "swift"],
            "pm": ["sql"],
            "sec": ["linux", "aws"],
            "salesforce": ["sql"],
        },
        counts={"mobile": 17, "pm": 16, "sec": 15, "salesforce": 12},
    ),
)

_SMOKE_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "id": "sq_p01",
        "kind": "persona",
        "split": "dev",
        "profile": {
            "skills": ["python", "pytorch", "sql"],
            "years_experience": 0,
            "seniority": ["entry", "intern"],
            "locations": {"countries": ["IN"], "cities": ["Bengaluru"], "remote_ok": True},
            "min_salary_inr": 800000,
            "apply_from": "IN",
        },
        "intent": "SYNTHETIC: First ML engineering job in India or remote after a CS degree",
        "notes": "SYNTHETIC: Remote-US-only postings are grade 0.",
        "target_cluster": "ml_entry_india",
    },
    {
        "id": "sq_p02",
        "kind": "persona",
        "split": "dev",
        "profile": {
            "skills": ["python", "fastapi", "postgresql"],
            "years_experience": 2,
            "seniority": ["entry", "mid"],
            "locations": {"countries": ["IN"], "cities": ["Bengaluru", "Hyderabad"], "remote_ok": True},
            "min_salary_inr": 1000000,
            "target_role": "backend engineer",
            "apply_from": "IN",
        },
        "intent": "SYNTHETIC: Early-career Python backend engineer in India",
        "notes": "SYNTHETIC: Java/PHP roles are marginal (grade 1).",
        "target_cluster": "python_backend_india",
    },
    {
        "id": "sq_a01",
        "kind": "adhoc",
        "split": "dev",
        "query": "python spark kafka data engineer",
        "notes": "SYNTHETIC: Streaming ETL data engineering roles.",
        "target_cluster": "data_eng",
    },
    {
        "id": "sq_a02",
        "kind": "adhoc",
        "split": "dev",
        "query": "typescript react frontend engineer",
        "notes": "SYNTHETIC: Modern TypeScript + React UI roles.",
        "target_cluster": "ts_react_frontend",
    },
    {
        "id": "sq_a03",
        "kind": "adhoc",
        "split": "dev",
        "query": "go rust kubernetes distributed systems",
        "notes": "SYNTHETIC: Control-plane infrastructure engineers using Go and Rust.",
        "target_cluster": "go_rust_infra",
    },
    {
        "id": "sq_h01",
        "kind": "hard",
        "split": "dev",
        "query": "C++ engineer, not embedded",
        "notes": "SYNTHETIC: Trap query — C#/.NET and embedded firmware postings are grade 0.",
        "target_cluster": "cpp_systems",
    },
    {
        "id": "sq_h02",
        "kind": "hard",
        "split": "dev",
        "query": "C# .NET 8 microservices engineer CI/CD",
        "notes": "SYNTHETIC: Trap query — C++ systems roles are grade 0.",
        "target_cluster": "csharp_dotnet",
    },
    {
        "id": "sq_h03",
        "kind": "hard",
        "split": "dev",
        "query": "F# functional backend .NET",
        "notes": "SYNTHETIC: Tests norm_tech handling of F# and .NET.",
        "target_cluster": "fsharp_dotnet",
    },
    {
        "id": "sq_p03",
        "kind": "persona",
        "split": "test",
        "profile": {
            "skills": ["typescript", "react"],
            "years_experience": 3,
            "seniority": ["mid", "senior"],
            "locations": {"countries": ["IN"], "cities": ["Pune"], "remote_ok": True},
            "target_role": "frontend engineer",
            "apply_from": "IN",
        },
        "intent": "SYNTHETIC: Mid-level frontend engineer in India",
        "notes": "SYNTHETIC: Held-out smoke test query.",
        "target_cluster": "ts_react_frontend",
    },
    {
        "id": "sq_a04",
        "kind": "adhoc",
        "split": "test",
        "query": "llm evaluation engineer remote",
        "notes": "SYNTHETIC: Held-out smoke test query; general QA is grade 1, US-only is grade 0.",
        "target_cluster": "llm_eval",
    },
    {
        "id": "sq_a05",
        "kind": "adhoc",
        "split": "test",
        "query": "fastapi postgresql search backend",
        "notes": "SYNTHETIC: Held-out smoke test query.",
        "target_cluster": "python_backend_india",
    },
    {
        "id": "sq_h04",
        "kind": "hard",
        "split": "test",
        "query": "embedded firmware C++ microcontroller",
        "notes": "SYNTHETIC: Held-out smoke test query; non-embedded C++ backend is grade 1.",
        "target_cluster": "embedded_cpp",
    },
)


def _location_for_tier(
    cluster: str,
    tier: str,
    rng: np.random.Generator,
) -> tuple[str, RemoteType, list[str], list[str], list[str]]:
    if tier == "trap_us":
        return "Remote (US only)", "remote", ["US"], [], ["US"]
    if cluster == "llm_eval" and tier in {"ideal", "good"}:
        return "Remote - Worldwide", "remote", ["IN"], [], ["*"]
    cities_in = ("Bengaluru", "Hyderabad", "Pune", "Mumbai")
    city = cities_in[int(rng.integers(0, len(cities_in)))]
    if float(rng.random()) < 0.35:
        return f"Remote - India ({city})", "remote", ["IN"], [city], ["IN", "*"]
    remote_type: RemoteType = "hybrid" if float(rng.random()) < 0.5 else "onsite"
    return f"{city}, India", remote_type, ["IN"], [city], ["IN"]


def _seniority_for_tier(cluster: str, tier: str, rng: np.random.Generator) -> tuple[Seniority, int]:
    if cluster == "ml_entry_india":
        if tier in {"ideal", "trap_us"}:
            sen: Seniority = "entry" if int(rng.integers(0, 2)) == 0 else "intern"
            return sen, 0
        if tier == "good":
            return "mid", 2
        return "senior", 6
    if tier == "ideal":
        sen_i: Seniority = "entry" if int(rng.integers(0, 2)) == 0 else "mid"
        return sen_i, 1
    if tier == "good":
        return "mid", 3
    return "senior", 5


def _build_records(seed: int = DEFAULT_SMOKE_SEED) -> tuple[list[dict[str, Any]], dict[int, tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    specs: list[tuple[_ClusterSpec, str]] = []
    for spec in _CLUSTERS:
        for tier, count in spec.counts.items():
            for _ in range(count):
                specs.append((spec, tier))
    assert len(specs) == 200, f"Expected 200 smoke postings, got {len(specs)}"
    perm = rng.permutation(len(specs))
    specs = [specs[int(i)] for i in perm]

    postings: list[dict[str, Any]] = []
    construction_tags: dict[int, tuple[str, str]] = {}

    for idx, (spec, tier) in enumerate(specs, start=1):
        company = _COMPANIES[(idx - 1) % len(_COMPANIES)]
        title_opts = spec.titles_by_tier[tier]
        title = title_opts[int(rng.integers(0, len(title_opts)))]
        skills = list(spec.skills_by_tier[tier])
        base_desc = spec.descriptions_by_tier[tier]
        location_raw, remote_type, countries, cities, eligible = _location_for_tier(spec.cluster, tier, rng)
        seniority, min_years = _seniority_for_tier(spec.cluster, tier, rng)

        salary_min = 900_000 + (idx % 6) * 300_000
        salary_max = salary_min + 500_000
        pay = f"INR {salary_min} - {salary_max} (1 YEAR)"
        description = (
            f"{base_desc} Company: {company}. Location: {location_raw}. "
            f"Skills: {', '.join(skills)}. Experience: {min_years}+ years."
        )
        posted_at = _BASE_TIME - timedelta(hours=(idx * 5) % (24 * 28))
        ext_id = f"smoke-{idx:04d}"
        digest_input = f"{title}|{company}|{location_raw}|{description}|{pay}".encode()
        content_hash_hex = hashlib.sha256(digest_input).hexdigest()

        postings.append(
            {
                "posting_id": idx,
                "source_kind": "synthetic",
                "board_token": "eval-smoke",
                "source_display_name": "SYNTHETIC eval smoke corpus",
                "external_id": ext_id,
                "url": f"https://example.invalid/smoke/jobs/{ext_id}",
                "apply_url": f"https://example.invalid/smoke/jobs/{ext_id}/apply",
                "title": title,
                "company": company,
                "company_norm": normalize_company(company),
                "location_raw": location_raw,
                "description": description,
                "pay": pay,
                "posted_at": posted_at.isoformat(),
                "first_seen_at": _BASE_TIME.isoformat(),
                "last_seen_at": _BASE_TIME.isoformat(),
                "content_hash": content_hash_hex,
                "title_norm": title.lower(),
                "role_family": spec.role_family,
                "seniority": seniority,
                "min_years": min_years,
                "remote_type": remote_type,
                "countries": countries,
                "cities": cities,
                "eligible_countries": eligible,
                "salary_min_inr": salary_min,
                "salary_max_inr": salary_max,
                "visa_sponsorship": None,
                "skills": skills,
            }
        )
        construction_tags[idx] = (spec.cluster, tier)

    return postings, construction_tags


def _grade_by_construction(target_cluster: str, posting_cluster: str, posting_tier: str) -> int:
    if target_cluster == "csharp_dotnet":
        if posting_cluster == "cpp_systems" and posting_tier == "trap_csharp":
            return 3
        if posting_cluster == "fsharp_dotnet" and posting_tier == "good":
            return 2
        if posting_cluster == "fsharp_dotnet" and posting_tier == "ideal":
            return 1
        return 0
    if target_cluster == "embedded_cpp":
        if posting_cluster == "cpp_systems" and posting_tier == "trap_embedded":
            return 3
        if posting_cluster == "cpp_systems" and posting_tier in {"ideal", "good"}:
            return 1
        return 0

    if posting_cluster != target_cluster:
        return 0
    if posting_tier == "ideal":
        return 3
    if posting_tier == "good":
        return 2
    if posting_tier == "marginal":
        return 1
    return 0


_PYTHON_SQL_CLUSTERS = frozenset({"ml_entry_india", "python_backend_india", "data_eng", "llm_eval"})
_SYSTEMS_DOTNET_CLUSTERS = frozenset({"cpp_systems", "fsharp_dotnet"})


def _build_qrels(
    postings: list[dict[str, Any]],
    construction_tags: dict[int, tuple[str, str]],
    *,
    seed: int = DEFAULT_SMOKE_SEED,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 1)
    qrels: list[dict[str, Any]] = []
    all_ids = [int(p["posting_id"]) for p in postings]

    for query_spec in _SMOKE_QUERIES:
        query_id = str(query_spec["id"])
        target_cluster = str(query_spec["target_cluster"])
        selected_ids: set[int] = set()

        for pid in all_ids:
            cluster, tier = construction_tags[pid]
            grade = _grade_by_construction(target_cluster, cluster, tier)
            is_cluster_trap = (
                cluster == target_cluster
                or (
                    target_cluster in {"csharp_dotnet", "embedded_cpp", "fsharp_dotnet"}
                    and cluster in _SYSTEMS_DOTNET_CLUSTERS
                )
                or (target_cluster in _PYTHON_SQL_CLUSTERS and cluster in _PYTHON_SQL_CLUSTERS)
            )
            if grade > 0 or is_cluster_trap:
                selected_ids.add(pid)

        # Add a deterministic sample of background negatives while leaving >80 postings unjudged
        # for pooling/unjudged coverage tests, and keeping dev judged@10 >= 0.95 for the smoke gate.
        remaining = [pid for pid in all_ids if pid not in selected_ids]
        sample_k = min(25, len(remaining))
        bg_sample = [int(x) for x in rng.choice(remaining, size=sample_k, replace=False)] if sample_k > 0 else []
        selected_ids.update(bg_sample)

        for pid in sorted(selected_ids):
            cluster, tier = construction_tags[pid]
            grade = _grade_by_construction(target_cluster, cluster, tier)
            qrels.append(
                {
                    "query_id": query_id,
                    "posting_id": pid,
                    "grade": grade,
                    "labelled_at": _BASE_TIME.isoformat().replace("+00:00", "Z"),
                    "round": 1,
                    "grader": "SYNTHETIC-by-construction",
                }
            )
    return qrels


def generate_smoke_corpus(out_dir: Path = SMOKE_DIR, *, seed: int = DEFAULT_SMOKE_SEED) -> dict[str, Path]:
    """Generate postings.jsonl, queries.yaml, and qrels.csv deterministically inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    postings, construction_tags = _build_records(seed=seed)
    qrels = _build_qrels(postings, construction_tags, seed=seed)

    postings_path = out_dir / "postings.jsonl"
    postings_lines = [json.dumps(row, separators=(",", ":")) for row in postings]
    postings_path.write_text("\n".join(postings_lines) + "\n", encoding="utf-8")

    yaml_queries = []
    for query_spec in _SMOKE_QUERIES:
        cleaned = {k: v for k, v in query_spec.items() if k != "target_cluster"}
        yaml_queries.append(cleaned)

    queries_path = out_dir / "queries.yaml"
    queries_header = (
        "# SYNTHETIC smoke queries for harness testing only. Never copy into eval/.\n"
        "# Grades in qrels.csv come strictly from how generate.py constructed each posting.\n"
    )
    queries_body = yaml.safe_dump(yaml_queries, sort_keys=False, allow_unicode=True)
    queries_path.write_text(queries_header + queries_body, encoding="utf-8")

    qrels_path = out_dir / "qrels.csv"
    with qrels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", "posting_id", "grade", "labelled_at", "round", "grader"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(qrels)

    return {
        "postings": postings_path,
        "queries": queries_path,
        "qrels": qrels_path,
    }


def build_smoke_snapshot(
    dest_dir: Path,
    *,
    smoke_dir: Path = SMOKE_DIR,
    encoder: TextEncoder | None = None,
) -> tuple[Path, Path, SnapshotManifest]:
    """Build a verified Parquet + manifest snapshot from `postings.jsonl` inside `dest_dir`."""
    limits = load_limits()
    active_encoder: TextEncoder
    is_fake_encoder: bool
    if encoder is None:
        active_encoder = DeterministicFakeEncoder(limits.embedding)
        is_fake_encoder = True
    else:
        active_encoder = encoder
        is_fake_encoder = isinstance(encoder, DeterministicFakeEncoder)

    emb_cfg = active_encoder.config
    postings_path = smoke_dir / "postings.jsonl"
    raw_rows = [json.loads(line) for line in postings_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    doc_texts = [
        format_document_text(
            title=str(row["title"]),
            company=str(row["company"]),
            skills=[str(s) for s in row["skills"]],
            description=str(row["description"]),
            max_description_tokens=emb_cfg.doc_max_description_tokens,
        )
        for row in raw_rows
    ]
    vectors = active_encoder.encode_documents(doc_texts, batch_size=32)

    snapshot_postings: list[SnapshotPosting] = []
    for row, doc_text, vec in zip(raw_rows, doc_texts, vectors, strict=True):
        content_hash = bytes.fromhex(str(row["content_hash"]))
        emb_hash = compute_embedding_content_hash(content_hash, doc_text=doc_text)
        snapshot_postings.append(
            SnapshotPosting(
                posting_id=int(row["posting_id"]),
                source_kind=str(row["source_kind"]),
                board_token=str(row["board_token"]),
                source_display_name=str(row["source_display_name"]),
                external_id=str(row["external_id"]),
                url=str(row["url"]),
                apply_url=row["apply_url"],
                title=str(row["title"]),
                company=str(row["company"]),
                company_norm=str(row["company_norm"]),
                location_raw=row["location_raw"],
                description=str(row["description"]),
                posted_at=datetime.fromisoformat(str(row["posted_at"])),
                first_seen_at=datetime.fromisoformat(str(row["first_seen_at"])),
                last_seen_at=datetime.fromisoformat(str(row["last_seen_at"])),
                content_hash=content_hash,
                title_norm=row["title_norm"],
                role_family=row["role_family"],
                seniority=row["seniority"],
                min_years=row["min_years"],
                remote_type=row["remote_type"],
                countries=row["countries"],
                cities=row["cities"],
                eligible_countries=row["eligible_countries"],
                salary_min_inr=row["salary_min_inr"],
                salary_max_inr=row["salary_max_inr"],
                visa_sponsorship=row["visa_sponsorship"],
                skills=list(row["skills"]),
                model_id=emb_cfg.model_id,
                embedding_content_hash=emb_hash,
                embedding=[float(x) for x in vec],
            )
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = dest_dir / "smoke_corpus.parquet"
    manifest_path = dest_dir / "smoke_manifest.json"
    model_info = EmbeddingModelInfo(
        id=emb_cfg.model_id,
        name=emb_cfg.name,
        dims=emb_cfg.dims,
        file_sha256=emb_cfg.files.model.sha256,
        doc_template=emb_cfg.doc_template,
    )
    manifest = write_snapshot_files(
        snapshot_postings,
        embedding_models=[model_info],
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        created_at=_BASE_TIME,
        git_commit="synthetic-smoke",
        is_synthetic=True,
        synthetic_fake_encoder=is_fake_encoder,
    )
    return parquet_path, manifest_path, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC smoke eval fixtures.")
    parser.add_argument("--out-dir", type=Path, default=SMOKE_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SMOKE_SEED)
    args = parser.parse_args(argv)
    paths = generate_smoke_corpus(out_dir=args.out_dir, seed=args.seed)
    print(f"SYNTHETIC smoke corpus generated: {', '.join(str(p) for p in paths.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
