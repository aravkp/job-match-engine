"""Canonical skills dictionary, alias normalisation, and boundary-safe text matching."""

from __future__ import annotations

import re

# Canonical skill name -> tuple of lowercase aliases (excluding ambiguous single-token
# skills like bare "c" and bare "go" which have dedicated contextual matchers below).
CANONICAL_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    ".net": (".net", "dotnet", ".net core", "dotnet core", "asp.net", "asp.net core"),
    "airflow": ("airflow", "apache airflow"),
    "angular": ("angular", "angularjs"),
    "ansible": ("ansible",),
    "aws": ("aws", "amazon web services"),
    "azure": ("azure", "microsoft azure"),
    "bash": ("bash", "shell scripting"),
    "bigquery": ("bigquery", "big query"),
    "c": ("c programming", "c language", "embedded c", "ansi c", "c99", "c11", "c17"),
    "c#": ("c#", "csharp", "c-sharp"),
    "c++": ("c++", "cpp", "cplusplus", "c++11", "c++14", "c++17", "c++20"),
    "ci/cd": ("ci/cd", "cicd", "ci cd"),
    "clickhouse": ("clickhouse",),
    "css": ("css", "css3"),
    "cuda": ("cuda",),
    "dart": ("dart",),
    "databricks": ("databricks",),
    "dbt": ("dbt",),
    "django": ("django",),
    "docker": ("docker",),
    "dynamodb": ("dynamodb",),
    "elasticsearch": ("elasticsearch", "elastic search"),
    "elixir": ("elixir",),
    "f#": ("f#", "fsharp", "f-sharp"),
    "fastapi": ("fastapi",),
    "flask": ("flask",),
    "flutter": ("flutter",),
    "gcp": ("gcp", "google cloud", "google cloud platform"),
    "git": ("git",),
    "github actions": ("github actions",),
    "go": ("golang",),
    "graphql": ("graphql",),
    "grpc": ("grpc",),
    "hadoop": ("hadoop",),
    "haskell": ("haskell",),
    "html": ("html", "html5"),
    "huggingface": ("huggingface", "hugging face"),
    "java": ("java",),
    "javascript": ("javascript", "js", "ecmascript"),
    "kafka": ("kafka", "apache kafka"),
    "kotlin": ("kotlin",),
    "kubernetes": ("kubernetes", "k8s"),
    "langchain": ("langchain",),
    "linux": ("linux",),
    "llm": ("llm", "llms", "large language model", "large language models"),
    "mongodb": ("mongodb", "mongo"),
    "mysql": ("mysql",),
    "nextjs": ("next.js", "nextjs"),
    "nodejs": ("node.js", "nodejs"),
    "numpy": ("numpy",),
    "objective-c": ("objective-c", "objective c", "obj-c"),
    "onnx": ("onnx", "onnx runtime", "onnxruntime"),
    "pandas": ("pandas",),
    "perl": ("perl",),
    "pgvector": ("pgvector",),
    "php": ("php",),
    "polars": ("polars",),
    "postgresql": ("postgresql", "postgres"),
    "prometheus": ("prometheus",),
    "pydantic": ("pydantic",),
    "pyspark": ("pyspark",),
    "python": ("python", "python3"),
    "pytorch": ("pytorch",),
    "rabbitmq": ("rabbitmq",),
    "rag": ("rag", "retrieval-augmented generation", "retrieval augmented generation"),
    "react": ("reactjs", "react.js", "react native"),
    "redis": ("redis",),
    "ruby": ("ruby", "ruby on rails"),
    "rust": ("rust",),
    "scala": ("scala",),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "snowflake": ("snowflake",),
    "spark": ("apache spark",),
    "spring": ("spring boot", "springboot", "spring framework"),
    "sql": ("sql",),
    "sqlite": ("sqlite",),
    "svelte": ("svelte", "sveltekit"),
    "swift": ("swift programming", "swift language", "swiftui"),
    "tailwind": ("tailwind", "tailwindcss", "tailwind css"),
    "tensorflow": ("tensorflow",),
    "terraform": ("terraform",),
    "typescript": ("typescript",),
    "vue": ("vue", "vuejs", "vue.js"),
}

# Direct alias lookup (used by canonicalize_skill, including single-token aliases "c" and "go").
SKILL_ALIASES: dict[str, str] = {
    alias: canonical for canonical, aliases in CANONICAL_SKILL_ALIASES.items() for alias in aliases
}
for _canonical in CANONICAL_SKILL_ALIASES:
    SKILL_ALIASES.setdefault(_canonical, _canonical)
SKILL_ALIASES["c"] = "c"
SKILL_ALIASES["go"] = "go"
SKILL_ALIASES["swift"] = "swift"
SKILL_ALIASES["react"] = "react"
SKILL_ALIASES["rails"] = "ruby"
SKILL_ALIASES["ts"] = "typescript"
SKILL_ALIASES["transformers"] = "huggingface"
SKILL_ALIASES["node"] = "nodejs"
SKILL_ALIASES["spark"] = "spark"

_SAFE_PREFIX = r"(?<![A-Za-z0-9_+#.-])"
_SAFE_SUFFIX = r"(?![A-Za-z0-9_+#])(?!(?:\.[A-Za-z0-9_]))"


def _compile_combined_skill_pattern() -> re.Pattern[str]:
    """Compile a single linear-pass regex across all unambiguous aliases (longest alias first)."""
    all_aliases = sorted(
        (alias for aliases in CANONICAL_SKILL_ALIASES.values() for alias in aliases),
        key=len,
        reverse=True,
    )
    escaped = "|".join(re.escape(alias).replace(r"\ ", r"\s+") for alias in all_aliases)
    return re.compile(f"{_SAFE_PREFIX}({escaped}){_SAFE_SUFFIX}", re.IGNORECASE)


_COMBINED_SKILL_RE = _compile_combined_skill_pattern()

_LIST_CUE = r"\b(?:skills?|languages?|stack)\s{0,20}[:\-]\s{0,20}(?:[^\n.;]{0,200}?[,/&][ \t]{0,20})?"
# The "skills: a, b, go" lists look at most 200 characters past the cue, so a description full of cues is scanned
# in linear time; an unbounded lazy scan rescanned to the end of the text from every cue.


def _compile_contextual_skill_pattern(
    alias: str,
    *,
    nouns: str,
    neighbors: str,
    extra: str = "",
) -> re.Pattern[str]:
    """Positive-context matcher for ambiguous skill words (tech phrase, tech neighbor, or skills list cue)."""
    prefix = r"(?<![A-Za-z0-9_+#.-])"
    suffix = r"(?![A-Za-z0-9_+#-])(?!(?:\.[A-Za-z0-9_]))"
    sep = r"\s*(?:,|/|&|\band\b|\bor\b)\s*"
    parts = [
        rf"{prefix}{alias}\s+(?:{nouns})\b",
        rf"{prefix}(?:{neighbors}){sep}{alias}{suffix}",
        rf"{prefix}{alias}{sep}(?:{neighbors}){suffix}",
        rf"{_LIST_CUE}{alias}{suffix}",
    ]
    if extra:
        parts.append(extra)
    return re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)


_CONTEXTUAL_SKILL_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "go",
        "go",
        _compile_contextual_skill_pattern(
            "go",
            nouns=r"programming|language|engineer|developer|programmer|backend|microservices|services|codebase|runtime|sdk",
            neighbors=(
                r"python|rust|java|javascript|typescript|c\+\+|c#|\.net|ruby|scala|kotlin|sql|"
                r"kubernetes|k8s|docker|terraform|grpc|graphql|aws|gcp|postgresql|redis|kafka"
            ),
        ),
    ),
    (
        "swift",
        "swift",
        _compile_contextual_skill_pattern(
            "swift",
            nouns=r"programming|language|developer|engineer|programmer|code|codebase|sdk|concurrency",
            neighbors=(
                r"ios|xcode|objective-c|obj-c|kotlin|flutter|react\s+native|uikit|swiftui|"
                r"cocoa|python|java|go|golang|rust|typescript|c\+\+|dart"
            ),
            extra=r"(?-i:\b(?:in|using|with)\s+Swift)(?=\s*(?:[.,;/)]|$))",
        ),
    ),
    (
        "react",
        "react",
        _compile_contextual_skill_pattern(
            "react",
            nouns=r"developer|engineer|programmer|hooks?|components?|router|query|redux|js|frontend|front-end|ui|app|apps|codebase|sdk",
            neighbors=(
                r"js|ts|javascript|typescript|next\.js|nextjs|node\.js|nodejs|redux|graphql|"
                r"html|css|tailwind|tailwindcss|vue|angular|svelte|python|ruby|rails|django|"
                r"fastapi|flask|go|golang|rust|java"
            ),
        ),
    ),
    (
        "ruby",
        "rails",
        _compile_contextual_skill_pattern(
            "rails",
            nouns=r"developer|engineer|programmer|app|apps|api|backend|framework|monolith|codebase|stack|migrations?",
            neighbors=(
                r"ruby|postgresql|postgres|mysql|redis|sidekiq|rspec|graphql|react|"
                r"javascript|js|typescript|ts|docker|kubernetes|k8s|aws|gcp"
            ),
        ),
    ),
    (
        "typescript",
        "ts",
        _compile_contextual_skill_pattern(
            "ts",
            nouns=r"developer|engineer|codebase|compiler|types|interfaces",
            neighbors=(
                r"js|javascript|react|reactjs|react\.js|next\.js|nextjs|node\.js|nodejs|"
                r"vue|angular|svelte|python|go|golang|rust|graphql|html|css|tailwind"
            ),
        ),
    ),
    (
        "huggingface",
        "transformers",
        _compile_contextual_skill_pattern(
            "transformers",
            nouns=r"library|libraries|model|models|pipeline|pipelines|architecture|huggingface|hugging\s+face",
            neighbors=(
                r"pytorch|tensorflow|huggingface|hugging\s+face|langchain|llm|llms|"
                r"nlp|bert|gpt|onnx|cuda|python|scikit-learn|sklearn"
            ),
        ),
    ),
)

# Contextual matchers for bare uppercase "C" so "C++", "C#", "Series C", "C-level",
# and "(a) ... (b) ... (c)" do not match the C programming language.
_C_NEIGHBOR_ALT = (
    r"(?:c\+\+|c#|\.net|python|rust|go|golang|java|assembly|linux|embedded|rtos|firmware|"
    r"verilog|vhdl|cuda|bash|shell|perl)"
)
_C_SUFFIX = r"(?![A-Za-z0-9_+#-])(?!(?:\.[A-Za-z0-9_]))"
_C_TECH_PHRASE_RE = re.compile(
    rf"(?:"
    rf"(?<![A-Za-z0-9_+#.-])(C)\s*/\s*C\+\+(?![A-Za-z0-9_+#-])"
    rf"|(?<![A-Za-z0-9_+#.-])(C)\s+(?i:programming|language|code|compiler|developer|engineer|runtime|library|libraries)\b"
    rf"|(?<![A-Za-z0-9_+#.-])(?i:{_C_NEIGHBOR_ALT})\s*(?:,|/|&|\b(?i:and|or)\b)\s*(C){_C_SUFFIX}"
    rf"|(?<![A-Za-z0-9_+#.-])(C)\s*(?:,|/|&|\b(?i:and|or)\b)\s*(?i:{_C_NEIGHBOR_ALT})(?![A-Za-z0-9_+#-])"
    rf"|\b(?i:in|using|with|written\s+in)\s+(C)(?=(?:\s*[.,;/)]|\s+(?i:and|or)\b|$))"
    rf"|(?i:{_LIST_CUE})(C){_C_SUFFIX}"
    rf")"
)
_C_BAD_PREFIX_RE = re.compile(
    r"\b(?:Series|Option|Part|Track|Section|Grade|Class|Plan|Schedule|Appendix|Vitamin|Hepatitis|Type|Model)\s+$",
    re.IGNORECASE,
)


def canonicalize_skill(raw_skill: str) -> str | None:
    """Normalise a raw skill name or alias onto its canonical skill key, or return None."""
    cleaned = " ".join(raw_skill.strip().casefold().split())
    if not cleaned:
        return None
    return SKILL_ALIASES.get(cleaned)


def _has_c_language(text: str) -> bool:
    for match in _C_TECH_PHRASE_RE.finditer(text):
        c_pos = next((match.start(i) for i in range(1, 7) if match.start(i) != -1), match.start())
        prefix = text[max(0, c_pos - 24) : c_pos]
        if _C_BAD_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def format_skill_display(skill: str) -> str:
    """Return a clean human-readable display name for a canonical or raw skill."""
    canonical = canonicalize_skill(skill) or " ".join(skill.strip().casefold().split())
    return _SKILL_DISPLAY_NAMES.get(canonical, canonical.title() if canonical else "")


_SKILL_DISPLAY_NAMES: dict[str, str] = {
    ".net": ".NET",
    "aws": "AWS",
    "bigquery": "BigQuery",
    "c": "C",
    "c#": "C#",
    "c++": "C++",
    "ci/cd": "CI/CD",
    "clickhouse": "ClickHouse",
    "css": "CSS",
    "cuda": "CUDA",
    "dynamodb": "DynamoDB",
    "f#": "F#",
    "fastapi": "FastAPI",
    "gcp": "GCP",
    "github actions": "GitHub Actions",
    "graphql": "GraphQL",
    "grpc": "gRPC",
    "html": "HTML",
    "huggingface": "Hugging Face",
    "javascript": "JavaScript",
    "llm": "LLM",
    "mongodb": "MongoDB",
    "mysql": "MySQL",
    "nextjs": "Next.js",
    "nodejs": "Node.js",
    "numpy": "NumPy",
    "objective-c": "Objective-C",
    "onnx": "ONNX",
    "pgvector": "pgvector",
    "php": "PHP",
    "postgresql": "PostgreSQL",
    "pyspark": "PySpark",
    "pytorch": "PyTorch",
    "rag": "RAG",
    "scikit-learn": "scikit-learn",
    "sql": "SQL",
    "sqlite": "SQLite",
    "tensorflow": "TensorFlow",
    "typescript": "TypeScript",
}


def extract_skills(text: str) -> list[str]:
    """Extract sorted, deduplicated canonical skill names from posting text."""
    if not text or not text.strip():
        return []

    found: set[str] = set()
    for match in _COMBINED_SKILL_RE.finditer(text):
        key = " ".join(match.group(1).casefold().split())
        canonical = SKILL_ALIASES.get(key)
        if canonical is not None:
            found.add(canonical)

    lowered = text.casefold()
    for canonical, needle, pattern in _CONTEXTUAL_SKILL_PATTERNS:
        if canonical not in found and needle in lowered and pattern.search(text):
            found.add(canonical)
    if "c" not in found and "C" in text and _has_c_language(text):
        found.add("c")

    return sorted(found)
