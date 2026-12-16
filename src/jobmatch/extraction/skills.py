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
    "huggingface": ("huggingface", "hugging face", "transformers"),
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
    "react": ("react", "reactjs", "react.js"),
    "redis": ("redis",),
    "ruby": ("ruby", "ruby on rails", "rails"),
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
    "typescript": ("typescript", "ts"),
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
SKILL_ALIASES["node"] = "nodejs"
SKILL_ALIASES["spark"] = "spark"

_SAFE_PREFIX = r"(?<![A-Za-z0-9_+#.-])"
_SAFE_SUFFIX = r"(?![A-Za-z0-9_+#])(?!(?:\.[A-Za-z0-9_]))"


def _compile_alias_patterns() -> dict[str, tuple[re.Pattern[str], ...]]:
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for canonical, aliases in CANONICAL_SKILL_ALIASES.items():
        patterns: list[re.Pattern[str]] = []
        for alias in aliases:
            escaped = re.escape(alias).replace(r"\ ", r"\s+")
            patterns.append(re.compile(f"{_SAFE_PREFIX}{escaped}{_SAFE_SUFFIX}", re.IGNORECASE))
        compiled[canonical] = patterns
    return {k: tuple(v) for k, v in compiled.items()}


_SKILL_PATTERNS = _compile_alias_patterns()

_LIST_CUE = r"\b(?:skills?|languages?|stack)\s{0,20}[:\-]\s{0,20}(?:[^\n.;]{0,200}?[,/&][ \t]{0,20})?"
# The "skills: a, b, go" lists look at most 200 characters past the cue, so a description full of cues is scanned
# in linear time; an unbounded lazy scan rescanned to the end of the text from every cue.

# Contextual matchers for bare "Go" to avoid matching English prose like "go-to-market",
# "go to market", "go beyond", "ready to go", or "go live".
_TECH_NEIGHBOR_ALT = (
    r"(?:python|rust|java|javascript|typescript|c\+\+|c#|\.net|ruby|scala|kotlin|sql|"
    r"kubernetes|k8s|docker|terraform|grpc|graphql|aws|gcp|postgresql|redis|kafka)"
)
_GO_REJECT_PHRASES_RE = re.compile(
    r"\bgo(?:[-\s]+to[-\s]+market|[-\s]+live|[-\s]+getter|[-\s]+no[-\s]+go)\b",
    re.IGNORECASE,
)
_GO_TECH_PHRASE_RE = re.compile(
    rf"(?:"
    rf"(?<![A-Za-z0-9_+#.-])go\s+(?:programming|language|engineer|developer|programmer|backend|"
    rf"microservices|services|codebase|runtime|sdk)\b"
    rf"|(?<![A-Za-z0-9_+#.-]){_TECH_NEIGHBOR_ALT}\s*(?:,|/|&|\band\b|\bor\b)\s*go(?![A-Za-z0-9_+#-])"
    rf"|(?<![A-Za-z0-9_+#.-])go\s*(?:,|/|&|\band\b|\bor\b)\s*{_TECH_NEIGHBOR_ALT}(?![A-Za-z0-9_+#-])"
    rf"|{_LIST_CUE}go(?![A-Za-z0-9_+#-])"
    rf")",
    re.IGNORECASE,
)
_GO_TITLECASE_RE = re.compile(
    r"(?<![A-Za-z0-9_+#.-])Go(?![A-Za-z0-9_+#-])"
    r"(?!\s+(?:to|beyond|ahead|through|into|from|on|for|with|live|fast|further|"
    r"out|up|down|back|away|far|big|deep|wrong|well|there|here|all|get|figure|"
    r"home|public|green|global|digital|native|mobile)\b)"
)
_GO_PROSE_PREFIX_RE = re.compile(
    r"\b(?:let|to|will|can|could|would|should|may|might|must|you|we|they|who|where|when|how|"
    r"ready\s+to|way\s+to|as\s+you|as\s+we|on\s+the)\s+$",
    re.IGNORECASE,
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

# Contextual matchers for "Swift" so English prose ("take swift action") is not matched as the language.
_SWIFT_NEIGHBOR_ALT = (
    r"(?:ios|xcode|objective-c|obj-c|kotlin|flutter|react\s+native|uikit|swiftui|"
    r"cocoa|python|java|go|golang|rust|typescript|c\+\+|dart)"
)
_SWIFT_REJECT_PHRASES_RE = re.compile(
    r"\b(?:taylor\s+swift|"
    r"swift\s+(?:action|actions|response|responses|decision|decisions|resolution|resolutions|"
    r"execution|delivery|transition|recovery|feedback|turnaround|progress|movement|justice|"
    r"change|changes|shift|shifts|onboarding|adoption|communication|remediation|escalation|"
    r"wind|winds|water|current|currents|kick|kicks|blow|blows|fox))\b",
    re.IGNORECASE,
)
_SWIFT_TECH_PHRASE_RE = re.compile(
    rf"(?:"
    rf"(?<![A-Za-z0-9_+#.-])swift\s+(?:developer|engineer|programmer|code|codebase|sdk|concurrency)\b"
    rf"|(?<![A-Za-z0-9_+#.-]){_SWIFT_NEIGHBOR_ALT}\s*(?:,|/|&|\band\b|\bor\b)\s*swift(?![A-Za-z0-9_+#-])"
    rf"|(?<![A-Za-z0-9_+#.-])swift\s*(?:,|/|&|\band\b|\bor\b)\s*{_SWIFT_NEIGHBOR_ALT}(?![A-Za-z0-9_+#-])"
    rf"|{_LIST_CUE}swift(?![A-Za-z0-9_+#-])"
    rf"|\b(?:in|using|with)\s+swift(?=(?:\s*[.,;/)]|\s+(?:and|or)\b|$))"
    rf")",
    re.IGNORECASE,
)
_SWIFT_TITLECASE_RE = re.compile(r"(?<![A-Za-z0-9_+#.-])Swift(?![A-Za-z0-9_+#-])")


def canonicalize_skill(raw_skill: str) -> str | None:
    """Normalise a raw skill name or alias onto its canonical skill key, or return None."""
    cleaned = " ".join(raw_skill.strip().casefold().split())
    if not cleaned:
        return None
    return SKILL_ALIASES.get(cleaned)


def _has_go_language(text: str) -> bool:
    sanitized = _GO_REJECT_PHRASES_RE.sub(" ", text)
    if _GO_TECH_PHRASE_RE.search(sanitized):
        return True
    for match in _GO_TITLECASE_RE.finditer(sanitized):
        prefix = sanitized[max(0, match.start() - 24) : match.start()]
        if _GO_PROSE_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _has_c_language(text: str) -> bool:
    for match in _C_TECH_PHRASE_RE.finditer(text):
        c_pos = next((match.start(i) for i in range(1, 7) if match.start(i) != -1), match.start())
        prefix = text[max(0, c_pos - 24) : c_pos]
        if _C_BAD_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _has_swift_language(text: str) -> bool:
    sanitized = _SWIFT_REJECT_PHRASES_RE.sub(" ", text)
    return bool(_SWIFT_TECH_PHRASE_RE.search(sanitized) or _SWIFT_TITLECASE_RE.search(sanitized))


def extract_skills(text: str) -> list[str]:
    """Extract sorted, deduplicated canonical skill names from posting text."""
    if not text or not text.strip():
        return []

    found: set[str] = set()
    for canonical, patterns in _SKILL_PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            found.add(canonical)

    if "go" not in found and _has_go_language(text):
        found.add("go")
    if "c" not in found and _has_c_language(text):
        found.add("c")
    if "swift" not in found and _has_swift_language(text):
        found.add("swift")

    return sorted(found)
