"""Table-driven tests for jobmatch.extraction.skills."""

from __future__ import annotations

import time

import pytest

from jobmatch.extraction.skills import canonicalize_skill, extract_skills


@pytest.mark.parametrize(
    ("raw_skill", "expected"),
    [
        ("C++", "c++"),
        ("cpp", "c++"),
        ("cplusplus", "c++"),
        ("C#", "c#"),
        ("csharp", "c#"),
        (".NET", ".net"),
        ("dotnet", ".net"),
        ("ASP.NET Core", ".net"),
        ("F#", "f#"),
        ("fsharp", "f#"),
        ("Go", "go"),
        ("Golang", "go"),
        ("JS", "javascript"),
        ("JavaScript", "javascript"),
        ("TS", "typescript"),
        ("TypeScript", "typescript"),
        ("k8s", "kubernetes"),
        ("Kubernetes", "kubernetes"),
        ("Postgres", "postgresql"),
        ("sklearn", "scikit-learn"),
        ("C", "c"),
        ("", None),
        ("   ", None),
        ("unknown-buzzword", None),
    ],
)
def test_canonicalize_skill(raw_skill: str, expected: str | None) -> None:
    assert canonicalize_skill(raw_skill) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Senior C++ systems engineer", ["c++"]),
        ("Experience with C# and .NET Core", [".net", "c#"]),
        ("Functional backend in F# and PostgreSQL", ["f#", "postgresql"]),
        ("Embedded C developer working on RTOS", ["c"]),
        ("Strong C/C++ and Python skills", ["c", "c++", "python"]),
        ("C++20 and C# are different from .NET and C programming", [".net", "c", "c#", "c++"]),
        ("Go-to-market lead for enterprise SaaS", []),
        ("Go-To-Market Strategy Manager", []),
        ("Take our go to market playbook global", []),
        ("Go live with our customer success team and go beyond targets", []),
        ("Backend engineer building microservices in Go and Kubernetes", ["go", "kubernetes"]),
        ("Looking for a Golang developer (k8s, Docker, Postgres)", ["docker", "go", "kubernetes", "postgresql"]),
        ("Stack: python/go/rust with gRPC", ["go", "grpc", "python", "rust"]),
        ("Skills: C, C++, C#, .NET", [".net", "c", "c#", "c++"]),
        ("Skills: Python, C", ["c", "python"]),
        ("Skills: C++, C#, .NET", [".net", "c#", "c++"]),
        ("go and c++", ["c++", "go"]),
        ("go and .net", [".net", "go"]),
        ("C and C++", ["c", "c++"]),
        ("C, C#, .NET", [".net", "c", "c#"]),
        ("Skills: Series C, Python", ["python"]),
        ("Frontend with JS, TS, React.js, and Next.js", ["javascript", "nextjs", "react", "typescript"]),
        ("Frontend with TypeScript and JavaScript", ["javascript", "typescript"]),
        ("Series C startup hiring C-level advisor; visit careers.net", []),
        ("Tasks: (a) design (b) implement (c) ship", []),
        ("We take swift action on customer feedback.", []),
        ("Swift and accurate reporting.", []),
        ("Built with swift and accurate reporting.", []),
        ("Go above and beyond. You react quickly. Build guard rails. TS/SCI clearance.", []),
        ("Design power transformers for substations.", []),
        ("Python, Go, Rust", ["go", "python", "rust"]),
        ("React developer with TypeScript and Rails experience", ["react", "ruby", "typescript"]),
        ("PyTorch and Transformers models for NLP", ["huggingface", "pytorch"]),
        ("iOS engineer building apps with Swift and Objective-C", ["objective-c", "swift"]),
        ("Experience with swift and kotlin on mobile", ["kotlin", "swift"]),
        ("CI/CD pipelines with GitHub Actions and Terraform on AWS", ["aws", "ci/cd", "github actions", "terraform"]),
    ],
)
def test_extract_skills_table(text: str, expected: list[str]) -> None:
    assert extract_skills(text) == expected


def test_c_family_languages_produce_distinct_skills() -> None:
    cpp_skills = extract_skills("We build low-latency trading engines in C++.")
    csharp_skills = extract_skills("We build services in C#.")
    dotnet_skills = extract_skills("We maintain .NET applications.")
    c_skills = extract_skills("We write firmware in Embedded C.")

    assert cpp_skills == ["c++"]
    assert csharp_skills == ["c#"]
    assert dotnet_skills == [".net"]
    assert c_skills == ["c"]
    assert len({tuple(cpp_skills), tuple(csharp_skills), tuple(dotnet_skills), tuple(c_skills)}) == 4


@pytest.mark.parametrize(
    "hostile",
    ["skills:," * 10_000, "languages: a," * 6_000, "stack - x/" * 8_000, "skills: " + "python, " * 10_000],
)
def test_skill_list_cues_scan_in_bounded_time(hostile: str) -> None:
    # Before the 200-character bound, "languages: a," * 10_000 took 53 seconds.
    started = time.perf_counter()
    extract_skills(hostile)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    ("text", "skill"),
    # Lowercase, with no neighbouring language word, so only the "skills: ..." list pattern can match.
    [
        ("skills: sql, go", "go"),
        ("skills: sql, C", "c"),
        ("stack: sql, swift", "swift"),
        ("Skills:\nsql, go", "go"),
        ("skills: sql, react", "react"),
        ("stack: sql, rails", "ruby"),
        ("skills: sql, ts", "typescript"),
        ("stack: python, transformers", "huggingface"),
    ],
)
def test_skill_list_cues_still_match(text: str, skill: str) -> None:
    assert skill in extract_skills(text)
