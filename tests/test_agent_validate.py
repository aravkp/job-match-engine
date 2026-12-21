"""Tests for agent/validate.py and one-repair-then-templated behaviour in agent/loop.py (T27)."""

from __future__ import annotations

from typing import Any

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.agent.loop import run_turn, user_text
from jobmatch.agent.tools import ToolContext
from jobmatch.agent.validate import (
    format_templated_postings,
    validate_final_answer,
)
from jobmatch.config import Settings
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm.fake import FakeLLMClient, make_fake_tool_call_response
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchService, load_postings_map
from tests.test_search_service import _insert_posting_with_embedding, _setup_model_and_source


@pytest.fixture()
def seeded(db_conn: Connection[TupleRow]) -> dict[str, int]:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "agent-validate")
    ids = {
        "examplecorp": _insert_posting_with_embedding(
            db_conn,
            encoder=encoder,
            source_id=source_id,
            external_id="val-1",
            title="Python Backend Engineer",
            location_raw="Bengaluru, India",
            description="SYNTHETIC Python backend engineer role building FastAPI services.",
            remote_type="hybrid",
            countries=["IN"],
            cities=["Bengaluru"],
            eligible_countries=["IN"],
            seniority="mid",
            min_years=2,
            salary_min_inr=1_800_000,
            salary_max_inr=2_400_000,
            skills=["python", "fastapi", "postgresql"],
        ),
        "acme_nosal": _insert_posting_with_embedding(
            db_conn,
            encoder=encoder,
            source_id=source_id,
            external_id="val-2",
            title="Platform Engineer",
            location_raw=None,
            description="SYNTHETIC Platform engineer working on cloud infrastructure.",
            remote_type="onsite",
            countries=None,
            cities=None,
            eligible_countries=None,
            seniority="senior",
            min_years=5,
            salary_min_inr=None,
            salary_max_inr=None,
            skills=["go", "kubernetes"],
        ),
    }
    db_conn.execute(
        "UPDATE postings SET company = 'Acme Labs', company_norm = 'acme labs' WHERE id = %s",
        (ids["acme_nosal"],),
    )
    refresh_lexeme_df(db_conn)
    return ids


def _ctx(db_conn: Connection[TupleRow], message: str = "SYNTHETIC python jobs") -> ToolContext:
    return ToolContext(
        conn=db_conn,
        search_service=SearchService(encoder=DeterministicFakeEncoder(), reranker=NoopReranker()),
        current_user_message=message,
    )


def test_valid_answer_with_exact_stored_fields_passes(db_conn: Connection[TupleRow], seeded: dict[str, int]) -> None:
    ctx = _ctx(db_conn)
    pid = seeded["examplecorp"]
    ctx.seen_job_ids.add(pid)

    answer, problem = validate_final_answer(
        {
            "text": (
                f"Examplecorp is hiring a Python Backend Engineer in Bengaluru, India (Hybrid), "
                f"paying ₹18,00,000 – ₹24,00,000 / yr (/jobs/{pid})."
            ),
            "cited_job_ids": [pid],
            "follow_up": "Would you like more Bengaluru roles?",
        },
        ctx,
    )
    assert problem is None and answer is not None and answer.cited_job_ids == [pid]


def test_salary_lpa_and_city_and_country_aliases_match_stored_fields(
    db_conn: Connection[TupleRow], seeded: dict[str, int]
) -> None:
    ctx = _ctx(db_conn)
    pid = seeded["examplecorp"]
    ctx.seen_job_ids.add(pid)

    answer, problem = validate_final_answer(
        {
            "text": "Role at Examplecorp in Bangalore, India paying 18-24 LPA.",
            "cited_job_ids": [pid],
        },
        ctx,
    )
    assert problem is None and answer is not None


@pytest.mark.parametrize(
    ("bad_text", "expected_fragment"),
    [
        ("Role at Examplecorp paying ₹30,00,000 / yr.", "salary"),
        ("Role at Examplecorp paying 15 LPA.", "salary"),
        ("Role at Examplecorp paying $120,000.", "annual INR"),
        ("Role at WrongCorp in Bengaluru paying ₹18,00,000.", "Company"),
        ("WrongCorp is hiring a Python Backend Engineer in Bengaluru.", "Company"),
        ("Role at Examplecorp in Mumbai paying ₹18,00,000.", "Location"),
        ("Examplecorp role, Location: London.", "Location"),
        ("Examplecorp offers a fully remote role in Bengaluru.", "Remote"),
    ],
)
def test_mismatched_salary_company_or_location_fails_validation(
    db_conn: Connection[TupleRow],
    seeded: dict[str, int],
    bad_text: str,
    expected_fragment: str,
) -> None:
    ctx = _ctx(db_conn)
    pid = seeded["examplecorp"]
    ctx.seen_job_ids.add(pid)

    answer, problem = validate_final_answer(
        {"text": bad_text, "cited_job_ids": [pid]},
        ctx,
    )
    assert answer is None and problem is not None
    assert expected_fragment.casefold() in problem.casefold()


def test_salary_claimed_when_stored_salary_is_null_fails(db_conn: Connection[TupleRow], seeded: dict[str, int]) -> None:
    ctx = _ctx(db_conn)
    pid = seeded["acme_nosal"]
    ctx.seen_job_ids.add(pid)

    answer, problem = validate_final_answer(
        {"text": "Acme Labs pays ₹20,00,000 per year.", "cited_job_ids": [pid]},
        ctx,
    )
    assert answer is None and problem is not None and "salary" in problem.casefold()

    # Claiming onsite and "not stated" location/salary passes.
    ok_answer, ok_problem = validate_final_answer(
        {"text": "Acme Labs is an on-site role; location and salary are not stated.", "cited_job_ids": [pid]},
        ctx,
    )
    assert ok_problem is None and ok_answer is not None


def test_invented_id_and_uncited_text_id_are_rejected(db_conn: Connection[TupleRow], seeded: dict[str, int]) -> None:
    ctx = _ctx(db_conn)
    pid = seeded["examplecorp"]
    other = seeded["acme_nosal"]
    ctx.seen_job_ids.add(pid)

    # Invented id in cited_job_ids
    ans1, err1 = validate_final_answer({"text": "Examplecorp role.", "cited_job_ids": [999999]}, ctx)
    assert ans1 is None and err1 is not None and "not returned by a tool" in err1

    # Tool-returned id omitted from cited_job_ids but referenced in text
    ctx.seen_job_ids.add(other)
    ans2, err2 = validate_final_answer(
        {"text": f"See /jobs/{pid} and job #{other}.", "cited_job_ids": [pid]},
        ctx,
    )
    assert ans2 is None and err2 is not None and "missing from cited_job_ids" in err2

    # Unreturned id referenced in text when cited_job_ids is empty
    ans3, err3 = validate_final_answer({"text": "Try job #888888.", "cited_job_ids": []}, ctx)
    assert ans3 is None and err3 is not None and "not returned by a tool" in err3


def test_invented_id_triggers_one_repair_then_succeeds_or_stops_for_templated_answer(
    db_conn: Connection[TupleRow], seeded: dict[str, int]
) -> None:
    pid = seeded["examplecorp"]
    ctx = _ctx(db_conn, "SYNTHETIC find python jobs")

    # 1) Tool returns pid, model cites invented id 999999, repair fixes it to pid.
    client_ok = FakeLLMClient(
        [
            make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s1")]),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp role.", "cited_job_ids": [999999]}, "f1")]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp in Bengaluru.", "cited_job_ids": [pid]}, "f2")]
            ),
        ],
        settings=Settings(_env_file=None),
    )
    outcome_ok = run_turn(
        client_ok,
        contents=[user_text("SYNTHETIC find python jobs")],
        system_instruction="SYNTHETIC",
        ctx=ctx,
        validate=validate_final_answer,
    )
    assert outcome_ok.reason == "answered" and outcome_ok.answer is not None
    assert outcome_ok.answer.cited_job_ids == [pid]
    assert outcome_ok.model_calls == 3

    # 2) Model fails validation twice -> exactly 1 repair attempt, then stops (even with 4-call budget).
    ctx2 = _ctx(db_conn, "SYNTHETIC find python jobs")
    client_fail = FakeLLMClient(
        [
            make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s1")]),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp role.", "cited_job_ids": [999999]}, "f1")]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Still citing wrong id.", "cited_job_ids": [888888]}, "f2")]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Should never be reached.", "cited_job_ids": [pid]}, "f3")]
            ),
        ],
        settings=Settings(_env_file=None),
    )
    outcome_fail = run_turn(
        client_fail,
        contents=[user_text("SYNTHETIC find python jobs")],
        system_instruction="SYNTHETIC",
        ctx=ctx2,
        validate=validate_final_answer,
    )
    assert outcome_fail.reason == "validation_failed" and outcome_fail.answer is None
    assert outcome_fail.model_calls == 3 and client_fail.request_count == 3

    templated = format_templated_postings(
        list(load_postings_map(db_conn, sorted(ctx2.seen_job_ids)).values()),
        header="Fallback:",
    )
    assert pid in templated.cited_job_ids
    assert "Examplecorp" in templated.text and "18,00,000" in templated.text


def test_mismatched_salary_triggers_one_repair_then_templated_answer(
    db_conn: Connection[TupleRow], seeded: dict[str, int]
) -> None:
    pid = seeded["examplecorp"]
    ctx = _ctx(db_conn, "SYNTHETIC python salary")
    client = FakeLLMClient(
        [
            make_fake_tool_call_response([("get_job", {"id": pid}, "g1")]),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp pays ₹40,00,000 / yr.", "cited_job_ids": [pid]}, "f1")]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp pays 50 LPA.", "cited_job_ids": [pid]}, "f2")]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Unreachable 3rd repair.", "cited_job_ids": [pid]}, "f3")]
            ),
        ],
        settings=Settings(_env_file=None),
    )
    outcome = run_turn(
        client,
        contents=[user_text("SYNTHETIC python salary")],
        system_instruction="SYNTHETIC",
        ctx=ctx,
        validate=validate_final_answer,
    )
    assert outcome.reason == "validation_failed" and outcome.answer is None
    assert outcome.model_calls == 3 and client.request_count == 3
    postings: list[Any] = list(load_postings_map(db_conn, [pid]).values())
    templated = format_templated_postings(postings, header="Could not verify:")
    assert "₹18,00,000 – ₹24,00,000 / yr" in templated.text and templated.cited_job_ids == [pid]
