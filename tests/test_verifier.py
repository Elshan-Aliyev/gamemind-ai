"""Offline tests for the Verifier (quality.check_quality) with a fake judge."""
from quality import check_quality

HADES = {"name": "Hades", "url": "https://rawg.io/games/hades-2018",
         "text": "Hades. Released: 2020-09-17. Developers: Supergiant Games. Metacritic: 93."}
GOOD = "Hades was developed by Supergiant Games and released on September 17, 2020 [S1]."


def judge_returning(accuracy, relevance, completeness, feedback=""):
    calls = []

    def judge(question, answer, sources):
        calls.append(question)
        return {"accuracy": accuracy, "relevance": relevance, "completeness": completeness,
                "feedback": feedback}
    judge.calls = calls
    return judge


def failing_judge(question, answer, sources):
    raise AssertionError("judge must not be called")


def test_skips_judge_when_grounding_fails():
    result = check_quality("Who developed Hades?", "Hades was made by FromSoftware.", [HADES],
                           judge=failing_judge)
    assert result["passed"] is False and result["retry_target"] == "summary"
    assert result["accuracy"] == 2 and result["grounding"]["passed"] is False
    assert "citation" in result["feedback"].lower()


def test_passes_when_grounded_and_judge_high():
    judge = judge_returning(5, 5, 4)
    result = check_quality("Who developed Hades?", GOOD, [HADES], judge=judge)
    assert result["passed"] and result["grounding"]["passed"] and len(judge.calls) == 1
    assert (result["accuracy"], result["relevance"], result["completeness"]) == (5, 5, 4)


def test_low_relevance_retries_via_plan():
    result = check_quality("Who developed Hades?", GOOD, [HADES], judge=judge_returning(5, 3, 5, "off topic"))
    assert not result["passed"] and result["retry_target"] == "plan"
    assert "off topic" in result["feedback"]


def test_low_accuracy_retries_via_summary():
    result = check_quality("Who developed Hades?", GOOD, [HADES], judge=judge_returning(3, 5, 5))
    assert not result["passed"] and result["retry_target"] == "summary"


def test_judge_failure_reports_verifier_unavailable():
    def broken(question, answer, sources):
        raise RuntimeError("Groq down")
    result = check_quality("Who developed Hades?", GOOD, [HADES], judge=broken)
    assert not result["passed"] and result["retry_target"] is None
    assert "Verifier unavailable" in result["feedback"]


def test_abstention_without_sources_passes_without_judge():
    result = check_quality("When does GTA VI release?",
                           "The database does not contain a release date for Grand Theft Auto VI.", [],
                           judge=failing_judge)
    assert result["passed"] and result["grounding"]["abstained"]


def test_missing_answer_fails():
    result = check_quality("Who developed Hades?", "", [HADES], judge=failing_judge)
    assert not result["passed"]


def test_scores_are_clamped():
    result = check_quality("Who developed Hades?", GOOD, [HADES], judge=judge_returning(9, 0, 5))
    assert result["accuracy"] == 5 and result["relevance"] == 1
