"""Offline tests for quality.grounding_check: facts in the answer must be in the cited sources."""
import pytest

from quality import grounding_check

HADES = {"name": "Hades", "url": "https://rawg.io/games/hades-2018",
         "text": "Hades. Released: 2020-09-17. Genres: Action, RPG. Developers: Supergiant Games. "
                 "Publishers: Supergiant Games. Metacritic: 93."}
ELDEN = {"name": "Elden Ring", "url": "https://rawg.io/games/elden-ring",
         "text": "Elden Ring. Released: 2022-02-25. Genres: Action, RPG. Developers: FromSoftware. "
                 "Publishers: Bandai Namco Entertainment, FromSoftware. Metacritic: 94."}


def test_correct_cited_answer_passes():
    answer = ("Hades was developed by Supergiant Games and released on September 17, 2020 [S1]. "
              "It has a Metacritic score of 93 [S1].")
    result = grounding_check(answer, [HADES])
    assert result["passed"], result["issues"]
    assert result["checked"] >= 3 and result["supported"] == result["checked"]
    assert result["citations"] == [1]


def test_wrong_year_fails():
    result = grounding_check("Hades was released in 2021 [S1].", [HADES])
    assert not result["passed"]
    assert any("2021" in issue for issue in result["issues"])


def test_wrong_date_fails():
    result = grounding_check("Hades was released on September 18, 2020 [S1].", [HADES])
    assert not result["passed"]
    assert any("2020-09-18" in issue for issue in result["issues"])


def test_wrong_developer_fails():
    result = grounding_check("Hades was developed by FromSoftware [S1].", [HADES])
    assert not result["passed"]
    assert any("FromSoftware" in issue for issue in result["issues"])


def test_developer_supported_by_its_own_source():
    assert grounding_check("Elden Ring was developed by FromSoftware [S2].", [HADES, ELDEN])["passed"]


def test_fact_must_be_in_the_cited_source():
    result = grounding_check("Hades was released in 2022 [S1].", [HADES, ELDEN])
    assert not result["passed"]


def test_out_of_range_citation_fails():
    result = grounding_check("Hades was developed by Supergiant Games [S9].", [HADES, ELDEN])
    assert not result["passed"]
    assert any("[S9]" in issue for issue in result["issues"])


def test_no_citation_fails():
    result = grounding_check("Hades was developed by Supergiant Games.", [HADES])
    assert not result["passed"]
    assert any("citation" in issue.lower() for issue in result["issues"])


def test_abstention_without_sources_passes():
    result = grounding_check("The database does not contain a release date for Grand Theft Auto VI.", [])
    assert result["passed"] and result["abstained"]


def test_fullwidth_brackets_are_normalised():
    result = grounding_check("Hades was developed by Supergiant Games【S1】.", [HADES])
    assert result["passed"] and result["citations"] == [1]


@pytest.mark.parametrize("date_text", ["September 17, 2020", "Sept. 17, 2020", "17 Sep 2020",
                                       "2020‑09‑17", "Sep 17 2020"])
def test_date_formats_are_supported(date_text):
    result = grounding_check(f"Hades was released on {date_text} [S1].", [HADES])
    assert result["passed"], (date_text, result["issues"])
    assert result["checked"] >= 1


def test_table_rows_without_citations_use_cited_sources():
    table = ("| Game | Release |\n|---|---|\n| Hades | 2020-09-17 |\n| Elden Ring | 2022-02-25 |\n\n"
             "Sources: [S1] [S2]")
    assert grounding_check(table, [HADES, ELDEN])["passed"]
    wrong = table.replace("2022-02-25", "2022-02-26")
    assert not grounding_check(wrong, [HADES, ELDEN])["passed"]


def test_multi_citation_bracket():
    result = grounding_check("Hades (2020) and Elden Ring (2022) are action RPGs [S1, S2].", [HADES, ELDEN])
    assert result["passed"], result["issues"]
    assert result["citations"] == [1, 2]


def test_casual_negation_is_not_abstention():
    """'You don't have to...' is not the agent admitting the data is missing."""
    result = grounding_check("Hades was developed by Supergiant Games. You don't have to play Bastion first.",
                             [HADES])
    assert not result["abstained"] and not result["passed"]
