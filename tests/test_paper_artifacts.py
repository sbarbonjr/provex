from scripts.check_paper_results import verify


def test_committed_headline_results_match_the_manuscript() -> None:
    checked = verify()
    assert len(checked) == 15
