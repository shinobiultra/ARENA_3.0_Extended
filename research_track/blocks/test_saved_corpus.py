"""Protect the experiment inputs even on a reader without a model or Torch."""

from hashlib import sha256

from . import saved_pages


def test_saved_pages_match_experiment_inputs():
    # Decoded page text in its original order, independent of JSON formatting.
    # An intentional refresh needs new results for all three consuming blocks.
    assert [sha256(page.encode("utf-8")).hexdigest() for page in saved_pages.read()] == [
        "2bd3d8363016c9184ea39768f62da22b79d30f9faf260dfb13f0a16f93e7f22f",
        "5aa783bb1ae8f40b93fa10af5a7489011abb7fe319940827e14150cdd7bd8f45",
        "35b55ccf112244158172bafab1a365fa3cc6b64c44f447223fc5325b5d006ace",
        "e484538016445d5aef3db8c40d5d5e3789e3d848d9d12b8bf3069b43b1f8e76c",
    ]
