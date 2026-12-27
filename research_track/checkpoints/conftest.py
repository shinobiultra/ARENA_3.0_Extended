"""Keep offline model fixtures independent of the host's optional kernel cache."""

import pytest


@pytest.fixture
def no_hub_kernels(monkeypatch):
    """Direct Python calls must work even outside the suite's offline shell."""

    def reject(*args, **kwargs):
        pytest.fail("The staged snapshots do not include optional Hub kernels")

    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    monkeypatch.setattr("transformers.modeling_utils.kernelize", reject)
