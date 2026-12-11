
from core.preprocessing.central_preprocessing import ci_smoke_test


def test_ci_smoke_test():
    assert (
        ci_smoke_test()
        == "SecureSight CI: central_preprocessing is working!"
    )
