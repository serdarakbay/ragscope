"""Project rule: no test is ever skipped. A skip would hide that a check never ran (e.g. Qdrant
down), so any skip is reported as a failure. Leave tests out on purpose with `-m` instead."""

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped and not hasattr(report, "wasxfail"):
        report.outcome = "failed"
        report.longrepr = f"skipped tests count as failures here: {report.longrepr}"
