"""Project rule: no test is ever skipped. A skip would hide that a check never ran (e.g. Qdrant
down), so any skip, in a test or while collecting a module, is reported as a failure.
Leave tests out on purpose with `-m` instead."""

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped and not hasattr(report, "wasxfail"):
        report.outcome = "failed"
        report.longrepr = f"skipped tests count as failures here: {report.longrepr}"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.skipped:  # e.g. pytest.importorskip or a module-level pytest.skip
        report.outcome = "failed"
        report.longrepr = f"skipped modules count as failures here: {report.longrepr}"
