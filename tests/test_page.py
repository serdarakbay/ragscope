"""The script of the web page, run by node (CI has it) with a stand-in for the browser."""

import json
import subprocess
from pathlib import Path

PAGE = Path(__file__).parents[1] / "src" / "ragscope" / "api" / "static" / "index.html"
BROWSER = """
const elements = {}, handlers = {};
const element = id => elements[id] ??= { value: id === "q" ? "hi" : "", options: [], hidden: true,
  addEventListener: (what, f) => { handlers[id + what] = f; }, replaceChildren() {}, append() {} };
const document = { getElementById: element, createElement: () => element("new"),
  querySelectorAll: () => [], querySelector: () => null };
const fetch = (path, options) => {
  if (options) { console.log(options.body); process.exit(0); }
  return new Promise(() => {});  // /config never arrives
};
"""


def test_a_question_before_the_settings_load_uses_the_defaults_of_the_server():
    script = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    submit = "handlers.formsubmit({ preventDefault() {}, submitter: { value: 'search' } });"
    run = subprocess.run(
        ["node", "-e", BROWSER + script + submit],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"query": "hi", "trace_depth": 10}
