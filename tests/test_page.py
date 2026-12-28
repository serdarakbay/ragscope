"""The script of the web page, run by node (CI has it) with a stand-in for the browser."""

import json
import subprocess
from pathlib import Path

PAGE = Path(__file__).parents[1] / "src" / "ragscope" / "api" / "static" / "index.html"
BROWSER = """
const elements = {}, handlers = {};
const element = id => elements[id] ??= { value: id === "q" ? "hi" : "", options: [], hidden: true,
  addEventListener: (what, f) => { handlers[id + what] = f; }, replaceChildren() {}, append() {},
  scrollIntoView() {} };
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


DOM = Path(__file__).parent / "fixtures" / "page_dom.js"


def run_page(then: str) -> dict:
    """Runs the script of the page, then `then`, which must print one JSON object."""
    script = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    run = subprocess.run(
        ["node", "-"],
        input=DOM.read_text(encoding="utf-8") + script + then,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def reply(answer: str, abstract: str = "", evidence: list | None = None, **more) -> str:
    title = r"The Schr\"odinger bridge"
    paper = {"rank": 1, "doc_id": "d1", "title": title, "abstract": abstract, "date": "2026-01-02"}
    paper |= {"authors": r"Deniz G\"und\"uz, Oktay Karaku\c{s}", "url": "https://arxiv.org/abs/d1"}
    body = {
        "answer": answer,
        "citations": [{"n": 1, "doc_id": "d1", "title": title}] if "[1]" in answer else [],
        "evidence": evidence or [],
        "invalid_citations": [],
        "abstained": False,
        "abstain_reason": None,
        "uncited": "[1]" not in answer,
        "truncated": False,
        "evidence_score": None,
        "results": [paper],
        "trace": {"stages": {}},
        "timings_ms": {},
    }
    return json.dumps(body | more)


def test_a_click_on_a_citation_opens_its_sentence():
    # The server counts characters like Python: one for the emoji, two in JavaScript.
    answer, abstract = (
        "\U0001f600 It works [1]. More.",
        "\U0001f600 First. It uses \\emph{two} steps. Last.",
    )
    start = abstract.index("It uses")
    found = {"at": answer.index("["), "n": 1, "start": start, "end": abstract.index(" Last")}
    out = run_page(
        f"show({reply(answer, abstract, [found])});"
        """const b = elements.answer.all("cite")[0]; b.on.click();
        const card = elements.answer.all("evidence")[0], open = elements.answer.textContent;
        const kids = card.kids.map(k => k.textContent); b.on.click();
        console.log(JSON.stringify({ kids, open, closed: elements.answer.textContent }));"""
    )
    assert out["kids"][0] == "It uses two steps."
    assert out["kids"][1].endswith("source 1: The Schrödinger bridge")
    assert out["open"].index("[1].") < out["open"].index("It uses") < out["open"].index("More.")
    assert out["closed"] == answer


def test_names_and_titles_show_letters_instead_of_latex():
    out = run_page(
        f"show({reply('Yes [1].')});"
        r"""const more = ["Gro{\\ss}mann", "Gr{\\'e}gory", "{\\L}ojasiewicz",
          "95\\% of $x_{ab}\\%$", "a {set} of"].map(tidy);
        const papers = elements.papers.textContent, based = elements.based.textContent;
        console.log(JSON.stringify({ papers, based, more }));"""
    )
    assert "Deniz Gündüz, Oktay Karakuş" in out["papers"]
    assert "Schrödinger" in out["papers"] and "Schrödinger" in out["based"]
    assert out["more"][:3] == ["Großmann", "Grégory", "Łojasiewicz"]
    assert out["more"][3:] == [r"95% of $x_{ab}\%$", "a set of"]


def test_the_result_scrolls_into_view_and_an_empty_answer_says_so():
    out = run_page(
        f"show({reply('')});"
        "const answer = elements.answer.textContent, why = elements.why.textContent;"
        "console.log(JSON.stringify({ scrolled, answer, why }));"
    )
    assert out["scrolled"] == ["out"]
    assert out["answer"].startswith("The model returned no answer") and out["why"] == ""


def test_a_server_with_other_papers_says_that_the_scores_do_not_hold():
    out = run_page(
        """const note = () => elements["answers-note"]?.textContent ?? "";
        measured = { n_docs: 200000 }; papersHere = 200000; warnOtherPapers(); const same = note();
        papersHere = 5000; warnOtherPapers(); const other = note();
        elements["answers-note"].textContent = "Measured with an earlier version.";
        warnOtherPapers(); const kept = note();
        warnOtherPapers(); const once = note();
        console.log(JSON.stringify({ same, other, kept, once }));"""
    )
    assert out["same"] == "" and out["other"].startswith("This server searches 5,000 papers.")
    assert out["kept"].startswith("This server searches 5,000 papers.")
    assert "Measured with an earlier version." in out["kept"]
    assert out["once"] == out["kept"]


def test_filtered_example_does_not_leak_when_filters_are_hidden():
    out = run_page(
        """$("filters").hidden = true;
        $("category").value = "";
        $("busy").hidden = true;
        api = async () => [{
          question: "Q?", filter: { categories: ["cs.RO"], date_from: "2026-01-01" },
          reply: """
        + reply("Yes [1].")
        + """
        }];
        showExamples().then(() => {
          document.querySelector("#examples ul").kids[0].kids[0].on.click();
          const cat = $("category").value, df = $("date_from").value;
          console.log(JSON.stringify({ cat, df }));
        });"""
    )
    assert out == {"cat": "", "df": ""}


def test_a_refusal_opens_the_closest_paper():
    refusal = reply("Not enough evidence in the corpus.", abstained=True, abstain_reason="model")
    out = run_page(
        f"""const opened = () => elements.papers.kids.map(li => !!li.kids.at(-1).open);
        show({reply("Yes [1].")}); const answered = opened();
        show({refusal}); const why = elements.why.textContent;
        console.log(JSON.stringify({{ answered, refused: opened(), why }}));"""
    )
    assert out["answered"] == [False] and out["refused"] == [True]
    assert "Compare the details of your question with the papers below" in out["why"]


def test_text_that_only_looks_like_an_accent_stays_readable():
    raw = [r"\underline{U}nified", r"radiologists\' workload", r"Dr\. Kernel", r"Don\'t"]
    raw += [r"costs \$5 for $\mathrm{GF}(2)$", r"\v{S}koda, \c c, Fran\c{c}ois, Jos\'e", r"$\beta$"]
    out = run_page(f"console.log(JSON.stringify({json.dumps(raw)}.map(tidy)));")
    assert out[:4] == ["Unified", "radiologists' workload", "Dr. Kernel", "Don't"]
    assert out[4:] == [r"costs $5 for $\mathrm{GF}(2)$", "Škoda, ç, François, José", r"$\beta$"]
