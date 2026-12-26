"""Training data for the LoRA: planning, filters, choice and split, with fake models."""

import importlib.util
import json
from pathlib import Path

import pytest

from ragscope.data.dataset import Doc
from ragscope.generate.answer import ABSTAIN_PHRASE, Answer, build_prompt
from ragscope.generate.lora_data import (
    check_disjoint,
    choose,
    draw,
    plan,
    reject_reason,
    split_by_paper,
    to_example,
)
from ragscope.llm import FakeLLM

spec = importlib.util.spec_from_file_location(
    "make_lora_data", Path(__file__).resolve().parents[1] / "scripts" / "make_lora_data.py"
)
make_lora_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_lora_data)

DOCS = {i: Doc(i, f"Title {i}", f"Abstract {i}.") for i in "abcdefgh"}


def item(paper, kind="answerable"):
    return {
        "qid": f"{kind}-{paper}",
        "question": f"What about {paper}?",
        "type": kind,
        "gold": paper if kind == "answerable" else None,
        "source_id": paper,
        "split": "train",
        "jaccard": 0.1,
        "flagged": False,
        "fallback": False,
    }


def answer(text, cited=(), invalid=(), abstained=False):
    return Answer(text, list(cited), list(invalid), abstained, not cited, 0.1, False, "fake", "m")


def yes(pairs):
    return [0.9] * len(pairs)


# --- planning ---


def test_draw_is_seeded_and_ignores_input_order():
    ids = [f"p{i}" for i in range(50)]
    assert draw(ids, 10, 1) == draw(ids[::-1], 10, 1)
    assert len(draw(ids, 10, 1)) == 10
    assert draw(ids, 10, 1) != draw(ids, 10, 2)


def test_draw_barely_changes_when_the_set_grows():
    ids = [f"p{i}" for i in range(100)]
    assert len(draw(ids[:99], 20, 1) & draw(ids, 20, 1)) >= 19


def test_plan_keeps_the_right_paper_or_removes_it_and_fills_up():
    items = [item("a"), item("b"), item("c", "trap"), item("d", "trap")]
    ranking = {i["qid"]: list("abcdefgh") for i in items}
    questions, missed = plan(items, ranking, k=3, withheld_share=0.25, seed=0)
    assert missed == 0
    by_kind = {}
    for q in questions:
        by_kind.setdefault(q["kind"], []).append(q)
    assert {k: len(v) for k, v in by_kind.items()} == {"answerable": 1, "withheld": 1, "trap": 2}
    [kept], [withheld] = by_kind["answerable"], by_kind["withheld"]
    assert kept["context"] == ["a", "b", "c"]
    # Still k sources, or the number of sources would give the answer away.
    assert withheld["context"] == [d for d in "abcd" if d != withheld["paper"]]
    assert all(q["context"] == ["a", "b", "c"] for q in by_kind["trap"])


def test_plan_leaves_out_answerable_questions_whose_paper_was_not_found():
    items = [item("h"), item("a")]
    ranking = {i["qid"]: list("abcdefgh") for i in items}
    questions, missed = plan(items, ranking, k=3, withheld_share=0.0, seed=0)
    assert [q["qid"] for q in questions] == ["answerable-a"]
    assert missed == 1


def test_plan_takes_evaluation_papers_out_of_the_sources():
    [q], _ = plan([item("a")], {"answerable-a": list("abcde")}, k=3, withheld_share=0, seed=0,
                  exclude=frozenset("b"))  # fmt: skip
    assert q["context"] == ["a", "c", "d"]


def test_plan_needs_enough_sources():
    with pytest.raises(ValueError, match="answerable-a"):
        plan([item("a")], {"answerable-a": ["a", "b"]}, k=3, withheld_share=0.0, seed=0)


def test_plan_refuses_a_share_larger_than_the_answerable_questions():
    items = [item("a"), item("b", "trap"), item("c", "trap"), item("d", "trap")]
    with pytest.raises(ValueError, match="withheld"):
        plan(items, {i["qid"]: list("abcde") for i in items}, k=3, withheld_share=0.5, seed=0)


def test_check_disjoint_names_the_set_and_the_paper():
    check_disjoint([item("a")], {"calib": {"b"}})
    with pytest.raises(ValueError, match="calib.*a"):
        check_disjoint([item("a"), item("c", "trap")], {"answer": {"x"}, "calib": {"a", "b"}})
    with pytest.raises(ValueError, match="confirm"):  # traps count too
        check_disjoint([item("c", "trap")], {"confirm": {"c"}})


# --- filters ---

QUESTION = {"qid": "answerable-a", "kind": "answerable", "gold": "a", "context": ["a", "b"]}


@pytest.mark.parametrize(
    ("ans", "reason"),
    [
        (answer("One thing [1]. Another [2].", ["a", "b"]), None),
        (answer("**One** thing [1]", ["a"]), None),
        (answer(""), "empty"),
        (answer(ABSTAIN_PHRASE, abstained=True), "abstained"),
        (answer("One thing [1, 7].", ["a"], [7]), "invalid_citation"),
        (answer("One thing [1]. Another thing.", ["a"]), "uncited_sentence"),
        (answer("One thing [2].", ["b"]), "right_paper_not_cited"),
        (answer("One thing [1] and the", ["a"]), "cut_off"),
    ],
)
def test_reject_reason_answerable(ans, reason):
    assert reject_reason(QUESTION, ans) == reason


@pytest.mark.parametrize("kind", ["withheld", "trap"])
@pytest.mark.parametrize(
    ("ans", "reason"),
    [
        (answer(ABSTAIN_PHRASE, abstained=True), None),
        (answer(f" {ABSTAIN_PHRASE}\n", abstained=True), None),
        (answer(f"Sorry. {ABSTAIN_PHRASE}", abstained=True), "not_the_abstain_phrase"),
        (answer("not enough evidence in the corpus", abstained=True), "not_the_abstain_phrase"),
        (answer("One thing [1].", ["a"]), "not_the_abstain_phrase"),
        (answer(""), "empty"),
    ],
)
def test_reject_reason_unanswerable(kind, ans, reason):
    assert reject_reason(QUESTION | {"kind": kind, "gold": None}, ans) == reason


# --- choice ---


def test_choose_takes_the_first_sample_that_passes():
    good, better = answer("First [1].", ["a"]), answer("Second [1].", ["a"])
    kept, stats = choose([QUESTION], [[answer("No source.")], [good], [better]], DOCS, yes)
    assert kept == {"answerable-a": good}
    assert stats["answerable"]["questions"] == 1
    assert stats["answerable"]["samples"] == 3
    assert stats["answerable"]["passed"] == 2
    assert stats["answerable"]["kept"] == 1
    assert stats["answerable"]["rejected"] == {"uncited_sentence": 1}


def test_choose_needs_every_sentence_supported_by_one_of_its_sources():
    text = "First [1, 2]. Second [2]."
    asked = []

    def score(pairs):
        asked.extend(pairs)
        # First: source b supports it. Second: its only source does not.
        return [0.1, 0.8, 0.49]

    kept, stats = choose([QUESTION], [[answer(text, ["a", "b"])]], DOCS, score)
    assert asked == [
        ("Title a\nAbstract a.", "First [1, 2]."),
        ("Title b\nAbstract b.", "First [1, 2]."),
        ("Title b\nAbstract b.", "Second [2]."),
    ]
    assert kept == {}
    assert stats["answerable"]["rejected"] == {"not_supported": 1}
    kept, _ = choose([QUESTION], [[answer(text, ["a", "b"])]], DOCS, lambda p: [0.1, 0.8, 0.5])
    assert list(kept) == ["answerable-a"]


def test_choose_does_not_score_rejected_or_unanswerable_samples():
    trap = {"qid": "trap-c", "kind": "trap", "gold": None, "context": ["a", "b"]}
    asked = []
    samples = [[answer("No source."), answer(ABSTAIN_PHRASE, abstained=True)]]
    kept, stats = choose([QUESTION, trap], samples, DOCS, lambda p: asked.extend(p) or [])
    assert asked == []
    assert list(kept) == ["trap-c"]
    assert stats["trap"] | {"questions": 1, "kept": 1} == stats["trap"]


def test_choose_reports_sentences_of_sampled_and_kept_answers():
    long = answer("One [1]. Two [1]. Three.", ["a"])
    _, stats = choose([QUESTION], [[long], [answer("One [1].", ["a"])]], DOCS, yes)
    assert stats["answerable"]["mean_sentences"] == {"sampled": 2.0, "kept": 1.0}


# --- output ---


def test_to_example_is_the_prompt_the_model_gets_when_it_answers():
    q = QUESTION | {"question": "What?", "paper": "a"}
    row = to_example(q, answer(" First [1].\n", ["a"]), DOCS, "m3-v1")
    sources = [{"title": f"Title {d}", "text": f"Abstract {d}."} for d in "ab"]
    system, prompt = build_prompt("What?", sources)
    assert row["messages"] == [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "First [1]."},
    ]
    assert (row["qid"], row["kind"], row["paper"]) == ("answerable-a", "answerable", "a")


def test_split_by_paper_never_divides_a_paper():
    rows = [{"qid": f"{k}-{p}", "paper": f"p{p}"} for p in range(20) for k in ("x", "y")]
    train, val = split_by_paper(rows, 0.1, seed=3)
    assert len(val) == 4 and len(train) == 36
    assert not {r["paper"] for r in train} & {r["paper"] for r in val}
    assert (train, val) == split_by_paper(rows, 0.1, seed=3)


# --- the script, with a fake model ---


def options(tmp_path, *extra):
    args = ["--out-dir", str(tmp_path / "out"), "--samples", "2", "--val-share", "0.5"]
    return make_lora_data.parse_args([*args, *extra])


def reply(prompt, system):
    if "What about c?" in prompt:
        return ABSTAIN_PHRASE
    return "It works [1]."  # source 1 is always paper a


def test_build_writes_both_files_and_a_summary(tmp_path):
    items = [item("a"), item("b"), item("c", "trap")]
    rankings = {i["qid"]: list("abcdefgh") for i in items}
    llms = [FakeLLM(reply, seed=s) for s in (42, 43)]
    args = options(tmp_path, "--withheld-share", "0")
    summary = make_lora_data.build(items, rankings, DOCS, llms, yes, args, k=3)
    rows = {
        name: [json.loads(line) for line in (tmp_path / "out" / f"{name}.jsonl").open()]
        for name in ("train", "validation")
    }
    kept = {r["qid"]: r["messages"][-1]["content"] for part in rows.values() for r in part}
    # The answers about b cite a, so both are rejected.
    assert kept == {"answerable-a": "It works [1].", "trap-c": ABSTAIN_PHRASE}
    assert [llm.calls for llm in llms] == [3, 3]
    assert summary["examples"] == {
        "train": {"trap": 1} if rows["train"][0]["kind"] == "trap" else {"answerable": 1},
        "validation": {"trap": 1} if rows["validation"][0]["kind"] == "trap" else {"answerable": 1},
    }
    assert summary["by_kind"]["answerable"]["rejected"] == {"right_paper_not_cited": 2}
    assert json.loads((tmp_path / "out" / "summary.json").read_text("utf-8")) == summary


def test_rankings_are_reused_and_only_missing_ones_searched(tmp_path):
    path = tmp_path / "sources.jsonl"
    asked = []

    def search(question):
        asked.append(question)
        return ["a", "b"]

    make_lora_data.load_rankings(path, [item("a")], lambda: search)
    got = make_lora_data.load_rankings(path, [item("a"), item("b")], lambda: search)
    assert got == {"answerable-a": ["a", "b"], "answerable-b": ["a", "b"]}
    assert asked == ["What about a?", "What about b?"]
    # Everything is known: the search is not even loaded.
    make_lora_data.load_rankings(path, [item("a")], lambda: pytest.fail("loaded"))
    # A question written again under the same id needs its own search.
    make_lora_data.load_rankings(path, [item("a") | {"question": "New?"}], lambda: search)
    assert asked[-1] == "New?"


def test_other_sets_must_all_exist(tmp_path):
    for name in ("answer", "calib"):
        (tmp_path / f"{name}_set.jsonl").write_text(json.dumps(item("a")) + "\n", "utf-8")
    with pytest.raises(FileNotFoundError, match="confirm"):
        make_lora_data.papers_of_other_sets(tmp_path)
    (tmp_path / "confirm_set.jsonl").write_text(json.dumps(item("b", "trap")) + "\n", "utf-8")
    assert make_lora_data.papers_of_other_sets(tmp_path) == {
        "answer": {"a"}, "calib": {"a"}, "confirm": {"b"}
    }  # fmt: skip


def test_samples_differ_by_seed_so_the_cache_and_the_server_tell_them_apart(tmp_path):
    args = options(tmp_path, "--temperature", "0.9")
    llms = make_lora_data.make_samplers(Path("configs/llm/vllm.yaml"), tmp_path, args)
    assert [llm.seed for llm in llms] == [42, 43]
    assert {llm.temperature for llm in llms} == {0.9}
    assert len({llm._key("p", "s") for llm in llms}) == 2


def write_corpus(folder, train, other):
    rows = [
        {"id": d.id, "title": d.title, "abstract": d.text, "authors": "", "date": "",
         "categories": "", "url": ""}
        for d in DOCS.values()
    ]  # fmt: skip
    rankings = [
        {"qid": i["qid"], "question": i["question"], "ranking": list("abcdefgh")} for i in train
    ]
    files = {
        "corpus": rows,
        "latency_queries": [],
        "train_set": train,
        "lora/sources": rankings,
        **{f"{name}_set": other for name in ("answer", "calib", "confirm")},
    }
    (folder / "lora").mkdir()
    for name, content in files.items():
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in content))


def run_main(monkeypatch, folder):
    monkeypatch.setattr("ragscope.data.arxiv.ARXIV_DIR", folder)
    monkeypatch.setattr(make_lora_data, "make_client", lambda cfg, cache: FakeLLM(reply))
    monkeypatch.setattr(make_lora_data, "nli_entailment", lambda model, pairs: yes(pairs))
    monkeypatch.setattr("sys.argv", ["make_lora_data.py", "--withheld-share", "0"])
    make_lora_data.main()


def test_main_goes_from_question_files_to_examples(monkeypatch, tmp_path):
    copied = item("d") | {"jaccard": 0.9}  # the question copies its abstract: not used
    write_corpus(tmp_path, [item("a"), item("c", "trap"), copied], [item("b")])
    run_main(monkeypatch, tmp_path)
    summary = json.loads((tmp_path / "lora" / "summary.json").read_text("utf-8"))
    assert summary["questions"] == 2
    assert [summary["by_kind"][k]["kept"] for k in ("answerable", "withheld", "trap")] == [1, 0, 1]
    # Paper b belongs to other sets, so it is no source here either.
    train = (tmp_path / "lora" / "train.jsonl").read_text("utf-8")
    assert "Title a" in train and "Title b" not in train


def test_main_refuses_a_paper_of_another_set(monkeypatch, tmp_path):
    write_corpus(tmp_path, [item("a"), item("b")], [item("b")])
    with pytest.raises(ValueError, match="other question sets.*b"):
        run_main(monkeypatch, tmp_path)
    assert not (tmp_path / "lora" / "train.jsonl").exists()
