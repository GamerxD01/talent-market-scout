"""End-to-end runs of the compiled graph with mocked Adzuna and a fake LLM."""

from scout.graph import new_checkpointer  # a MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph
from scout.nodes.brief import sentence_is_grounded


def run_until_pause(graph, payload, config):
    result = graph.invoke(payload, config)
    return result, result.get("__interrupt__")


def test_clear_request_runs_straight_through(adzuna, fake_llm):
    graph = build_graph(new_checkpointer())
    config = {"configurable": {"thread_id": "clear"}}
    result, pause = run_until_pause(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve": True}, config)
    assert pause is None
    brief = result["brief"]
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.postings_analysed >= 30
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    # skills merged across spellings, counted once per posting
    assert brief.recommendations.top_skills[:3] == ["Power BI", "PostgreSQL", "SQL"] or set(brief.recommendations.top_skills[:3]) == {"Power BI", "PostgreSQL", "SQL"}
    # the LLM's invented "9999" in the pay sentence was rejected for the template
    pay = [i for i in brief.insights if "pay" in i.text.lower() and "9999" not in i.text]
    assert all("9999" not in i.text for i in brief.insights) and pay
    for ins in brief.insights:
        assert ins.n_postings >= 0 and ins.confidence in {"High", "Medium", "Low"}
    assert brief.recommendations.salary_band.min is not None


def test_interrupt_and_resume_on_same_thread(adzuna, fake_llm):
    saver = new_checkpointer()
    graph = build_graph(saver)
    config = {"configurable": {"thread_id": "texas"}}
    result, pause = run_until_pause(graph, {"raw_request": "Engineer, Texas", "auto_approve": True}, config)
    assert pause is not None
    assert pause[0].value["type"] == "clarify" and len(pause[0].value["questions"]) == 2
    assert graph.get_state(config).next == ("clarify",)     # paused, state saved in the checkpointer

    # A NEW graph object with the same checkpointer + thread id resumes the paused run
    graph2 = build_graph(saver)
    result = graph2.invoke(Command(resume="Software engineer, Austin"), config)
    brief = result["brief"]
    assert brief.role == "Software Engineer"
    assert brief.run_notes.answers_given == ["Software engineer, Austin"]
    assert len(brief.run_notes.questions_asked) == 1
    assert brief.recommendations.salary_band.currency == "USD"


def test_vague_answers_are_bounded_then_assumed(adzuna, fake_llm):
    fake_llm.vague_answers = True
    graph = build_graph(new_checkpointer())
    config = {"configurable": {"thread_id": "vague"}}
    _, pause = run_until_pause(graph, {"raw_request": "Engineer, Texas", "auto_approve": True}, config)
    _, pause = run_until_pause(graph, Command(resume="idk, any"), config)
    assert pause is not None                                  # asks once more
    result, pause = run_until_pause(graph, Command(resume="whatever"), config)
    assert pause is None                                      # then stops asking
    notes = result["brief"].run_notes
    assert len(notes.answers_given) == 2
    assert any("software engineer" in a.lower() for a in notes.assumptions)


def test_too_few_postings_broadens_twice_then_honest_brief(fake_llm):
    import respx
    from tests.conftest import FakeAdzuna

    empty = FakeAdzuna(total=0)
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url__regex=r"https://api\.adzuna\.com/v1/api/jobs/.*").mock(side_effect=empty)
        graph = build_graph(new_checkpointer())
        result = graph.invoke({"raw_request": "Underwater Welder, Bangalore", "auto_approve": True}, {"configurable": {"thread_id": "niche"}})
    brief = result["brief"]
    assert brief.run_notes.broaden_retries_used == 2
    assert brief.run_notes.postings_analysed == 0
    assert len(brief.insights) == 1 and brief.insights[0].confidence == "Low" and brief.insights[0].n_postings == 0
    assert brief.recommendations.salary_band.min is None
    # the broadened searches really were wider: whole state, then older postings
    wheres = {c.get("where") for c in empty.calls}
    assert "Karnataka" in wheres


def test_more_than_200_postings_are_batched(fake_llm):
    import respx
    from tests.conftest import FakeAdzuna

    big = FakeAdzuna(total=180)
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url__regex=r"https://api\.adzuna\.com/v1/api/jobs/.*").mock(side_effect=big)
        graph = build_graph(new_checkpointer())
        # three title variants x 2 pages -> well over 200 unique postings
        fake_llm_plan = fake_llm
        from scout.models import SearchPlan
        original = fake_llm_plan.__call__

        def plan_two_titles(schema, messages):
            if schema is SearchPlan:
                return SearchPlan(title_variants=["Data Analyst", "Analyst Data", "Analyst, Data"], country="in", where="Bangalore", currency="INR", target_postings=400)
            return original(schema, messages)

        from scout import llm
        from tests.conftest import FakeToolModel
        llm.set_overrides(structured=plan_two_titles, tool_model=FakeToolModel)
        result = graph.invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve": True}, {"configurable": {"thread_id": "big"}})
    assert result["analysis"]["n_postings"] > 200
    assert result["analysis"]["n_batches"] == 2
    assert len(result["batch_results"]) == 2


def test_plan_approval_pause_with_edits(adzuna, fake_llm):
    graph = build_graph(new_checkpointer())
    config = {"configurable": {"thread_id": "approve"}}
    _, pause = run_until_pause(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve": False}, config)
    assert pause[0].value["type"] == "approve_plan"
    result = graph.invoke(Command(resume={"approved": True, "edits": {"where": "Mumbai", "max_days_old": 14}}), config)
    assert result["search_plan"].where == "Mumbai" and result["search_plan"].max_days_old == 14
    assert {c.get("where") for c in adzuna.calls} == {"Mumbai"}


def test_store_remembers_country_between_runs(adzuna, fake_llm):
    store = InMemoryStore()
    graph = build_graph(new_checkpointer(), store=store)
    graph.invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve": True, "user_id": "csm1"}, {"configurable": {"thread_id": "s1"}})
    assert store.get(("preferences", "csm1"), "defaults").value == {"country": "in", "currency": "INR"}
    result = graph.invoke({"raw_request": "Data Analyst, Pune", "auto_approve": True, "user_id": "csm1"}, {"configurable": {"thread_id": "s2"}})
    assert result["preferences"]["country"] == "in"


def test_llm_outage_still_produces_a_brief(adzuna):
    from scout import llm

    def broken(schema, messages):
        raise RuntimeError("provider down")

    class BrokenTools:
        def __init__(self, tools):
            pass

        def invoke(self, messages):
            raise RuntimeError("provider down")

    llm.set_overrides(structured=broken, tool_model=BrokenTools)
    graph = build_graph(new_checkpointer())
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve": True}, {"configurable": {"thread_id": "down"}})
    brief = result["brief"]
    assert brief.run_notes.postings_analysed > 0
    assert any("failed" in w for w in brief.run_notes.warnings)
    assert brief.recommendations.top_skills  # keyword fallback found skills


def test_grounding_check():
    fact = {"template": "Median pay is ₹6.5L; 42 postings.", "numbers": {"n": 42}}
    assert sentence_is_grounded("About 42 postings pay a median of ₹6.5L.", fact)
    assert not sentence_is_grounded("About 50 postings pay ₹7L.", fact)


def test_persistent_checkpointer_resumes_after_restart(adzuna, fake_llm, tmp_path):
    from scout.graph import persistent_checkpointer

    db = str(tmp_path / "cp.db")
    config = {"configurable": {"thread_id": "persist"}}
    graph = build_graph(persistent_checkpointer(db))
    result = graph.invoke({"raw_request": "Engineer, Texas", "auto_approve": True}, config)
    assert result.get("__interrupt__")
    del graph  # simulate the process exiting

    fresh = build_graph(persistent_checkpointer(db))  # new connection, new graph
    assert fresh.get_state(config).next == ("clarify",)
    result = fresh.invoke(Command(resume="Software engineer, Austin"), config)
    assert result["brief"].role == "Software Engineer"
