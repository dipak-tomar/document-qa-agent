from langchain_core.messages import AIMessage

from docagent.agent.answerers import AnswerDraft, ExtractiveAnswerer
from docagent.agent.graph import REFUSAL
from docagent.service import DocAgentService
from tests.fakes import ScriptedChatModel


class FixedAnswerer:
    """Answerer that returns pre-set drafts (or raises), to test the validate step."""

    def __init__(self, *drafts):
        self.drafts = list(drafts)
        self.feedback: list[str] = []

    def answer(self, question, evidence, feedback=""):
        self.feedback.append(feedback)
        item = self.drafts.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _service(service: DocAgentService, model=None, answerer=None) -> DocAgentService:
    return DocAgentService(
        service.settings,
        store=service.store,
        embedder=service.embedder,
        model=model or service.model,
        answerer=answerer or service.answerer,
    )


def test_offline_answer_cites_the_right_page(service):
    answer = service.ask("How many days of annual leave do full-time employees receive?")
    assert answer.answerable
    assert "22 days" in answer.answer
    assert [(c.filename, c.page) for c in answer.citations] == [("halden_employee_handbook.pdf", 2)]
    assert answer.tool_calls[0].startswith("search_documents(")


def test_offline_refuses_when_nothing_matches(service):
    answer = service.ask("Who won the football world cup in 1966?")
    assert not answer.answerable
    assert answer.citations == []


def test_doc_ids_restrict_retrieval(service):
    k2 = next(d for d in service.list_documents() if d.filename.startswith("kestrel"))
    answer = service.ask("How many days of annual leave do employees receive?", doc_ids=[k2.id])
    assert all(c.doc_id == k2.id for c in answer.citations)


def test_agent_tool_calls_are_executed_and_become_citable_evidence(service):
    # The model asks to read page 6 of the handbook, then stops.
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_page",
                        "id": "c1",
                        "args": {"filename": "halden_employee_handbook.pdf", "page": 6},
                    }
                ],
            ),
            AIMessage(content="DONE"),
        ]
    )
    svc = _service(service, model=model, answerer=ExtractiveAnswerer())
    answer = svc.ask("What is the 401(k) match?")
    assert any(call.startswith("read_page(") for call in answer.tool_calls)
    assert answer.citations and answer.citations[0].page == 6


def test_invalid_tool_arguments_are_reported_back_not_raised(service):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "read_page", "id": "c1", "args": {"filename": "x.pdf"}}]
            ),
            AIMessage(content="", tool_calls=[{"name": "delete_everything", "id": "c2", "args": {}}]),
            AIMessage(content="DONE"),
        ]
    )
    answer = _service(service, model=model).ask("What is the 401(k) match?")
    assert answer.answerable  # the run continued past both bad calls


def test_agent_loop_is_bounded(service):
    looping = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "search_documents", "id": "c", "args": {"query": "leave"}}]
            )
        ]
    )
    answer = _service(service, model=looping).ask("How long is parental leave?")
    searches = [c for c in answer.tool_calls if c.startswith("search_documents")]
    assert len(searches) == 1 + service.settings.max_agent_steps  # initial retrieval + budget


def test_unknown_citation_is_dropped_and_retried_then_refused(service):
    bad = AnswerDraft(answerable=True, answer="22 days", source_ids=["S99"])
    answerer = FixedAnswerer(bad, bad)
    answer = _service(service, answerer=answerer).ask("How many days of annual leave?")
    assert not answer.answerable and answer.answer == REFUSAL
    assert "must cite" in answerer.feedback[1]  # second attempt was told why
    assert any("unknown sources" in w for w in answer.warnings)


def test_retry_succeeds_after_a_bad_first_answer(service):
    answerer = FixedAnswerer(
        AnswerDraft(answerable=True, answer="22", source_ids=[]),
        AnswerDraft(answerable=True, answer="22 days", source_ids=["[s1]"]),
    )
    answer = _service(service, answerer=answerer).ask("How many days of annual leave?")
    assert answer.answerable and len(answer.citations) == 1


def test_provider_errors_are_not_leaked(service):
    secret = RuntimeError("401 invalid api key sk-test-123")
    answer = _service(service, answerer=FixedAnswerer(secret, secret)).ask("How many days of annual leave?")
    assert answer.answer == REFUSAL
    assert not any("sk-test" in w for w in answer.warnings)


def test_answer_draft_normalises_source_ids():
    assert AnswerDraft(answerable=True, answer="x", source_ids="[S1], s2").source_ids == ["S1", "S2"]


def test_tools_are_bound_under_the_names_the_dispatcher_expects():
    # Regression: binding the Pydantic classes named the tools "SearchDocumentsArgs" etc.,
    # so every real model tool call hit "unknown tool". Scripted fakes could not catch it.
    from langchain_openai import ChatOpenAI

    from docagent.agent.tools import TOOL_SCHEMAS, tool_specs

    assert [s["function"]["name"] for s in tool_specs()] == list(TOOL_SCHEMAS)
    bound = ChatOpenAI(model="gpt-4o-mini", api_key="not-used").bind_tools(tool_specs())
    assert [t["function"]["name"] for t in bound.kwargs["tools"]] == list(TOOL_SCHEMAS)
    assert "query" in tool_specs()[0]["function"]["parameters"]["properties"]


def test_rewritten_query_is_searched_and_logged(service):
    from docagent.service import DocAgentService as Svc
    from tests.conftest import offline_settings

    rewrite = AIMessage(
        content="",
        tool_calls=[{"name": "RewrittenQuery", "args": {"query": "parental leave weeks"}, "id": "r"}],
    )
    model = ScriptedChatModel(responses=[rewrite, AIMessage(content="DONE")])
    svc = Svc(
        offline_settings(query_rewrite=True),
        store=service.store,
        embedder=service.embedder,
        model=model,
        answerer=ExtractiveAnswerer(),
    )
    answer = svc.ask("How long can new parents stay home?")
    assert answer.tool_calls[:2] == [
        "search_documents('How long can new parents stay home?')",
        "rewrite_query -> 'parental leave weeks'",
    ]
    assert model.calls == 2  # one rewrite (first search only), one agent step


def test_read_page_respects_the_request_filters(service):
    k2 = next(d for d in service.list_documents() if d.filename.startswith("kestrel"))
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_page",
                        "id": "c1",
                        "args": {"filename": "halden_employee_handbook.pdf", "page": 6},
                    }
                ],
            ),
            AIMessage(content="DONE"),
        ]
    )
    answer = _service(service, model=model).ask("What is the 401(k) match?", doc_ids=[k2.id])
    assert all(c.doc_id == k2.id for c in answer.citations)
