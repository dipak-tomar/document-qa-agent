"""The Strands part, driven by a scripted model (no API key)."""

import pytest

from docagent.review.brief import write_brief
from tests.fakes import ScriptedStrandsModel


def test_brief_agent_uses_tools_and_returns_validated_output(service):
    doc = next(d for d in service.list_documents() if d.filename.startswith("kestrel"))
    model = ScriptedStrandsModel(
        [
            ("tool", "get_outline", {}),
            ("tool", "read_page", {"page": 1}),
            (
                "tool",
                "<structured>",
                {
                    "title": "Kestrel K2 spec sheet",
                    "summary": "Specifications of a fictional inspection drone.",
                    "key_facts": [
                        {"fact": "Max flight time 41 minutes", "page": 1},
                        {"fact": "Invented fact on a page that does not exist", "page": 9},
                    ],
                    "open_questions": ["Price is not stated."],
                },
            ),
        ]
    )
    brief = write_brief(service.store, doc.id, model)
    assert brief.title == "Kestrel K2 spec sheet"
    assert [f.page for f in brief.key_facts] == [1]  # the fact citing page 9 of a 3-page doc was dropped
    # every model turn was offered our two tools plus Strands' structured-output tool
    assert all({"get_outline", "read_page"} <= set(names) for names in model.seen_tool_specs)


def test_brief_tools_are_scoped_to_one_document(service):
    from docagent.review.brief import make_tools

    doc = next(d for d in service.list_documents() if d.filename.startswith("kestrel"))
    get_outline, read_page = make_tools(service.store, doc.id)
    assert "kestrel_k2_spec_sheet.pdf: 3 pages" in get_outline()
    assert "does not exist" in read_page(page=7)


def test_brief_agent_loop_is_capped(service):
    from docagent.review.brief import MAX_MODEL_CALLS, BriefFailed

    doc = service.list_documents()[0]
    endless = ScriptedStrandsModel([("tool", "get_outline", {})] * (MAX_MODEL_CALLS + 10))
    with pytest.raises(BriefFailed):
        write_brief(service.store, doc.id, endless)
    assert len(endless.seen_tool_specs) <= MAX_MODEL_CALLS + 1
