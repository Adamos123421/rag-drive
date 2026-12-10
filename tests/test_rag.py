from types import SimpleNamespace as NS

from rag_drive.rag import (
    build_claude_content,
    build_openai_messages,
    parse_claude_message,
    parse_numbered_answer,
    parse_openai_response,
)
from rag_drive.store import Hit, _or_query


def hit(i, name="report.pdf", pages=(1, 1)):
    return Hit(
        chunk_id=i, document_id=1, document_name=name, link=None, chunk_index=i,
        page_start=pages[0], page_end=pages[1], content=f"chunk {i} text", score=0.1,
    )


# --- OpenAI: numbered sources -------------------------------------------------------


def test_openai_prompt_numbers_the_sources():
    messages = build_openai_messages("What is X?", [hit(0), hit(1, pages=(2, 3))])

    assert messages[0]["role"] == "system"
    user = messages[1]["content"]
    assert "[1] report.pdf (p. 1)\nchunk 0 text" in user
    assert "[2] report.pdf (p. 2-3)\nchunk 1 text" in user
    assert user.endswith("Question: What is X?")


def test_markers_are_renumbered_in_order_of_use_and_unknown_ones_dropped():
    hits = [hit(0), hit(1), hit(2)]
    text, sources = parse_numbered_answer("Total 42 [3]. Paid in March [1, 3]. Odd [9].", hits)

    assert text == "Total 42 [1]. Paid in March [2] [1]. Odd ."
    assert [(s.number, s.excerpt) for s in sources] == [(1, "chunk 2 text"), (2, "chunk 0 text")]


def openai_response(content, finish_reason="stop"):
    return NS(
        choices=[NS(message=NS(content=content), finish_reason=finish_reason)],
        model="gpt-test",
        usage=NS(prompt_tokens=120, completion_tokens=15),
    )


def test_openai_response_is_parsed():
    answer = parse_openai_response(openai_response("It is 42 [2]."), [hit(0), hit(1)])

    assert answer.text == "It is 42 [1]."
    assert answer.sources[0].excerpt == "chunk 1 text"
    assert (answer.model, answer.input_tokens, answer.output_tokens) == ("gpt-test", 120, 15)


def test_openai_content_filter_is_reported():
    answer = parse_openai_response(openai_response(None, "content_filter"), [hit(0)])
    assert answer.text == "The model declined to answer this question."
    assert answer.sources == []


# --- Claude: search_result citations --------------------------------------------------


def citation(index, text):
    return NS(type="search_result_location", search_result_index=index, cited_text=text)


def claude_message(blocks, stop_reason="end_turn"):
    return NS(
        content=blocks, stop_reason=stop_reason, model="claude-opus-5-5",
        usage=NS(input_tokens=100, output_tokens=20),
    )


def test_claude_content_has_one_search_result_per_hit_then_the_question():
    blocks = build_claude_content("What is X?", [hit(0), hit(1, pages=(2, 3))])

    assert [b["type"] for b in blocks] == ["search_result", "search_result", "text"]
    assert blocks[1]["title"] == "report.pdf (p. 2-3)"
    assert blocks[0]["citations"] == {"enabled": True}


def test_claude_citations_become_numbered_markers_and_quotes():
    hits = [hit(0), hit(1), hit(2)]
    msg = claude_message([
        NS(type="thinking", thinking=""),
        NS(type="text", text="The total is 42", citations=[citation(2, "total: 42")]),
        NS(type="text", text=", paid in March", citations=[citation(0, "March"), citation(2, "total: 42")]),
        NS(type="text", text=".", citations=None),
    ])
    answer = parse_claude_message(msg, hits)

    assert answer.text == "The total is 42 [1], paid in March [2] [1]."
    assert [(s.number, s.excerpt) for s in answer.sources] == [(1, "chunk 2 text"), (2, "chunk 0 text")]
    assert answer.sources[0].quotes == ["total: 42"]


def test_claude_refusal_is_reported():
    answer = parse_claude_message(claude_message([], stop_reason="refusal"), [hit(0)])
    assert answer.text == "Claude declined to answer this question."


def test_keyword_query_ors_the_words():
    assert _or_query('Quel est le "montant" total -HT ?') == "Quel or est or le or montant or total or HT"
