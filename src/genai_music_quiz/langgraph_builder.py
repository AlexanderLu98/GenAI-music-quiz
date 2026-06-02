from __future__ import annotations

from typing import Any

from .pipeline import NODE_ORDER, LyricsQuizPipeline


def build_langgraph_or_none(pipeline: LyricsQuizPipeline) -> Any | None:
    try:
        from langgraph.graph import END, START, StateGraph  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None

    graph: StateGraph = StateGraph(dict)
    graph.add_node("ingest_song", lambda state: _node_ingest(pipeline, state))
    graph.add_node("translate_chain", lambda state: _node_mutate(pipeline.translate_chain, state))
    graph.add_node("extract_style_features", lambda state: _node_mutate(pipeline.extract_style_features, state))
    graph.add_node("rewrite_lyrics", lambda state: _node_mutate(pipeline.rewrite_lyrics, state))
    graph.add_node("build_quiz_fasit", lambda state: _node_mutate(pipeline.build_quiz_fasit, state))
    graph.add_node("emit_output", lambda state: _node_emit(pipeline, state))

    graph.add_edge(START, NODE_ORDER[0])
    graph.add_edge("ingest_song", "translate_chain")
    graph.add_edge("translate_chain", "extract_style_features")
    graph.add_edge("extract_style_features", "rewrite_lyrics")
    graph.add_edge("rewrite_lyrics", "build_quiz_fasit")
    graph.add_edge("build_quiz_fasit", "emit_output")
    graph.add_edge("emit_output", END)
    return graph.compile()


def _node_ingest(pipeline: LyricsQuizPipeline, state: dict[str, Any]) -> dict[str, Any]:
    pipeline_state = pipeline.ingest_song(song_input=state["song_input"], run_id=state.get("run_id"))
    return {"pipeline_state": pipeline_state}


def _node_mutate(fn, state: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN001
    pipeline_state = state["pipeline_state"]
    fn(pipeline_state)
    return state


def _node_emit(pipeline: LyricsQuizPipeline, state: dict[str, Any]) -> dict[str, Any]:
    result = pipeline.emit_output(state["pipeline_state"])
    return {"result": result}
