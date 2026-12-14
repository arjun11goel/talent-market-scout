# Build the LangGraph StateGraph: nodes, normal edges, conditional edges, checkpointer and store.

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from src.nodes import (analyse_batch, broaden_search, clarify, fetch_postings, intake, merge_results,
                       plan_search, prepare_batches, review_plan, route_after_fetch, route_after_intake,
                       route_to_batches, save_outputs, write_brief)
from src.state import AgentState


def build_graph(checkpointer=None, store=None):
    graph = StateGraph(AgentState)

    # ---- Nodes ----
    graph.add_node("intake", intake)                    # Step 1
    graph.add_node("clarify", clarify)                  # Step 2 (pause #1: interrupt)
    graph.add_node("plan_search", plan_search)          # Step 3
    graph.add_node("review_plan", review_plan)          # Step 3 (pause #2: interrupt, optional)
    graph.add_node("fetch_postings", fetch_postings)    # Step 3 (tool calling)
    graph.add_node("broaden_search", broaden_search)    # Step 3 (retry path)
    graph.add_node("prepare_batches", prepare_batches)  # Step 4
    graph.add_node("analyse_batch", analyse_batch)      # Step 4 (parallel, Send API)
    graph.add_node("merge_results", merge_results)      # Step 4 (pure Python numbers)
    graph.add_node("write_brief", write_brief)          # Step 5 (Pydantic structured output)
    graph.add_node("save_outputs", save_outputs)        # JSON + Markdown + memory

    # ---- Edges ----
    graph.add_edge(START, "intake")

    # Decision 1: request clear?  yes -> plan_search,  no -> clarify (then back to intake)
    graph.add_conditional_edges("intake", route_after_intake,
                                {"clarify": "clarify", "plan_search": "plan_search"})
    graph.add_edge("clarify", "intake")

    graph.add_edge("plan_search", "review_plan")
    graph.add_edge("review_plan", "fetch_postings")

    # Decision 2: enough postings?  yes (or retries used up) -> analyse,  no -> broaden + fetch again
    graph.add_conditional_edges("fetch_postings", route_after_fetch,
                                {"broaden_search": "broaden_search", "prepare_batches": "prepare_batches"})
    graph.add_edge("broaden_search", "fetch_postings")

    # Fan-out with Send: one analyse_batch per batch, all in parallel, then they join at merge_results
    graph.add_conditional_edges("prepare_batches", route_to_batches, ["analyse_batch", "merge_results"])
    graph.add_edge("analyse_batch", "merge_results")

    graph.add_edge("merge_results", "write_brief")
    graph.add_edge("write_brief", "save_outputs")
    graph.add_edge("save_outputs", END)

    # Checkpointer: saves state after every step, so a paused run resumes on the same thread_id.
    # Store: long-term memory shared across threads (user preferences such as currency).
    return graph.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())


def get_pending_interrupt(app, run_config):
    """Return the interrupt payload if the graph is paused, else None."""
    snapshot = app.get_state(run_config)
    if snapshot.interrupts:
        return snapshot.interrupts[0].value
    return None
