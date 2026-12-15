# LLM setup: Groq as the main provider, Gemini as the fallback.
# Every structured call = retry on Groq (2 attempts) -> then fall back to Gemini (if key is set).

import os
from langchain_groq import ChatGroq

from src import config


def get_groq(model_name):
    return ChatGroq(model=model_name, temperature=0, max_retries=2, timeout=60)


def get_gemini():
    # Gemini is optional. If there is no key, we simply run without a fallback.
    if not os.getenv("GOOGLE_API_KEY"):
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0, max_retries=1)


def structured_model(schema, which="main"):
    """Return a runnable that always gives back a `schema` object (or raises)."""
    model_name = config.MAIN_MODEL if which == "main" else config.BATCH_MODEL

    # Groq + Pydantic structured output. If the output is malformed, Pydantic raises -> retry.
    primary = get_groq(model_name).with_structured_output(schema).with_retry(stop_after_attempt=2)

    fallbacks = []
    # Batch calls: if the small model fails, try the bigger Groq model before leaving Groq
    if which == "batch":
        fallbacks.append(get_groq(config.MAIN_MODEL).with_structured_output(schema))
    gemini = get_gemini()
    if gemini is not None:
        fallbacks.append(gemini.with_structured_output(schema))
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def call_structured(prompt, schema, inputs, which="main"):
    """prompt | model -> Pydantic object. `prompt` is a ChatPromptTemplate."""
    chain = prompt | structured_model(schema, which)
    return chain.invoke(inputs)


def tool_models(tools):
    """Main model with the tools bound, plus Gemini with the same tools as a fallback."""
    models = [get_groq(config.MAIN_MODEL).bind_tools(tools)]
    gemini = get_gemini()
    if gemini is not None:
        models.append(gemini.bind_tools(tools))
    return models


def models_used():
    return {
        "main": f"groq/{config.MAIN_MODEL}",
        "batch": f"groq/{config.BATCH_MODEL}",
        "fallback": f"google/{config.GEMINI_MODEL}" if os.getenv("GOOGLE_API_KEY") else "none (GOOGLE_API_KEY not set)",
    }


def check_models():
    """Send a tiny message to each model so a wrong or retired model name shows up immediately."""
    checks = [("main", lambda: get_groq(config.MAIN_MODEL)),
              ("batch", lambda: get_groq(config.BATCH_MODEL)),
              ("fallback", get_gemini)]
    results = {}
    for name, make in checks:
        try:
            model = make()
            if model is None:
                results[name] = "skipped (GOOGLE_API_KEY not set)"
                continue
            model.invoke("Reply with the word OK.")
            results[name] = "OK"
        except Exception as error:
            results[name] = f"FAILED: {type(error).__name__}: {str(error)[:120]}"
    return results


def fallback_used(trace):
    """True if any step in the run had to use a fallback because an LLM call failed."""
    signs = ("LLM failed", "keyword_fallback", "no tool call", "tool-calling model error")
    return any(sign in step for step in trace for sign in signs)
