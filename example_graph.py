
from getpass import getpass

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END, MessagesState

import tokenscope
from tokenscope import HttpSink, DiskSpool

import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from tokenscope import explain_finding
from tokenscope_guard import Guard

# -----------------------------------------
# 1. Configure TokenScope
# -----------------------------------------

API_KEY = getpass("Enter your TokenScope API key: ")


sink = HttpSink(
    server_url="http://127.0.0.1:8000",
    api_key=API_KEY,
    timeout=5
)

tracker = tokenscope.init(
    sink=sink,
    app="TokenScope-LangGraph-Test",
    env="development",
    batch_size=10,
    flush_interval=1,
    spool=DiskSpool(directory="tokenscope_spool")
)

# -----------------------------------------
# 2. Initialise Groq model
# -----------------------------------------

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# -----------------------------------------
# 3. Define LangGraph nodes
# -----------------------------------------

def first_node(state: MessagesState):
    response = model.invoke(
        state["messages"],
        config={"metadata": {"task": "first_node"}}
    )
    return {"messages": [response]}


def second_node(state: MessagesState):
    response = model.invoke(
        state["messages"],
        config={"metadata": {"task": "second_node"}}
    )
    return {"messages": [response]}


# -----------------------------------------
# 4. Build LangGraph workflow
# -----------------------------------------

builder = StateGraph(MessagesState)

builder.add_node("first_node", first_node)
builder.add_node("second_node", second_node)

builder.add_edge(START, "first_node")
builder.add_edge("first_node", "second_node")
builder.add_edge("second_node", END)

graph = builder.compile()

# -----------------------------------------
# 5. Execute workflow and explain a finding
# -----------------------------------------

try:
    # Run the normal application workflow
    result = graph.invoke(
        {
            "messages": [
                ("user", "Explain what an API is in two sentences.")
            ]
        }
    )

    print("\nFinal LLM Response:")
    print(result["messages"][-1].content)

    # Guard demo: the second question is answered from the cache.
    guard = Guard(
        llm=lambda prompt, max_tokens: model.invoke(
            prompt, max_tokens=1000,
            config={"metadata": {"task": "guarded_answer"}},
        ).content,
        max_words=100, model="openai/gpt-oss-120b",
    )
    for question in ("Hello!", "What is an API?", "What is an API?"):
        reply = guard.ask(question, scope="demo-user:demo-session")
        print(f"\n[{reply['source']}] {reply['answer']}")
    guard.publish("http://127.0.0.1:8000", API_KEY)

    # -----------------------------------------
    # 6. Retrieve an existing optimization finding
    # -----------------------------------------

    print("\nRetrieving second_node finding...")

    request = Request(
        "http://127.0.0.1:8000/v1/analytics/findings?limit_per_detector=5",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Accept": "application/json",
        },
        method="GET",
    )

    with urlopen(request, timeout=10) as response:
        findings_response = json.loads(response.read().decode("utf-8"))

    if findings_response.get("status") != "success":
        raise RuntimeError(
            f"Findings API failed: {findings_response}"
        )

    findings = findings_response["data"]["findings"]

    target_finding = next(
        (
            finding
            for finding in findings
            if finding.get("measured_evidence", {}).get("task") == "second_node"
        ),
        None,
    )

    if target_finding is None:
        raise SystemExit(
            "No second_node finding was returned by the API."
        )

    print("Found second_node optimization finding.")

    # -----------------------------------------
    # 7. Generate an explanation
    # -----------------------------------------

    print("\nGenerating TokenScope explanation...")

    explanation_result = explain_finding(
        model=model,
        finding=target_finding,
    )

    print("\nExplanation Result:")
    print(
        json.dumps(
            explanation_result,
            indent=2,
        )
    )

finally:
    if tracker:
        tracker.sender.stop()

        print("\nTokenScope Statistics:")
        print(tracker.sender.stats())