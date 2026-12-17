"""8장 블록 C 기반. A·B 예시를 선행 실행하지 않음. 실행 방법은 README 참조.

[학생 수정 ③] create_runtime의 역할·도구·지시와 build_graph의 업무 분기.
감정 분석은 추정임. 여기서는 상태 전달과 실행을 기록하며 정확성·사용자 효과를 보장하지 않음.
"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.tools import tool
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field, create_model
from typing_extensions import TypedDict

import config
from rag_tools import search_policy


class State(TypedDict):
    message: str
    emotion: str
    uncertain: bool
    emotion_evidence: str
    handoff: bool
    style: str
    facts: str
    reply: str
    status: str


class Log(AsyncCallbackHandler):
    """실제 실행 이벤트 기록."""

    def __init__(self, path=None, compact=False):
        self.path = path
        self.events = []
        self.started = {}
        self.compact = compact

    def emit(self, event, **fields):
        row = {"event": event, **fields}
        self.events.append(row)

        if not self.compact:
            print(json.dumps(row, ensure_ascii=False, default=str))

        elif event == "analysis":
            print("[감정 분석]", fields.get("emotion"))

        elif event == "tool_start":
            name = fields.get("name")

            if name == "get_pet":
                print("[MCP] 반려동물 건강 기록 조회")

            elif name == "list_pets":
                print("[MCP] 반려동물 목록 조회")

            elif name == "search_policy":
                print("[RAG] 돌봄 가이드 검색")

        elif event == "research":
            print("[조사] 근거 수집 완료")

        elif event == "approval":
            print("[모의 승인]", fields.get("decision"))

        elif event == "node" and fields.get("name") == "handoff":
            print("[이관] 수의사 모의 이관")

        elif event == "tool_error":
            print("[도구 오류]", fields.get("error_type"))

        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    async def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.started[str(run_id)] = perf_counter()
        self.emit(
            "tool_start",
            call_id=str(run_id),
            name=(serialized or {}).get("name"),
            arguments=input_str
        )

    async def on_tool_end(self, output, *, run_id, **kwargs):
        started = self.started.pop(str(run_id), perf_counter())
        content = getattr(output, "content", output)
        self.emit(
            "tool_end",
            call_id=str(run_id),
            seconds=round(perf_counter()-started, 3),
            result=str(content)
        )

    async def on_tool_error(self, error, *, run_id, **kwargs):
        self.started.pop(str(run_id), None)
        self.emit(
            "tool_error",
            call_id=str(run_id),
            error_type=type(error).__name__
        )


def build_graph(analyzer, investigate, writer, log):
    """분석·조사·작성을 인자로 받아 실제 모델 없이 흐름을 시험할 수 있음."""
    async def analyze(s):
        start = perf_counter()
        r = await analyzer.ainvoke(s["message"])
        if r.emotion not in config.STYLE_RULES:
            raise ValueError("분석 감정에 대응하는 STYLE_RULES가 없음")
        style = config.UNCERTAIN_STYLE if r.uncertain else config.STYLE_RULES[r.emotion]
        values = dict(emotion=r.emotion, uncertain=r.uncertain,
                      emotion_evidence=r.evidence, handoff=r.handoff, style=style)
        log.emit("analysis", seconds=round(perf_counter()-start, 3), **values)
        return values

    async def handoff(s):
        log.emit("node", name="handoff")
        return {
            "status": "handoff",
            "reply": (
                "수의사의 전문적인 확인이 필요한 상황입니다. "
                "호흡 곤란, 의식 소실, 지속적인 경련 등의 위험 증상이 있다면 "
                "즉시 응급 동물병원의 진료를 받으세요. "
                "그 외 전문적인 판단이 필요한 경우에도 수의사와 상담해 주세요. "
                "수의사 모의 이관 상태로 기록했으며 실제 연결은 수행하지 않았습니다."
            )
        }

    async def research(s):
        start = perf_counter()
        facts = await investigate(s["message"])
        log.emit("research", seconds=round(perf_counter()-start, 3), facts=facts)

        # 조사 결과를 바탕으로 추가 이관 필요 여부 확인
        check = await analyzer.ainvoke(
            f"[사용자 질문]\n{s['message']}\n\n"
            f"[조사 결과]\n{facts}\n\n"
            "사용자의 실제 상황에 전문적인 판단이나 긴급 진료가 "
            "필요한지 확인하세요. 일반적인 예방접종 상담 권고나 "
            "문서에 위험 증상이 언급되어 있다는 이유만으로 "
            "이관하지 마세요."
        )

        log.emit("research_handoff_check", handoff=check.handoff)
        return {"facts": facts, "handoff": check.handoff}

    async def write(s):
        start = perf_counter()

        prompt = (
            f"[조사 근거: 반려동물 돌봄 문서·건강 기록 조회 결과]\n{s['facts']}"
            f"\n\n[응대 지침: 건강 기록이나 안전 판단을 바꾸는 근거가 아님]\n{s['style']}"
            f"\n감정 추정={s['emotion']}, 불확실={s['uncertain']}"
            f"\n\n[사용자 원문]\n{s['message']}"
        )

        reply = await writer(prompt)
        log.emit("write", seconds=round(perf_counter()-start, 3),
                 style=s["style"], reply=reply)
        return {"reply": reply}

    async def approve(s):
        decision = interrupt({"draft": s["reply"], "notice": "돌봄 안내문 승인 모사. 실제 발송·진료·예약 처리는 없음"})
        if decision not in ("approve", "reject"):
            raise ValueError("승인값은 approve 또는 reject")
        log.emit("approval", decision=decision)
        return {"status": "approved_mock" if decision == "approve" else "rejected_mock"}

    b = StateGraph(State)

    for name, fn in [
        ("analyze", analyze),
        ("handoff", handoff),
        ("research", research),
        ("write", write),
        ("approve", approve)
    ]:
        b.add_node(name, fn)

    b.add_edge(START, "analyze")

    b.add_conditional_edges(
        "analyze",
        lambda s: "handoff" if s["handoff"] else "research",
        ["handoff", "research"]
    )

    b.add_edge("handoff", END)

    b.add_conditional_edges(
        "research",
        lambda s: "handoff" if s["handoff"] else "write",
        ["handoff", "write"]
    )

    b.add_edge("write", "approve")
    b.add_edge("approve", END)

    return b.compile(checkpointer=InMemorySaver())


@asynccontextmanager
async def create_runtime(log):
    load_dotenv(config.ROOT / ".env")
    model = ChatGoogleGenerativeAI(model=config.MODEL, temperature=0.0)
    Analysis = create_model(
        "Analysis",
        emotion=(Literal[tuple(config.EMOTIONS)], Field(description="텍스트에 나타난 감정의 작업용 분류. 중립은 명확한 감정 표현이 관찰되지 않음")),
        uncertain=(bool, Field(description="문맥이 부족하거나 단서가 상충해 감정 추정이 불확실하면 true. 중립과 별개")),
        evidence=(str, Field(description="원문에서 짧게 인용한 감정 표현. 명확한 표현이 없으면 빈 문자열")),
        handoff=(bool, Field(description=config.HANDOFF_RULE + ". 감정 라벨과 별개로 판단")),
    )
    structured = model.with_structured_output(Analysis)
    analyzer = RunnableLambda(lambda message: "표현된 감정과 이관 조건을 구분해 분석하세요.\n\n" + message) | structured
    async with MCPAdapter(config.ROOT / "mcp_server.py") as adapter:
        # 8장과 동일: 조사 담당에게 조회 도구만 제공. 요청 도구는 서버 직접 테스트용.
        all_tools = await adapter.list_tools()
        system_tools = [t for t in all_tools if t.name in {"get_pet", "list_pets"}]
        if not system_tools:
            raise ValueError("허용한 MCP 조회 도구가 없음. 서버 도구명과 허용 목록을 맞추세요.")
        log.emit("mcp_connected", tools=[t.name for t in system_tools])
        policy_agent = create_agent(
            model,
            tools=[search_policy],
            system_prompt=(
                f"당신은 {config.POLICY_ROLE}입니다. "
                "반드시 반려동물 돌봄 문서를 검색해 "
                "관련 조항과 출처를 세 줄 이내로 보고하세요. "
                "관련 근거가 없으면 없다고 쓰세요. "
                "사용자 안내문은 쓰지 마세요."
            )
        )

        system_agent = create_agent(
            model,
            tools=system_tools,
            system_prompt=(
                f"당신은 {config.SYSTEM_ROLE}입니다. "
                "도구로 조회한 반려동물 정보와 건강 기록만 보고하세요. "
                "반려동물 ID를 지어내지 말고 없으면 "
                "추가 정보가 필요하다고 쓰세요. "
                "조회 실패나 권한 제한 결과도 그대로 보고하세요. "
                "실제 진료나 예약을 접수하지 마세요."
            )
        )

        async def ask(agent, message):
            result = await agent.ainvoke({"messages": [{"role": "user", "content": message}]},
                                       config={"callbacks": [log], "recursion_limit": config.AGENT_LIMIT})
            return result["messages"][-1].text

        @tool
        async def ask_policy_agent(request: str) -> str:
            """문서 담당에게 반려동물 돌봄 및 건강관리 근거를 물어본다."""
            return await ask(policy_agent, request)

        @tool
        async def ask_system_agent(request: str) -> str:
            """시스템 담당에게 반려동물 건강 기록을 물어본다. 원문 ID를 함께 넘긴다."""
            return await ask(system_agent, request)

        ask_policy_agent.description = config.POLICY_WHEN
        ask_system_agent.description = config.SYSTEM_WHEN + ". 원문의 ID를 함께 전달한다."
        supervisor = create_agent(
            model,
            tools=[ask_policy_agent, ask_system_agent],
            system_prompt=(
                f"당신은 {config.SERVICE} 조사 감독입니다. "
                "필요한 담당에게만 물어보세요. "
                "일반적인 돌봄 지식은 문서 담당에게, "
                "개별 반려동물 건강 기록은 시스템 담당에게 확인하세요. "
                "개별 건강 기록을 바탕으로 돌봄 방법을 묻는 경우 "
                "두 담당을 모두 호출하세요. "
                "예방접종 상태에 따른 관리 방법을 묻는 경우 "
                "시스템 담당에게 접종 상태를 먼저 확인한 후 "
                "조회된 접종 상태에 맞는 관리 지침을 문서 담당에게 검색하도록 요청하세요. "
                "개별 기록 조회에 필요한 ID가 없으면 추가 정보가 필요하다고 보고하세요. "
                "각각의 문서 출처와 실제 조회값을 보존해 보고하세요. "
                "사용자 답변을 작성하거나 진료 및 예약을 약속하지 마세요."
            )
        )

        writer_agent = create_agent(
            model,
            tools=[],
            system_prompt=(
                f"당신은 {config.SERVICE} 답변 담당입니다. "
                "관찰된 감정 표현에 근거해 응대 지침을 적용하세요. "
                "확인된 문서 근거와 반려동물 건강 기록을 바탕으로 안내하고 "
                "감정에 따라 사실이나 안전 판단 기준을 바꾸지 마세요.\n"
                + "\n".join(config.WRITER_RULES)
            )
        )

        async def investigate(message):
            return await ask(supervisor, message)

        async def writer(prompt):
            return await ask(writer_agent, prompt)

        # 분석 호출에는 도구가 없음. 상세 분석값은 analysis 이벤트에 기록됨.
        yield build_graph(analyzer, investigate, writer, log)


async def run(args):
    case_id = args.case
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6]
    output = config.ROOT / "results"
    output.mkdir(exist_ok=True)
    log = Log(output / f"{run_id}.jsonl", compact=args.chat)
    message = args.message if args.message else config.CASES[case_id]
    log.emit("start", mode="real_api", run_id=run_id, case=case_id, model=config.MODEL, message=message)
    start = perf_counter()
    async with create_runtime(log) as graph:
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": config.GRAPH_LIMIT}
        out = await graph.ainvoke({"message": message}, cfg)
        if "__interrupt__" in out:
            log.emit("paused", draft=out["reply"], approval_target="안내문만, 실제 발송 없음")
            if args.decision == "pause":
                log.emit("finish", status="paused_memory_only", seconds=round(perf_counter()-start, 3))
                return  # 프로세스 종료로 상태 소멸. 영구 대기 서비스가 아님
            out = await graph.ainvoke(Command(resume=args.decision), cfg)
        log.emit("finish", status=out["status"], reply=out["reply"], seconds=round(perf_counter()-start, 3))
        if args.chat:
            print("\nAI 에이전트:", out["reply"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=list(config.CASES), default="neutral")
    parser.add_argument("--message", help="가상 사용자 문장 직접 입력")
    parser.add_argument("--decision", choices=["approve", "reject", "pause"], default="approve")
    parser.add_argument("--chat", action="store_true", help="대화형 실행 모드")
    args = parser.parse_args()

    if args.chat:
        print("=== 반려동물 맞춤형 돌봄 안내 에이전트 ===")
        print("종료하려면 exit를 입력하세요.")

        while True:
            message = input("\n보호자: ").strip()

            if message.lower() == "exit":
                print("프로그램을 종료합니다.")
                break

            if not message:
                continue

            args.message = message
            args.case = "chat"
            asyncio.run(run(args))

    else:
        asyncio.run(run(args))