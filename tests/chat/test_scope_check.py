"""바로 답 범위 판정(SCR-AIM-004 ③, 2026-11-29) : 도구 없이 글로 답한 턴만 범위를 한 번 더 묻는다"""

import asyncio
from datetime import date

from app.chat import clients
from app.chat.clients import ScopeOutput, scope_messages
from app.chat.schemas import IntentKind
from app.chat.service import Judged, judge_tools
from tests.chat.fakes import FakeToolAgent

TODAY = date(2026, 11, 29)
REFUSAL = "도와드릴 수 없어요. 반려동물 케어 질문을 해 주세요."


def _judge(text: str, agent: FakeToolAgent, first_token_sec: float = 5.0) -> Judged:
    context = [{"role": "user", "content": text}]
    return asyncio.run(judge_tools(text, context, agent, 4500, TODAY, first_token_sec))


async def _collect(judged: Judged) -> list[str]:
    assert judged.stream is not None
    return [part async for part in judged.stream]


def test_바로_답이_범위_밖으로_판정되면_FALLBACK과_판정_글이어야_한다():
    # Arrange
    agent = FakeToolAgent(texts=("화해하려면 ",), scope_out=True, scope_message=REFUSAL)

    # Act
    judged = _judge("여자친구랑 싸웠는데 어떻게 화해해", agent)

    # Assert
    assert judged.intent.kind is IntentKind.FALLBACK
    assert judged.out_of_scope is True
    assert judged.message == REFUSAL
    assert judged.stream is None
    assert len(agent.scopes) == 1


def test_범위_밖인데_판정_글이_없으면_고정_범위_안내로_가야_한다():
    agent = FakeToolAgent(texts=("답",), scope_out=True)

    judged = _judge("주식 뭐 사야 돼", agent)

    assert judged.intent.kind is IntentKind.FALLBACK
    assert judged.out_of_scope is True
    assert judged.message is None


def test_판정이_범위_안이면_바로_답이_그대로_나가야_한다():
    agent = FakeToolAgent(texts=("포도는 ", "먹이면 안 돼요."))

    judged = _judge("강아지 포도 먹어도 돼?", agent)

    assert judged.intent.kind is IntentKind.SEARCH
    assert asyncio.run(_collect(judged)) == ["포도는 ", "먹이면 안 돼요."]
    assert len(agent.scopes) == 1


def test_판정이_장애면_바로_답이_그대로_나가야_한다():
    agent = FakeToolAgent(texts=("답해요.",), scope_fail=True)

    judged = _judge("강아지 이름 추천해줘", agent)

    assert judged.intent.kind is IntentKind.SEARCH
    assert asyncio.run(_collect(judged)) == ["답해요."]


def test_판정이_첫_글자_제한_남은_시간을_넘기면_바로_답이_그대로_나가야_한다():
    agent = FakeToolAgent(texts=("답해요.",), scope_out=True, scope_delay=1)

    judged = _judge("강아지 이름 추천해줘", agent, first_token_sec=0.05)

    assert judged.intent.kind is IntentKind.SEARCH
    assert asyncio.run(_collect(judged)) == ["답해요."]


def test_잡담이면_범위_판정을_부르지_않아야_한다():
    agent = FakeToolAgent(texts=("안녕하세요!",), scope_out=True)

    judged = _judge("안녕", agent)

    assert judged.intent.kind is IntentKind.SEARCH
    assert agent.scopes == []


def test_도구를_고른_턴이면_범위_판정을_부르지_않아야_한다():
    agent = FakeToolAgent("decline", {"unclear": False, "message": REFUSAL}, scope_out=True)

    judged = _judge("주식 추천해 줘", agent)

    assert judged.intent.kind is IntentKind.FALLBACK
    assert agent.scopes == []


def test_판정_메시지는_앞_대화와_지금_메시지를_글로만_담아야_한다():
    messages = [
        {"role": "user", "content": "강아지 산책 얼마나 해?"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x"}]},
        {"role": "assistant", "content": "하루 30분이요."},
        {"role": "user", "content": "그럼 고양이는?"},
    ]

    built = scope_messages(messages)

    assert built == [
        {
            "role": "user",
            "content": "앞 대화\n회원: 강아지 산책 얼마나 해?\nAI: 하루 30분이요.\n\n"
            "판정할 회원 메시지\n그럼 고양이는?",
        }
    ]


def test_판정_출력은_범위_여부와_안내_글_두_칸이어야_한다():
    assert set(ScopeOutput.model_fields) == {"in_scope", "message"}


def test_도구_system은_회원에게_쓰는_글을_한국어로_쓰게_해야_한다():
    assert "회원에게 쓰는 글은 늘 한국어로 쓴다." in clients.SERVICE_SCOPE


def test_판정_system은_확실하지_않으면_범위_안으로_두게_해야_한다():
    assert "확실하지 않으면 범위 안(in_scope true)" in clients.SCOPE_SYSTEM
    assert "연애 고민·사람 관계" in clients.SCOPE_SYSTEM
