"""카드 없는 취소·확인 말 (2026-12-01 자율성 ③ 남은 메모 ①, SCR-AIM-012·004 공통)
- 떠 있는 카드 없이 "아니 취소" : LLM이 글로 "drop_card"라고 답하면 그 글을 내보내지 않음(방 1827)
- 카드 없이 run_card·drop_card를 고르거나 글이 도구 이름뿐이면 안내 초안을 LLM이 앞 대화에 맞게
  다시 씀 : 이미 취소했으면 취소했다고, 이미 저장됐으면 지워 달라고(NO_CARD_NOTE)
- 카드가 떠 있으면 drop_card는 그대로 카드를 버림"""

import asyncio

import pytest

from app.chat import rules, service, tools
from tests.chat.fakes import FakeToolAgent
from tests.chat.test_action import send
from tests.chat.test_action_delete import done_of, events
from tests.chat.test_messages import MessageJava
from tests.chat.test_register import CHOCO, TODAY
from tests.chat.test_tools import room_of, use_agent

REPRESENT = {"tool": "set_representative_pet", "input": {"petSn": CHOCO}}


@pytest.fixture
def java() -> MessageJava:
    return MessageJava()


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setattr(rules, "today_kst", lambda: TODAY)


def _all_text(response) -> str:
    return repr(events(response))


@pytest.mark.parametrize(
    "texts",
    [("drop_card",), ("drop", "_card"), ("`drop_card`",), ("run_card\n",)],
)
def test_카드_없이_글이_도구_이름뿐이면_그_글을_내보내지_않고_안내해야_한다(client, java, texts):
    agent = use_agent(client, FakeToolAgent(texts=texts))
    room = room_of(client, java, pet_sn=CHOCO)

    response = send(client, room, "아니 취소")
    done = done_of(response)

    assert done["message"]["cnvrsCn"] == service.NO_CARD_MESSAGE
    assert "_card" not in _all_text(response)
    assert done.get("action") is None
    assert done.get("execute") is not True
    assert agent.card_notes[-1] == service.NO_CARD_NOTE


def test_카드_없이_drop_card를_고르면_폴백이_아니라_안내해야_한다(client, java):
    agent = use_agent(client, FakeToolAgent(tools.DROP_CARD))
    room = room_of(client, java, pet_sn=CHOCO)

    done = done_of(send(client, room, "아니 취소"))

    assert done["message"]["cnvrsCn"] == service.NO_CARD_MESSAGE
    assert done["message"]["cnvrsCn"] != service.FALLBACK_MESSAGE
    assert done.get("action") is None
    assert agent.card_texts[-1][0] == service.NO_CARD_MESSAGE
    assert agent.card_notes[-1] == service.NO_CARD_NOTE


def test_카드_없는_안내_지시에_이미_취소_실행_안내가_들어가야_한다():
    note = service.NO_CARD_NOTE

    assert "취소됨 —" in note
    assert "✔" in note
    assert "지워" in note


def test_카드_없는_안내를_LLM이_다시_쓴_글로_보여야_한다(client, java):
    reply = "앞에서 이미 취소했어요. 대표 반려동물은 바뀌지 않았어요."
    use_agent(client, FakeToolAgent(tools.DROP_CARD, card_reply=reply))
    room = room_of(client, java, pet_sn=CHOCO)

    done = done_of(send(client, room, "아니 취소"))

    assert done["message"]["cnvrsCn"] == reply


def test_카드가_떠_있으면_drop_card는_그대로_카드를_버려야_한다(client, java):
    use_agent(client, FakeToolAgent(tools.DROP_CARD))
    room = room_of(client, java, pet_sn=CHOCO)

    done = done_of(send(client, room, "아니 취소", REPRESENT))

    assert done["execute"] is False
    assert done.get("action") is None
    assert done["message"]["cnvrsCn"] == "지정하지 않았어요."


async def _stream(chunks: tuple[str, ...]):
    for chunk in chunks:
        yield chunk


async def _read(chunks: tuple[str, ...]) -> tuple[str | None, str | None]:
    name, replay = await service._peek_tool_name(_stream(chunks))
    text = None if replay is None else "".join([c async for c in replay])
    return name, text


@pytest.mark.parametrize(
    "chunks",
    [
        ("안녕하세요. ", "무엇을 도와드릴까요?"),
        ("OK ", "알겠어요."),
        ("drop_card는 ", "카드를 버리는 말이에요."),
        ("hello",),
        ("",),
    ],
)
def test_도구_이름이_아닌_글은_한_글자도_빠짐없이_그대로_흘려야_한다(chunks):
    name, text = asyncio.run(_read(chunks))

    assert name is None
    assert text == "".join(chunks)


def test_한글로_시작하는_글은_첫_조각만_읽고_넘겨야_한다():
    seen: list[str] = []

    async def stream():
        for chunk in ("네, ", "취소할 ", "내용이 없어요."):
            seen.append(chunk)
            yield chunk

    async def run():
        name, replay = await service._peek_tool_name(stream())
        return name, replay

    name, _ = asyncio.run(run())

    assert name is None
    assert seen == ["네, "]
