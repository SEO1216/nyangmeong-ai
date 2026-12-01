"""읽기 답 글의 한 일·할 일 말 (2026-12-01 자율성 ③ 남은 메모 ② 검증 1회차 실측, SCR-AIM-012)
글 뒤 쓰기 도구가 붙은 응답에서 "지우겠습니다"·"삭제할게요"·"띄웠습니다" 문장을 뺀다"""

import asyncio

import pytest

from app.chat import clients, tools
from app.chat.clients import AnthropicToolAgent, ToolDecision
from tests.chat.test_llm_clients import MODEL
from tests.chat.test_ptc import blocks_sse, scripted
from tests.chat.test_register import TODAY
from tests.chat.test_text_then_write import DELETE, READ_USE, FollowRecorder
from tests.chat.test_tools import CONTEXT


def _held(chunks: tuple[str, ...], writes: bool) -> str:
    held = clients._HeldClaims()
    out = [text for chunk in chunks for text in held.feed(chunk)]
    return "".join(out + held.flush(writes))


@pytest.mark.parametrize(
    "claim",
    [
        "맨 위 기록을 지우겠습니다.",
        "맨 위 기록을 삭제할게요.",
        "확인 내용을 아래에 띄웠습니다.",
        "삭제를 진행했어요. 삭제할게요.",
    ],
)
def test_쓰기_도구가_붙으면_읽은_결과_뒤_한_일_할_일_말을_빼야_한다(claim):
    chunks = ("코코 체중 기록은 3건이에요. ", "맨 위는 11-25 4.2kg", "이에요.\n", claim)

    text = _held(chunks, writes=True)

    assert text.startswith("코코 체중 기록은 3건이에요. 맨 위는 11-25 4.2kg이에요.")
    assert claim.split(".")[0] not in text


def test_쓰기_도구가_없으면_잡아_둔_말도_모두_그대로_흘려야_한다():
    chunks = ("코코 체중 기록은 3건이에요. ", "더 볼게요. ", "끝이에요.")

    assert _held(chunks, writes=False) == "".join(chunks)


def test_한_일_할_일_말이_없으면_글을_그대로_흘려야_한다():
    chunks = ("체중은 4.", "2kg이고 ", "늘었어요. 산책도 30분 했어요.")

    assert _held(chunks, writes=True) == "".join(chunks)


def test_글_전체가_할_일_말뿐이면_빈_답이_되지_않게_그대로_둬야_한다():
    assert _held(("맨 위 기록을 지우겠습니다.",), writes=True) == "맨 위 기록을 지우겠습니다."


def test_할_일_말이_나오기_전_문장은_응답_끝을_기다리지_않고_흘려야_한다():
    held = clients._HeldClaims()

    assert held.feed("코코 체중은 4.2kg이에요. ") == ["코코 체중은 4.2kg이에요. "]
    assert held.feed("맨 위 거 지울게요. ") == []


# 쓰기 카드 뒤 이어 쓴 답 글 (추가-1, 검증 2회차 방 1884 "삭제 내용을 아래에 띄웠어요. 삭제할게요.")


def _after_card(final_text: str) -> list[str]:
    use = {
        "type": "tool_use",
        "id": "toolu_2",
        "name": DELETE,
        "input": {"pet_sn": 1, "daily_hlth_rcd_sn": 55600, "run_now": True},
    }
    fake = scripted(
        blocks_sse([use], "tool_use", None),
        blocks_sse([{"type": "text", "text": final_text}], "end_turn", None),
    )
    decision = ToolDecision(
        call=tools.parse("list_daily_health_records", {}, "toolu_1"), content=(READ_USE,)
    )

    async def run():
        agent = AnthropicToolAgent(fake.client(), MODEL)
        stream = agent.answer(CONTEXT, decision, "체중 기록 3건", 4500, TODAY, FollowRecorder())
        return [text async for text in stream]

    return asyncio.run(run())


def test_쓰기_카드_뒤_답_글은_실행_전_한_일_말만_빼고_바로_실행_글은_둬야_한다():
    texts = _after_card("코코 맨 위 기록은 4.2kg이에요. 삭제 내용을 아래에 띄웠어요. 삭제할게요.")

    assert "".join(texts) == "코코 맨 위 기록은 4.2kg이에요. 삭제할게요."


def test_쓰기_카드_뒤_답_글에_한_일_말이_없으면_그대로_둬야_한다():
    texts = _after_card("코코 맨 위 기록은 4.2kg이에요. 삭제할게요.")

    assert "".join(texts) == "코코 맨 위 기록은 4.2kg이에요. 삭제할게요."


def test_쓰기_카드_없이_읽기만_한_답_글은_한_일_말도_그대로여야_한다():
    fake = scripted(
        blocks_sse(
            [{"type": "text", "text": "어제 산책을 기록했어요. 30분이에요."}], "end_turn", None
        )
    )
    decision = ToolDecision(
        call=tools.parse("list_daily_health_records", {}, "toolu_1"), content=(READ_USE,)
    )

    async def run():
        agent = AnthropicToolAgent(fake.client(), MODEL)
        stream = agent.answer(CONTEXT, decision, "체중 기록 3건", 4500, TODAY, FollowRecorder())
        return [text async for text in stream]

    assert "".join(asyncio.run(run())) == "어제 산책을 기록했어요. 30분이에요."
