from app.chat import rules
from app.chat.clients import ToolFailed, no_card_word


def test_성공한_읽기_결과_끝에_카드_말_금지_규칙을_붙여야_한다():
    out = no_card_word('{"weight": 4}')
    assert out.startswith('{"weight": 4}')
    assert rules.READ_NO_CARD_WORD in out


def test_실패한_결과와_빈_결과는_그대로_둬야_한다():
    failed = ToolFailed("기록을 불러오지 못함")
    assert no_card_word(failed) is failed
    assert no_card_word("") == ""
