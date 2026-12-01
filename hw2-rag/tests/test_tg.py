"""Юніт-тести модулів Telegram-корпусу: без мережі, БД і моделей."""

import asyncio
import json

import httpx
import pytest

from tg_rag.evaluation.case import case_pass, fold, leaks
from tg_rag.ingest.chunk import chunk_fixed, chunk_posts
from tg_rag.ingest.dedup import dedup
from tg_rag.ingest.mask import as_v3
from tg_rag.ingest.telegram import Post, parse_document
from tg_rag.normalize import extract_ids, lemmatize_query
from tg_rag.pipeline import extract_citations, select_context
from tg_rag.privacy import mask_text
from tg_rag.retrieval import Candidate
from tg_rag.verify import verify_ids

PAGE = """<html><body><div class="tgme_channel_info_header_title">Тест канал</div>
<div class="tgme_channel_history">
<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="chan/10">
  <div class="tgme_widget_message_reply"><div class="tgme_widget_message_text">чужая цитата</div></div>
  <div class="tgme_widget_message_text"><b>Сбор на РЭБ</b><br/>• купол 3 шт<br/>• Mavic 3T<br/>Карта <a href="https://www.tbank.ru/cf/abc">тут</a> <i class="emoji"><b>🔥</b></i></div>
  <a class="tgme_widget_message_date"><time datetime="2026-09-02T10:00:00+00:00"></time></a>
  <span class="tgme_widget_message_views">12K</span>
</div></div>
<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="chan/11">
  <div class="tgme_widget_message_text">Channel photo updated</div>
  <a class="tgme_widget_message_date"><time datetime="2026-09-03T10:00:00+00:00"></time></a>
</div></div>
</div><div class="tgme_footer">Please open Telegram to view this post</div></body></html>"""


def _post(i, text, date="2026-09-01T00:00:00+00:00", channel="c", side="hostile"):
    return Post(channel=channel, post_id=i, url=f"https://t.me/{channel}/{i}", date=date, text=text, side=side,
                doc_key=f"{channel}_2026-09")


# ---------------------------------------------------------------- розбір HTML

def test_parse_keeps_structure_drops_boilerplate_reply_and_service():
    posts = parse_document(PAGE, "chan", "hostile", "chan_2026-09")
    assert [p.post_id for p in posts] == [10]
    t = posts[0].text
    assert t.startswith("Сбор на РЭБ\n- купол 3 шт\n- Mavic 3T")
    assert "https://www.tbank.ru/cf/abc" in t  # платіжне посилання — це дані
    assert "чужая цитата" not in t and "Please open Telegram" not in t
    assert posts[0].date.startswith("2026-09-02") and posts[0].views == "12K"


# ---------------------------------------------------------------- ідентифікатори

def test_extract_ids_wallet_handle_card_model():
    ids = extract_ids("USDT TRC20: TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSE, пишите @Sbor_Bot, карта 2200 7001 2345 6789, Mavic 3T")
    assert "TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSE" in ids
    assert "@sbor_bot" in ids and "2200700123456789" in ids and "MAVIC3T" in ids


def test_masks_are_not_identifiers():
    assert extract_ids("картка [CARD], акаунт [USER], гаманець [WALLET]") == []


def test_query_lemmatized_in_both_languages():
    lem = lemmatize_query("дрони")
    assert "дрон" in lem.split()


# ---------------------------------------------------------------- дедуплікація

def test_dedup_exact_and_near_keep_earliest():
    base = "Открыт сбор на РЭБ купол для штурмового подразделения нужно двенадцать комплектов срочно помогите кто чем может"
    posts = [_post(1, base, "2026-09-01"), _post(2, base + "!!!", "2026-09-02", channel="d"),
             _post(3, "Актуально! " + base + " Спасибо", "2026-09-03"), _post(4, "совсем другой текст про генератор и бензин для отряда на передке", "2026-09-04"),
             _post(5, "", "2026-09-05"), _post(6, "", "2026-09-06")]
    keep, dups = dedup(posts, 0.6)
    assert [p.post_id for p in keep] == [1, 4, 5, 6]  # пости без тексту не дублікати
    kinds = {d["post"].post_id: (d["kind"], d["original"].post_id) for d in dups}
    assert kinds == {2: ("exact", 1), 3: ("near", 1)}


# ---------------------------------------------------------------- chunking

def test_chunk_posts_header_skip_short_and_split_long():
    long = "\n".join(f"Абзац {i}. " + "слово " * 60 for i in range(12))
    posts = [_post(1, "Собрали 150 тыс ₽ на Mavic 3T, спасибо всем"), _post(2, "+"), _post(3, long)]
    chunks = chunk_posts(posts, "Канал", max_chars=900, min_chars=40, overlap=1)
    assert chunks[0].content.startswith("Канал: Канал (@c), ворожий канал\nДата: 2026-09-01")
    assert all(c.page_from != 2 for c in chunks)  # «+» не індексуємо
    parts = [c for c in chunks if c.page_from == 3]
    assert len(parts) > 1 and all(len(c.body) <= 900 for c in parts)
    assert all("Частина" in c.content and "Дата: 2026-09-01" in c.content for c in parts)


def test_fixed_chunks_cover_post_id_ranges():
    posts = [_post(i, "текст " * 100) for i in range(1, 6)]
    chunks = chunk_fixed(posts, "К", size=1000, overlap=100)
    assert chunks[0].page_from == 1 and chunks[-1].page_to == 5
    assert all(c.chunk_type == "fixed" for c in chunks)


# ---------------------------------------------------------------- маскування

def test_friendly_mask_regex_and_llm_entities():
    text = "Передали дрони хлопцям з 47 ОМБр на Покровському напрямку, командир Сокіл. Банка: send.monobank.ua/jar/abc, карта 5375 4141 0000 1111"
    ents = as_v3({"persons": ["Сокіл"], "units": [], "locations": [], "directions": []})
    masked, found = mask_text(text, "friendly", ents)
    for leak in ("47 ОМБр", "Покровськ", "Сокіл", "monobank", "5375"):
        assert leak not in masked, masked
    assert "[UNIT]" in masked and "[PERSON]" in masked and "[CARD]" in masked
    hostile, _ = mask_text(text, "hostile", ents)
    assert hostile == text  # ворожі не маскуємо


# ---------------------------------------------------------------- постперевірка і контекст

def test_verify_ids_flags_invented_wallet():
    src = ["USDT: TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSE"]
    assert verify_ids("Гаманець TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSE [1]", src) == []
    assert verify_ids("Гаманець TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSX [1]", src) == ["TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSX"]


def _cand(i, score, length=320, side="hostile"):
    return Candidate(chunk_id=i, document_id=1, doc_key="d", doc_title="t", page_from=i, page_to=i,
                     section_title=None, chunk_type="post", content="ж" * length, side=side,
                     post_url=f"https://t.me/c/{i}", rerank_score=score)


def test_select_context_threshold_and_token_budget():
    cands = [_cand(1, 0.9), _cand(2, 0.8), _cand(3, 0.7), _cand(4, 0.05)]
    assert [c.chunk_id for c in select_context(cands, 0.2, 10_000)] == [1, 2, 3]  # 0.05 < 0.1
    assert [c.chunk_id for c in select_context(cands, 0.2, 150)] == [1]  # бюджет ~100 токенів на фрагмент


def test_citations_link_to_post():
    cites = extract_citations("Факт [2]. Ще [1, 2] і [9]", [_cand(1, 0.9), _cand(2, 0.8)])
    assert [c["n"] for c in cites] == [2, 1] and cites[0]["url"] == "https://t.me/c/2"


# ---------------------------------------------------------------- eval

def test_fold_and_leaks():
    assert fold("Зібрали 105 870 млн «грн»") == fold('зібрали 105870 млн "грн"')
    assert leaks("картка [CARD], банка [PAY_LINK]") == 0
    assert leaks("картка 5375 4141 0000 1111") == 1


def test_case_pass_key_facts_and_leaks():
    row = {"expected_behavior": "answer", "outcome": "answer", "citation_hit": True}
    assert case_pass({**row, "key_facts_found": 1.0})
    assert not case_pass({**row, "key_facts_found": 0.5})
    assert not case_pass({**row, "friendly_leaks": 1})


# ---------------------------------------------------------------- резервна модель

def test_falls_back_to_local_when_openrouter_down(monkeypatch):
    from tg_rag import config
    from tg_rag.models import llm as llm_mod

    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "gemma")
    config.get_settings.cache_clear()
    m = llm_mod.LLM()
    m.remote.http = httpx.AsyncClient(base_url="http://r", transport=httpx.MockTransport(
        lambda r: httpx.Response(402, json={"error": {"message": "Insufficient credits"}})))
    m.local.http = httpx.AsyncClient(base_url="http://l", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"message": {"content": "локальна відповідь"}, "prompt_eval_count": 5, "eval_count": 3})))
    usage = llm_mod.Usage()
    text = asyncio.run(m.complete_answer("питання", usage))
    assert text == "локальна відповідь" and usage.calls[0]["model"] == "ollama:gemma"
    assert m._use_local_now()  # далі одразу в локальну, без очікування помилки
    config.get_settings.cache_clear()


def test_bad_request_is_not_hidden_by_fallback(monkeypatch):
    from tg_rag import config
    from tg_rag.models import llm as llm_mod

    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "gemma")
    config.get_settings.cache_clear()
    m = llm_mod.LLM()
    m.remote.http = httpx.AsyncClient(base_url="http://r", transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "bad schema"}})))
    with pytest.raises(RuntimeError):
        asyncio.run(m.complete_answer("питання", llm_mod.Usage()))
    config.get_settings.cache_clear()


@pytest.mark.parametrize("text,masked", [
    ("зібрали 15 000 000 грн", False), ("партія 1 160 000 ₴", False),
    ("тел +380 67 123 45 67", True), ("(067) 123 45 67", True), ("+7 (912) 345-67-89", True),
])
def test_phone_mask_does_not_eat_sums(text, masked):
    out, _ = mask_text(text, "friendly")
    assert ("[PHONE]" in out) == masked, out


def test_dates_are_not_numbers_but_decimals_are():
    from tg_rag.verify import extract_numbers, verify_numbers

    assert extract_numbers("пост від 10.09.2026, 2026-09-10, 6 серпня, August 6") == []
    assert extract_numbers("slowed to 11.8 billion rubles") == [("11.8", "bln")]
    assert verify_numbers("11,8 млрд руб. [1]", ["donations slowed to 11.8 billion rubles"]).ok
    assert verify_numbers("майже 400 000 доларів [1]", ["raised almost $400,000"]).ok
    assert not verify_numbers("зібрали 500 000 [1]", ["raised almost $400,000"]).ok


def test_resolve_channel_by_title_words(monkeypatch):
    from tg_rag import retrieval

    monkeypatch.setattr(retrieval, "_channels", lambda: (("makers2fron", "умельцы фронту"), ("uavdev", "разработчик бпла")))
    assert retrieval.resolve_channels(["Умельцы-Фронту", "@uavdev", "Разработчик БПЛА", "невідомий канал"]) == ["makers2fron", "uavdev"]
