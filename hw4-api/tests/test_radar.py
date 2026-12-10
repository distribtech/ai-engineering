"""«Радар»: категорії, κ, новизна сутностей і ендпоінти дайджесту на тимчасовій базі (без мережі й моделі)."""
import json

import pytest

from radar_api import feed, judge, radar
from tests.conftest import H, PUBLIC


def test_categorize_and_fundraising():
    t = "Сбор на катушки оптоволокна и РЭБ «Купол», карта Сбера, нужно 150 000 руб"
    assert {"оптоволокно", "РЕБ/РЕР"} <= set(feed.categorize(t))
    assert feed.is_fundraising(t)
    assert not feed.is_fundraising("Доброе утро, братья")


def test_kappa():
    assert judge.kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert judge.kappa([0, 1, 2, 3], [0, 1, 2, 3], "quadratic") == 1.0
    # сусідня оцінка — часткова згода: зважений κ вищий за простий
    a, b = [0, 1, 2, 3, 0, 1], [1, 1, 3, 3, 0, 2]
    assert judge.kappa(a, b, "quadratic") > judge.kappa(a, b)
    assert judge.kappa([1, 0], [0, 1]) < 0


def test_linkish_entities_are_not_novelty():
    assert judge.LINKISH.search("@uf_order_bot") and judge.LINKISH.search("https://t.me/x")
    assert not judge.LINKISH.search("DJI Mavic 3T")


@pytest.fixture
def radar_db(tmp_path, monkeypatch):
    monkeypatch.setattr(feed, "DB", tmp_path / "radar.db")
    radar._HISTORY["text"] = "старий канал давно збирав на dji mavic 3t\n"
    c = feed.db()
    c.executemany("INSERT INTO channels VALUES (?,?,?,?,?)",
                  [("enemy", "Ворог", "hostile", "hostile", "1"), ("ours", "Наші", "friendly", "friendly", "1")])
    posts = [
        ("https://t.me/enemy/1", "enemy", "hostile", 1, "2026-10-27 10:00:00", "Сбор на Mavic 3T " * 6),
        ("https://t.me/enemy/2", "enemy", "hostile", 2, "2026-10-28 10:00:00", "Сбор на новый «Зонт-7» РЭБ " * 5),
        ("https://t.me/enemy/3", "enemy", "hostile", 3, "2026-10-29 10:00:00", "Сбор на аптечки и жгуты " * 5),
        ("https://t.me/ours/1", "ours", "friendly", 1, "2026-10-29 11:00:00", "Збір на дрон, Іван +380671234567 " * 3),
    ]
    for url, ch, side, pid, d, text in posts:
        c.execute(feed.INSERT, (url, ch, side, pid, d, text, "1", None, len(text), json.dumps(feed.categorize(text)),
                                1, "test", d))
    verdicts = {"https://t.me/enemy/1": (2, [{"name": "DJI Mavic 3T", "kind": "equipment"}]),
                "https://t.me/enemy/2": (2, [{"name": "Зонт-7", "kind": "equipment"}, {"name": "@enemy_bot", "kind": "org"}]),
                "https://t.me/enemy/3": (1, [])}
    for url, (imp, ents) in verdicts.items():
        c.execute("INSERT INTO judged VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (url, imp, "дрони", 0, json.dumps(ents, ensure_ascii=False), "тест", None, "judge-v1", "fake", 0.0, d))
    c.commit()
    judge.novelty(history=radar.history())
    yield c
    radar._HISTORY.clear()


def test_novelty_marks_only_unseen_entities(radar_db):
    rows = {r["key"]: r["seen_before_window"] for r in radar_db.execute("SELECT key, seen_before_window FROM entities")}
    assert rows[judge.entity_key("DJI Mavic 3T")] == 1           # «dji mavic 3t» є в історії до вікна
    assert rows[judge.entity_key("Зонт-7")] == 0
    assert not any("bot" in k for k in rows)                      # @бот не стає «новою сутністю»


def test_digest_ranks_new_entity_first_and_hides_friendly(make_client, radar_db):
    c, _, _ = make_client()
    r = c.get("/v1/radar/digest", params={"from": "2026-10-23", "to": "2026-10-29"}, headers=H)
    assert r.status_code == 200
    d = r.json()
    urls = [i["url"] for i in d["items"]]
    assert urls[0] == "https://t.me/enemy/2"                       # importance 2 + нова сутність = пріоритет 3
    assert urls[1:] == ["https://t.me/enemy/1", "https://t.me/enemy/3"]
    assert d["items"][0]["new_entities"] == ["Зонт-7"]
    assert "ours" not in json.dumps(d, ensure_ascii=False).replace('"friendly"', "")
    assert "380671234567" not in r.text and "Іван" not in r.text


def test_entity_card_and_auth(make_client, radar_db):
    c, _, _ = make_client()
    key = judge.entity_key("Зонт-7")
    card = c.get(f"/v1/radar/entities/{key}", headers=H).json()
    assert card["name"] == "Зонт-7" and card["new"] and card["mention_count"] == 1 and card["timeline"] == {"2026-10": 1}
    assert card["mentions"][0]["url"] == "https://t.me/enemy/2"
    assert c.get("/v1/radar/digest", headers={"X-API-Key": "nope"}).status_code == 401
    assert c.get("/v1/radar/digest", headers={"X-API-Key": PUBLIC}).status_code == 200


def test_try_model_job_reports_status(make_client, radar_db, monkeypatch):
    async def fake_try(model, progress=None):
        await progress(1, 1)
        return {"model": "qwen3:8b", "posts": 1, "failed": 0, "seconds": 0.1}
    monkeypatch.setattr(judge, "try_model", fake_try)
    c, s, _ = make_client()

    class Local:
        async def llm(self, choice, tools=True):
            return object()
    s.local = Local()
    j = c.post("/v1/radar/calibration/models", json={"model": "local:qwen3:8b"}, headers=H).json()
    st = c.get(j["status_url"], headers=H)
    assert st.status_code == 200 and st.json()["status"] == "done" and st.json()["result"][0]["model"] == "qwen3:8b"
    assert c.post("/v1/radar/calibration/models", json={"model": "local:x"}, headers={"X-API-Key": PUBLIC}).status_code == 403
