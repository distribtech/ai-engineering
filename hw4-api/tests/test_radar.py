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
        feed.insert_posts(c, [(url, ch, side, pid, d, text, "1", None, len(text), json.dumps(feed.categorize(text)),
                                1, "test", d)])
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


def test_terms_counts_entities_in_period(make_client, radar_db):
    c, _, _ = make_client()
    d = c.get("/v1/radar/terms", params={"from": "2026-10-27", "to": "2026-10-28"}, headers=H).json()
    names = {t["name"]: t for t in d["items"]}
    assert set(names) == {"DJI Mavic 3T", "Зонт-7"}                 # @бот не термін; пост 29.10 поза періодом
    assert names["Зонт-7"]["new"] and not names["DJI Mavic 3T"]["new"] and names["Зонт-7"]["count"] == 1
    assert d["by_kind"] == {"equipment": 2}
    assert c.get("/v1/radar/terms", params={"kind": "org"}, headers=H).json()["items"] == []
    assert c.get("/v1/radar/terms", headers=H).json()["posts"] == 3                # без дат — увесь період
    assert c.get("/v1/radar/terms", params={"from": "bad"}, headers=H).status_code == 422
    assert c.get("/v1/radar/terms", params={"exclude": "card,equipment"}, headers=H).json()["items"] == []


def test_identifiers_accounts_and_callsigns():
    t = "Пишите @Sbor_Bot или t.me/drone_fund, передали бойцу с позывным «Турок». Канал @enemy, почта a@mail.ru, t.me/s/x"
    ids = feed.identifiers(t, channel="enemy")
    assert [(i["name"], i["kind"]) for i in ids] == [("@Sbor_Bot", "account"), ("@drone_fund", "account"), ("Турок", "callsign")]
    assert ids[0]["key"] == "@sbor_bot"                              # свій канал (@enemy), e-mail і t.me/s/ — не акаунти


def test_accounts_and_callsigns_become_entities(make_client, radar_db):
    text = "Сбор на дроны для бойца с позывным «Турок», пишите @sbor_turok_bot. " * 3
    feed.insert_posts(radar_db, [("https://t.me/enemy/4", "enemy", "hostile", 4, "2026-10-29 12:00:00", text, "1", None,
                                  len(text), "[]", 1, "test", "2026-10-29")])       # пост без вердикту судді
    radar_db.commit()
    judge.novelty(history=radar.history() + "\n@old_bot")
    rows = {r["key"]: dict(r) for r in radar_db.execute("SELECT * FROM entities")}
    assert rows["@sbor_turok_bot"]["kind"] == "account" and rows["@sbor_turok_bot"]["seen_before_window"] == 0
    assert rows["турок"]["kind"] == "callsign"
    c, _, _ = make_client()
    d = c.get("/v1/radar/terms", params={"kind": "account,callsign"}, headers=H).json()
    assert {t["name"] for t in d["items"]} == {"@sbor_turok_bot", "Турок"} and d["judged"] == 3
    card = c.get("/v1/radar/entities/@sbor_turok_bot", headers=H).json()
    assert card["mentions"][0]["url"] == "https://t.me/enemy/4" and card["related"][0]["name"] == "Турок"
    assert c.get("/v1/radar/entities", params={"q": "@sbor_turok_bot"}, headers=H).json()[0]["kind"] == "account"
    assert "ours" not in json.dumps(d)                                # дружні пости не скануються


def test_requisites_cards_phones_wallets():
    t = ("Карта Сбер 4111 1111 1111 1111, СБП по номеру +7 (916) 123-45-67. Не карта: 4111 1111 1111 1112. "
         "USDT TRC20: TXhT3yGr5Bk9wmVnAcsGdnKqAQzm6fGmS1, донат https://pay.cloudtips.ru/p/5dc610db")
    got = {(r["kind"], r["key"]) for r in feed.requisites(t)}
    assert got == {("card", "4111111111111111"), ("wallet", "+79161234567"),
                   ("wallet", "txht3ygr5bk9wmvnacsgdnkqaqzm6fgms1"), ("wallet", "pay.cloudtips.ru/p/5dc610db")}
    assert feed.requisites("Вопросы — звоните +7 916 123-45-67") == []         # телефон без слів про переказ — контакт
    # картка з вердикту судді в іншому записі — та сама сутність, що й знайдена кодом
    row = {"entities": json.dumps([{"name": "4111-1111-1111-1111", "kind": "card"}]), "text": t, "channel": "x"}
    assert [k for k, _, kd in judge.post_entities(row) if kd == "card"] == ["4111111111111111"]


def test_judge_mislabelled_bot_as_card_is_an_account():
    row = {"entities": json.dumps([{"name": "@pay_bot", "kind": "card"}]), "text": "Оплата через @pay_bot", "channel": "x"}
    assert judge.post_entities(row) == [("@pay_bot", "@pay_bot", "account")]


def _post(url, ch, d, text, side="hostile"):
    return (url, ch, side, int(url.rsplit("/", 1)[1]), d, text, "1", None, len(text), "[]", 0, "test", d)


def test_duplicate_text_stored_once_and_counted_as_repost(make_client, radar_db):
    text = "Сбор на новый «Зонт-7» РЭБ " * 5
    radar_db.execute("INSERT INTO channels VALUES ('other', 'Інший', 'hostile', 'hostile', '1')")
    # той самий текст в іншому каналі: інший регістр, емодзі й пробіли — та сама копія
    added = feed.insert_posts(radar_db, [_post("https://t.me/other/9", "other", "2026-10-28 18:00:00", "🔥 " + text.upper() + "  \u200b"),
                                         _post("https://t.me/other/9", "other", "2026-10-28 18:00:00", text)])
    assert added == ["https://t.me/other/9"]                                   # повторний url — не нова публікація
    assert radar_db.execute("SELECT COUNT(*) FROM texts").fetchone()[0] == 4    # 3 ворожі + 1 дружній, копія не додала тексту
    t = radar_db.execute("SELECT copies, channels, first_url FROM texts WHERE hash=?", (feed.fingerprint(text),)).fetchone()
    assert tuple(t) == (2, 2, "https://t.me/enemy/2")
    # інша картка в тому самому шаблоні — інший текст (реквізити не губляться)
    assert feed.fingerprint("Карта 4111 1111 1111 1111, сбор") != feed.fingerprint("Карта 5555 5555 5555 4444, сбор")
    # суддя оцінює текст один раз, копія отримує той самий вердикт
    assert judge.candidates(radar_db) == []
    assert judge.share_verdicts(radar_db) == 1
    assert radar_db.execute("SELECT importance, usd FROM judged WHERE url='https://t.me/other/9'").fetchone()[:] == (2, 0.0)
    judge.novelty(history=radar.history())
    e = radar_db.execute("SELECT mentions, texts, reposts FROM entities WHERE key=?", (judge.entity_key("Зонт-7"),)).fetchone()
    assert tuple(e) == (2, 1, 1)
    c, _, _ = make_client()
    d = c.get("/v1/radar/digest", params={"from": "2026-10-23", "to": "2026-10-29"}, headers=H).json()
    top = d["items"][0]
    assert [i["url"] for i in d["items"]].count("https://t.me/other/9") == 0      # копія не окремий пункт дайджесту
    assert top["reposts"] == 1 and top["also"][0]["channel"] == "other"
    z = {t["name"]: t for t in c.get("/v1/radar/terms", headers=H).json()["items"]}["Зонт-7"]
    assert (z["count"], z["posts"], z["reposts"]) == (1, 2, 1)
    card = c.get(f"/v1/radar/entities/{judge.entity_key('Зонт-7')}", headers=H).json()
    assert len(card["mentions"]) == 1 and card["mentions"][0]["reposts"] == 1 and card["timeline"] == {"2026-10": 2}
    ch = {x["username"]: x for x in c.get("/v1/radar/channels", headers=H).json()}
    assert ch["enemy"]["reposted"] == 1 and ch["other"]["copies"] == 1


def test_migrates_old_posts_table(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE posts (url TEXT PRIMARY KEY, channel TEXT, side TEXT, post_id INTEGER, date TEXT, text TEXT, "
                "views TEXT, forwarded_from TEXT, chars INTEGER, categories TEXT, fundraising INTEGER, source TEXT, added TEXT)")
    t = "Сбор на аптечки и жгуты " * 5
    old.executemany("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [_post("https://t.me/a/1", "a", "2026-10-01 10:00:00", t), _post("https://t.me/b/2", "b", "2026-10-02 10:00:00", t)])
    old.commit()
    old.close()
    monkeypatch.setattr(feed, "DB", path)
    c = feed.db()
    assert c.execute("SELECT type FROM sqlite_master WHERE name='posts'").fetchone()[0] == "view"
    assert [tuple(r) for r in c.execute("SELECT url, copies FROM posts ORDER BY url")] == [("https://t.me/a/1", 2), ("https://t.me/b/2", 2)]
    assert c.execute("SELECT COUNT(*) FROM texts").fetchone()[0] == 1


def test_pipeline_stages_and_live_stats(make_client, radar_db):
    c, _, _ = make_client()
    d = c.get("/v1/radar/pipeline", headers=H).json()
    ids = [s["id"] for s in d["stages"]]
    assert ids[:2] == ["collect", "ingest"] and {"judge", "entities", "retrieval", "eval", "obs"} <= set(ids)
    assert {s["lane"] for s in d["stages"]} == {"src", "off", "on", "qa"}
    assert d["stats"]["ingest"][0] == "4 публікацій → 4 унікальних текстів"
    assert d["stats"]["judge"][0] == "оцінено 3 з 3 текстів-кандидатів"
    assert c.get("/v1/radar/pipeline").status_code == 401


def test_one_live_channel_does_not_move_default_period(make_client, radar_db):
    """Живий збір одного каналу в грудні: дайджест за замовчуванням і тренди лишаються на тижні, де є всі канали."""
    radar_db.execute("INSERT INTO channels VALUES ('live', 'Живий', 'hostile', 'hostile', '1')")
    feed.insert_posts(radar_db, [_post("https://t.me/live/5", "live", "2026-12-08 10:00:00", "Сбор на катушки оптоволокна " * 5)])
    radar_db.commit()
    c, _, _ = make_client()
    d = c.get("/v1/radar/digest", headers=H).json()
    assert (d["from"], d["to"]) == ("2026-10-23", "2026-10-29") and d["posts"]["hostile"] == 3
    assert "2026-12-07" not in c.get("/v1/radar/trends", headers=H).json()["weeks"]
