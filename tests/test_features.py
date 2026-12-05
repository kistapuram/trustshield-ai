"""Tests for the community, AI, recovery, PWA and security features.

    python -m pytest tests/ -v
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app
from app.community import indicators_in, normalise
from app.extensions import db
from app.ml import gemini
from app.models import Detection, ScamReport, User
from config import Config


class TestConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_ENGINE_OPTIONS = {}
    GEMINI_API_KEY = ""


@pytest.fixture(scope="module")
def shared_app():
    # one app per module: loading the models for every test costs a lot of memory
    return create_app(TestConfig)


@pytest.fixture
def app(shared_app):
    with shared_app.app_context():
        db.drop_all()
        db.create_all()
    shared_app.config.update(GEMINI_API_KEY="", CSRF_IN_TESTS=False)
    return shared_app


def make_user(app, email, admin=False):
    with app.app_context():
        user = User(name="Tester", email=email, is_admin=admin)
        user.set_password("password123")
        db.session.add(user)
        db.session.commit()


def sign_in(app, email):
    client = app.test_client()
    client.post("/auth/login", data={"email": email, "password": "password123"})
    return client


def member(app, email="member@example.com"):
    """A signed-in client, creating the account on first use."""
    with app.app_context():
        exists = User.query.filter_by(email=email).first() is not None
    if not exists:
        make_user(app, email)
    return sign_in(app, email)


def check(client, message):
    return client.post("/api/check/sms", json={"message": message}).get_json()


# -- privacy and security -----------------------------------------------------
@pytest.mark.parametrize("route", [
    "/dashboard", "/check/sms", "/check/qr", "/check/upi", "/history", "/history/1", "/history/export.csv"])
def test_signed_out_visitors_are_sent_to_sign_in(app, route):
    resp = app.test_client().get(route)
    assert resp.status_code == 302 and "/auth/login" in resp.headers["Location"]


def test_signed_out_posts_and_api_calls_are_refused(app):
    client = app.test_client()
    for route in ["/check/sms", "/check/qr", "/check/upi", "/history/1/delete"]:
        resp = client.post(route, data={"message": "hello"})
        assert resp.status_code == 302 and "/auth/login" in resp.headers["Location"], route
    for route in ["/api/check/sms", "/api/check/qr", "/api/check/upi", "/api/qr/decode", "/ai/screenshot"]:
        assert client.post(route, json={"message": "hello"}).status_code == 401, route
    assert client.get("/api/history").status_code == 401
    assert client.get("/api/detection/1").status_code == 401
    assert client.get("/api/status").status_code == 200
    with app.app_context():
        assert Detection.query.count() == 0


def test_members_cannot_see_or_change_each_others_checks(app):
    alice, bob = member(app, "alice@example.com"), member(app, "bob@example.com")
    det = check(alice, "Lunch at one?")["detection_id"]
    assert alice.get(f"/api/detection/{det}").status_code == 200
    assert bob.get(f"/api/detection/{det}").status_code == 403
    assert bob.get("/api/history").get_json()["count"] == 0
    assert bob.post(f"/detection/{det}/action", json={"action": "blocked"}).status_code == 404
    assert bob.post(f"/detection/{det}/feedback", json={"agrees": True}).status_code == 404
    bob.post(f"/history/{det}/delete")
    with app.app_context():
        assert db.session.get(Detection, det) is not None


def test_posts_without_a_csrf_token_are_rejected(app):
    client = member(app)
    app.config["CSRF_IN_TESTS"] = True
    assert client.post("/check/sms", data={"message": "hello"}).status_code == 400
    client.get("/check/sms")
    with client.session_transaction() as session:
        token = session["_csrf"]
    assert client.post("/check/sms", data={"message": "hello", "csrf_token": token}).status_code == 200


@pytest.mark.parametrize("target", ["//evil.example", "/\\evil.example", "https://evil.example"])
def test_login_does_not_redirect_off_site(app, target):
    make_user(app, "a@example.com")
    resp = app.test_client().post("/auth/login", query_string={"next": target},
                                  data={"email": "a@example.com", "password": "password123"})
    assert "evil" not in resp.headers["Location"]


def test_csv_export_neutralises_formulas(app):
    client = member(app)
    check(client, '=HYPERLINK("http://example.com","click")')
    assert "'=HYPERLINK" in client.get("/history/export.csv").get_data(as_text=True)


# -- community intelligence -----------------------------------------------------
def test_indicator_normalisation():
    assert normalise("phone", "+91 98765 43210") == "9876543210"
    assert normalise("domain", "https://WWW.Bad-Site.xyz/login") == "bad-site.xyz"
    assert normalise("vpa", "Someone@YBL") == "someone@ybl"
    assert normalise("vpa", "not a vpa") is None


def test_email_addresses_are_not_mistaken_for_upi_ids():
    assert not [v for k, v in indicators_in("write to someone@example.com") if k == "vpa"]


def test_reports_only_count_after_enough_different_users(app):
    message = "Please send the money to ramesh.k77@ybl today"
    before = check(member(app), message)["risk_score"]
    for n in range(3):
        make_user(app, f"u{n}@example.com")
        client = sign_in(app, f"u{n}@example.com")
        form = {"kind": "vpa", "value": "ramesh.k77@ybl", "category": "Impersonation"}
        client.post("/report", data=form)
        client.post("/report", data=form)  # a repeat must not count twice
        score = check(member(app), message)["risk_score"]
        if n < 2:
            assert score == before
    assert score > before
    with app.app_context():
        assert ScamReport.query.count() == 3


def test_admin_approval_activates_a_report(app):
    make_user(app, "user@example.com")
    make_user(app, "admin@example.com", admin=True)
    user = sign_in(app, "user@example.com")
    user.post("/report", data={"kind": "phone", "value": "9876543210", "category": "Other"})
    assert user.get("/admin").status_code == 403
    with app.app_context():
        report_id = ScamReport.query.one().id
    sign_in(app, "admin@example.com").post(f"/admin/report/{report_id}", data={"status": "approved"})
    reasons = check(member(app), "Call me on 9876543210")["explanation"]["reasons"]
    assert "community_reported" in [r["code"] for r in reasons]
    page = app.test_client().get("/report").get_data(as_text=True)
    assert "9876543210" not in page  # phone numbers are masked in public


def test_official_domains_cannot_be_reported(app):
    make_user(app, "user@example.com")
    sign_in(app, "user@example.com").post(
        "/report", data={"kind": "domain", "value": "hdfcbank.com", "category": "Other"})
    with app.app_context():
        assert ScamReport.query.count() == 0


# -- pages ------------------------------------------------------------------------
@pytest.mark.parametrize("route", [
    "/lookup", "/lookup?q=kyc.update@paytm", "/lookup?q=http://[bad", "/report", "/recovery",
    "/quiz", "/developers", "/assistant", "/offline", "/manifest.webmanifest", "/sw.js"])
def test_new_pages_render(app, route):
    resp = app.test_client().get(route)
    assert resp.status_code == 200
    resp.close()


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_result_page_renders_with_chat_in_every_language(app, lang):
    app.config["GEMINI_API_KEY"] = "test-key"
    resp = member(app).post(f"/check/sms?lang={lang}", data={"message": "KYC expired, share OTP"})
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200 and "data-chat-form" in html and "data-speak" in html


def test_recovery_builds_letters_and_stores_nothing(app):
    html = app.test_client().post("/recovery", data={"amount": "4999", "what": "Paid a fake seller"}) \
        .get_data(as_text=True)
    assert "Cyber crime complaint" in html and "Rs.4999" in html
    with app.app_context():
        assert Detection.query.count() == 0


# -- AI -----------------------------------------------------------------------------
def test_ai_reports_clearly_when_not_configured(app):
    resp = app.test_client().post("/ai/ask", json={"question": "Is this a scam?"})
    assert resp.status_code == 503 and "not configured" in resp.get_json()["error"]


def test_ai_receives_redacted_context_only_for_the_owner(app, monkeypatch):
    app.config["GEMINI_API_KEY"] = "test-key"
    sent = {}

    def fake_call(key, model, parts, system, history=None, timeout=25):
        sent["prompt"] = parts[0]["text"]
        return "Do not pay."

    monkeypatch.setattr(gemini, "_call", fake_call)
    owner = member(app)
    det = check(owner, "Your OTP is 482913 for account 123456789012")["detection_id"]
    body = {"question": "Why?", "detection_id": det}
    assert owner.post("/ai/ask", json=body).get_json()["answer"] == "Do not pay."
    assert "482913" not in sent["prompt"] and "123456789012" not in sent["prompt"]
    assert member(app, "other@example.com").post("/ai/ask", json=body).status_code == 404


def test_screenshot_upload_must_be_an_image(app):
    import io
    resp = member(app).post("/ai/screenshot", data={"image": (io.BytesIO(b"nope"), "a.png")})
    assert resp.status_code == 400
