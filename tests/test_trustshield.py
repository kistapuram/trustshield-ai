"""Test suite for TrustShield AI.

Run from the project root:

    python -m pytest tests/ -v        (if pytest is installed)
    python tests/test_trustshield.py  (standalone, no pytest needed)
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app import create_app
from app.extensions import db
from app.ml import risk_engine
from app.ml.explainer import available_languages, build_explanation, t
from app.ml.hybrid_model import (HybridConfig, HybridContrastiveAttentionNet,
                                 roc_auc)
from app.ml.qr_engine import analyze_payload, classify_payload, vpa_risk
from app.ml.sms_engine import rule_signals
from app.ml.upi_engine import build_features
from app.ml.url_analyzer import analyze_url, extract_urls
from config import Config


# ===========================================================================
# gradient correctness -- the model's hand-derived backprop
# ===========================================================================
def test_gradients_match_numerical():
    rng = np.random.default_rng(0)
    cfg = HybridConfig(n_features=6, token_dim=4, hidden_dim=8, embed_dim=5,
                       head_dim=4, seed=1)
    net = HybridContrastiveAttentionNet(cfg)

    B = 10
    X = rng.normal(size=(B, cfg.n_features))
    y = (rng.random(B) > 0.5).astype(float)
    perm = rng.permutation(B)
    ia, ib = perm[:5], perm[5:10]

    def total_loss():
        ctx = net._forward(X)
        p = np.clip(ctx["p"], 1e-9, 1 - 1e-9)
        cls = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        con, _ = net._contrastive(ctx["h"], y, ia, ib)
        return cfg.beta * cls + cfg.alpha * con

    grads, _, _, _ = net._backward(net._forward(X), y, ia, ib)

    eps, worst = 1e-6, 0.0
    for name in ["Wt", "Bt", "Wq", "Wk", "Wv", "W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]:
        flat = net.P[name].ravel()
        for i in rng.choice(flat.size, min(6, flat.size), replace=False):
            orig = flat[i]
            flat[i] = orig + eps; lp = total_loss()
            flat[i] = orig - eps; lm = total_loss()
            flat[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[name].ravel()[i]
            worst = max(worst, abs(num - ana) / max(abs(num), abs(ana), 1e-8))

    assert worst < 1e-4, f"gradient mismatch: {worst:.2e}"


def test_model_learns_a_separable_problem():
    rng = np.random.default_rng(3)
    n, d = 1200, 8
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0.4).astype(float)

    cfg = HybridConfig(n_features=d, epochs=40, seed=3, batch_size=128)
    net = HybridContrastiveAttentionNet(cfg).fit(X[:900], y[:900], verbose=False)
    auc = roc_auc(y[900:], net.predict_proba(X[900:]))
    assert auc > 0.9, f"expected AUC > 0.9 on a learnable problem, got {auc:.3f}"


def test_attention_importance_is_a_distribution():
    cfg = HybridConfig(n_features=10, seed=5,
                       feature_names=[f"f{i}" for i in range(10)])
    net = HybridContrastiveAttentionNet(cfg)
    imp = net.attention_importance(np.random.default_rng(0).normal(size=(4, 10)))
    assert imp.shape == (4, 10)
    assert np.allclose(imp.sum(axis=1), 1.0, atol=1e-6)
    assert (imp >= 0).all()


def test_model_save_load_roundtrip():
    cfg = HybridConfig(n_features=6, epochs=3, seed=7,
                       feature_names=[f"f{i}" for i in range(6)])
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] > 0).astype(float)
    net = HybridContrastiveAttentionNet(cfg).fit(X, y, verbose=False)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.npz")
        net.save(path)
        loaded = HybridContrastiveAttentionNet.load(path)
        assert np.allclose(net.predict_proba(X), loaded.predict_proba(X))


# ===========================================================================
# risk fusion
# ===========================================================================
def test_risk_bands_match_the_specification():
    assert risk_engine.band_for(0) == "low"
    assert risk_engine.band_for(30) == "low"
    assert risk_engine.band_for(31) == "medium"
    assert risk_engine.band_for(60) == "medium"
    assert risk_engine.band_for(61) == "high"
    assert risk_engine.band_for(100) == "high"


def test_fusion_is_monotonic_and_bounded():
    prev = -1
    for rule in range(0, 101, 10):
        out = risk_engine.fuse(0.5, rule)
        assert 0 <= out["risk_score"] <= 100
        assert out["risk_score"] >= prev
        prev = out["risk_score"]


def test_either_source_alone_can_raise_the_alarm():
    model_only = risk_engine.fuse(0.97, 0)
    rules_only = risk_engine.fuse(0.02, 95)
    assert model_only["risk_score"] > 60, "a confident model must be able to warn"
    assert rules_only["risk_score"] > 60, "an unmistakable rule hit must be able to warn"


def test_clean_input_scores_low():
    assert risk_engine.fuse(0.01, 0)["risk_band"] == "low"


def test_missing_model_falls_back_without_claiming_certainty():
    out = risk_engine.fuse(None, 100)
    assert out["model_available"] is False
    assert out["risk_score"] < 100, "rules-only mode must not claim total certainty"
    assert out["confidence"] < 0.6


# ===========================================================================
# URL analysis
# ===========================================================================
def test_official_domains_are_not_flagged():
    for url in ["https://www.icicibank.com/pay", "https://amazon.in/orders",
                "https://incometax.gov.in"]:
        assert analyze_url(url)["score"] == 0, url


def test_phishing_urls_score_high():
    for url in ["http://sbi-kyc-update.xyz/verify",
                "http://npci-upi-refund.top/claim?verify=account",
                "http://bit.ly/3xKp9z"]:
        assert analyze_url(url)["score"] >= 25, url


def test_ip_host_and_executable_are_caught():
    assert any(s["code"] == "ip_host" for s in analyze_url("http://192.168.1.44/login")["signals"])
    assert any(s["code"] == "executable" for s in analyze_url("http://x.top/update.apk")["signals"])


def test_url_extraction_from_text():
    urls = extract_urls("Update now at http://fake-kyc.xyz/verify or call 9812345678")
    assert len(urls) == 1 and "fake-kyc.xyz" in urls[0]


# ===========================================================================
# SMS rules
# ===========================================================================
def test_credential_request_is_detected():
    signals, score, _ = rule_signals(
        "Share the OTP received on your mobile to complete your SBI account verification.")
    assert any(s["code"] == "credential_request" for s in signals)
    assert score >= 30


def test_collect_request_scam_is_detected():
    signals, score, _ = rule_signals(
        "Refund initiated. Accept the request I sent and enter your UPI PIN to receive the money.")
    codes = {s["code"] for s in signals}
    assert "collect_request" in codes or "refund_lure" in codes
    assert score >= 25


def test_genuine_otp_scores_zero():
    _, score, _ = rule_signals(
        "882134 is your OTP for a transaction of Rs.1,299 at Flipkart. "
        "Valid for 10 minutes. Do not share this OTP with anyone. -ICICI Bank")
    assert score == 0, f"genuine OTP should not be flagged, got {score}"


def test_safe_markers_reduce_the_score():
    with_marker = rule_signals("Rs.500 debited. Avl Bal Rs.1000. Call helpline in your passbook.")[1]
    without = rule_signals("Rs.500 debited urgently click http://fake.xyz now")[1]
    assert with_marker < without


# ===========================================================================
# QR / UPI analysis
# ===========================================================================
def test_payload_classification():
    assert classify_payload("upi://pay?pa=a@ybl") == "upi"
    assert classify_payload("https://example.com") == "url"
    assert classify_payload("tel:+919812345678") == "action"
    assert classify_payload("just some text") == "text"


def test_known_psp_handle_is_accepted():
    score, signals, parts = vpa_risk("ramesh.kumar@okhdfcbank")
    assert score == 0
    assert parts["handle"] == "okhdfcbank"


def test_bait_vpa_is_flagged():
    score, signals, _ = vpa_risk("refund.helpdesk@ybl")
    assert score > 0
    assert any(s["code"] == "vpa_bait_word" for s in signals)


def test_mandate_qr_is_high_risk():
    result = analyze_payload(
        "upi://mandate?pa=quickcash@axl&am=2500&cu=INR&mandate=1&recur=MONTHLY")
    assert any(s["code"] == "mandate" for s in result["signals"])
    assert result["score"] >= 40


def test_genuine_merchant_qr_is_low_risk():
    result = analyze_payload(
        "upi://pay?pa=q83746251@ybl&pn=Sharma%20Store&mc=5411&tid=TXN123&cu=INR")
    assert result["score"] <= 30, f"genuine merchant QR scored {result['score']}"


def test_prefilled_amount_on_non_merchant_qr_is_flagged():
    result = analyze_payload("upi://pay?pa=someone@ybl&pn=Person&am=4999&cu=INR")
    assert any(s["code"] == "prefilled_amount" for s in result["signals"])


def test_upi_feature_vector_shape_and_range():
    vec, _ = build_features({
        "amount": 5000, "payee_vpa": "test@ybl", "request_type": "collect",
        "first_time": True, "in_contacts": False, "note": "urgent",
    })
    assert vec.shape == (20,)
    assert np.isfinite(vec).all()


# ===========================================================================
# i18n
# ===========================================================================
def test_all_languages_load():
    langs = available_languages()
    for code in ("en", "hi", "te"):
        assert code in langs


def test_every_signal_code_is_translated_in_every_language():
    """A missing translation would silently fall back to English for a user
    who cannot read it -- catch that here."""
    import json
    from pathlib import Path
    i18n = Path(__file__).resolve().parent.parent / "app" / "i18n"
    with (i18n / "en.json").open(encoding="utf-8") as fh:
        english = set(json.load(fh)["signals"])

    for code in ("hi", "te"):
        with (i18n / f"{code}.json").open(encoding="utf-8") as fh:
            other = set(json.load(fh)["signals"])
        missing = english - other
        assert not missing, f"{code}.json is missing translations: {sorted(missing)}"


def test_explanation_localises():
    risk = risk_engine.fuse(0.9, 80)
    signals = [{"code": "credential_request", "weight": 30}]
    texts = set()
    for lang in ("en", "hi", "te"):
        exp = build_explanation("sms", risk, signals, lang)
        assert exp["language"] == lang
        assert exp["reasons"], "explanation must carry reasons"
        texts.add(exp["verdict"])
    assert len(texts) == 3, "each language must produce a distinct verdict"


# ===========================================================================
# web application
# ===========================================================================
def _client(signed_in=True):
    class TestConfig(Config):
        TESTING = True
        SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
        WTF_CSRF_ENABLED = False

    app = create_app(TestConfig)
    client = app.test_client()
    if signed_in:
        client.post("/auth/register", data={
            "name": "Member", "email": "member@example.com",
            "password": "password123", "confirm": "password123"})
    return app, client


def test_public_pages_render():
    app, client = _client()
    for route in ["/", "/dashboard", "/history", "/learn", "/about",
                  "/check/sms", "/check/qr", "/check/upi", "/healthz"]:
        assert client.get(route).status_code == 200, route
    visitor = app.test_client()
    for route in ["/", "/learn", "/about", "/auth/login", "/auth/register"]:
        assert visitor.get(route).status_code == 200, route


def test_sms_check_flags_phishing_end_to_end():
    app, client = _client()
    resp = client.post("/api/check/sms", json={
        "message": "Dear User, your SBI KYC has expired. Account will be BLOCKED "
                   "today. Update now: http://sbi-kyc-update.xyz/verify"})
    data = resp.get_json()
    assert data["risk_band"] == "high"
    assert data["risk_score"] >= 61
    assert data["explanation"]["reasons"]


def test_sms_check_passes_genuine_message():
    app, client = _client()
    resp = client.post("/api/check/sms", json={
        "message": "882134 is your OTP for a transaction of Rs.1,299 at Flipkart. "
                   "Valid for 10 minutes. Do not share this OTP with anyone. -ICICI Bank"})
    assert resp.get_json()["risk_band"] == "low"


def test_upi_collect_from_stranger_is_high_risk():
    app, client = _client()
    resp = client.post("/api/check/upi", json={
        "payee_vpa": "quickcash9281@axl", "amount": 24999,
        "request_type": "collect", "initiated_by": "them",
        "first_time": True, "in_contacts": False, "note": "urgent refund"})
    data = resp.get_json()
    assert data["risk_band"] == "high"
    assert any(r["code"] == "collect_from_unknown" for r in data["explanation"]["reasons"])


def test_upi_routine_payment_is_low_risk():
    app, client = _client()
    resp = client.post("/api/check/upi", json={
        "payee_vpa": "ramesh.kumar@okhdfcbank", "amount": 450,
        "request_type": "pay", "initiated_by": "me",
        "first_time": False, "in_contacts": True, "note": "groceries"})
    assert resp.get_json()["risk_band"] == "low"


def test_qr_image_upload_decodes():
    import qrcode
    app, client = _client()
    buf = io.BytesIO()
    qrcode.make("upi://pay?pa=refund.helpdesk@ybl&pn=Refund&am=4999&cu=INR").save(buf, format="PNG")
    resp = client.post("/api/check/qr",
                       data={"image": (io.BytesIO(buf.getvalue()), "q.png")},
                       content_type="multipart/form-data")
    data = resp.get_json()
    assert resp.status_code == 200
    assert "refund.helpdesk@ybl" in data["input_preview"]
    assert data["risk_band"] in ("medium", "high")


def test_live_scanner_decodes_a_frame():
    """The camera scanner posts frames here; it must decode without scoring."""
    import qrcode
    app, client = _client()
    buf = io.BytesIO()
    qrcode.make("upi://pay?pa=refund.help@ybl&am=4999&cu=INR").save(buf, format="PNG")

    resp = client.post("/api/qr/decode",
                       data={"image": (io.BytesIO(buf.getvalue()), "frame.jpg")},
                       content_type="multipart/form-data")
    data = resp.get_json()
    assert data["found"] is True
    assert "refund.help@ybl" in data["payloads"][0]


def test_scanner_frames_do_not_create_detections():
    """Polling the decoder must not fill the user's history with frames."""
    import qrcode
    from app.models import Detection
    app, client = _client()
    buf = io.BytesIO()
    qrcode.make("upi://pay?pa=a@ybl").save(buf, format="PNG")

    for _ in range(3):
        client.post("/api/qr/decode",
                    data={"image": (io.BytesIO(buf.getvalue()), "frame.jpg")},
                    content_type="multipart/form-data")
    with app.app_context():
        assert Detection.query.count() == 0


def test_scanner_handles_a_frame_with_no_code():
    from PIL import Image
    app, client = _client()
    blank = io.BytesIO()
    Image.new("RGB", (200, 200), "white").save(blank, format="PNG")
    resp = client.post("/api/qr/decode",
                       data={"image": (io.BytesIO(blank.getvalue()), "f.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    assert resp.get_json()["found"] is False
    assert client.post("/api/qr/decode", json={}).status_code == 400


def test_detection_is_persisted_and_retrievable():
    app, client = _client()
    resp = client.post("/api/check/sms", json={"message": "Test message for storage"})
    det_id = resp.get_json()["detection_id"]
    assert client.get(f"/api/detection/{det_id}").status_code == 200
    assert client.get("/history").status_code == 200


def test_user_registration_and_login():
    app, client = _client(signed_in=False)
    resp = client.post("/auth/register", data={
        "name": "Test User", "email": "test@example.com",
        "password": "supersecret1", "language": "hi"}, follow_redirects=True)
    assert resp.status_code == 200

    client.get("/auth/logout", follow_redirects=True)
    resp = client.post("/auth/login", data={
        "email": "test@example.com", "password": "supersecret1"}, follow_redirects=True)
    assert resp.status_code == 200

    # a wrong password must be rejected -- log out first, since an already
    # authenticated visitor is correctly redirected away from the login page
    client.get("/auth/logout", follow_redirects=True)
    resp = client.post("/auth/login", data={
        "email": "test@example.com", "password": "wrongpassword"})
    assert resp.status_code == 401


def test_authenticated_user_is_redirected_away_from_login():
    app, client = _client(signed_in=False)
    client.post("/auth/register", data={
        "name": "Redirect User", "email": "redirect@example.com",
        "password": "supersecret1", "language": "en"}, follow_redirects=True)
    resp = client.get("/auth/login")
    assert resp.status_code == 302


def test_detections_are_scoped_to_their_owner():
    """One user must not be able to read another user's check."""
    app, client = _client(signed_in=False)
    client.post("/auth/register", data={
        "name": "Owner", "email": "owner@example.com",
        "password": "supersecret1", "language": "en"}, follow_redirects=True)
    det_id = client.post("/api/check/sms",
                         json={"message": "private message"}).get_json()["detection_id"]
    client.get("/auth/logout", follow_redirects=True)

    client.post("/auth/register", data={
        "name": "Other", "email": "other@example.com",
        "password": "supersecret1", "language": "en"}, follow_redirects=True)
    assert client.get(f"/api/detection/{det_id}").status_code == 403


def test_api_rejects_bad_input():
    app, client = _client()
    assert client.post("/api/check/sms", json={}).status_code == 400
    assert client.post("/api/check/sms", json={"message": "x" * 6000}).status_code == 400
    assert client.post("/api/check/qr", json={}).status_code == 400


def test_language_switch_changes_output_language():
    app, client = _client()
    msg = "Your KYC expired, account blocked. Verify at http://fake-kyc.xyz/login"
    en = client.post("/api/check/sms", json={"message": msg, "lang": "en"}).get_json()
    te = client.post("/api/check/sms", json={"message": msg, "lang": "te"}).get_json()
    assert en["risk_score"] == te["risk_score"], "score must not depend on language"
    assert en["explanation"]["verdict"] != te["explanation"]["verdict"]


# ===========================================================================
# standalone runner
# ===========================================================================
def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed, failed = 0, []
    print(f"Running {len(tests)} tests\n" + "=" * 62)
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            failed.append((name, traceback.format_exc()))
    print("=" * 62)
    print(f"{passed} passed, {len(failed)} failed")
    for name, tb in failed:
        print(f"\n--- {name} ---\n{tb}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
