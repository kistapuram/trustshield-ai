# TrustShield AI

[![live demo](https://img.shields.io/badge/live%20demo-online-2ea44f?style=flat-square)](https://trustshield-ai-4bio.onrender.com) ![python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![flask](https://img.shields.io/badge/flask-web%20app-000000?style=flat-square&logo=flask&logoColor=white) ![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![languages](https://img.shields.io/badge/languages-EN%20%C2%B7%20HI%20%C2%B7%20TE-0EA5E9?style=flat-square)

**Live demo:** <https://trustshield-ai-4bio.onrender.com>

*Hosted on a free plan: the first visit after a quiet spell can take up to a minute.*

**A multilingual intelligent digital guardian for preventing UPI, SMS and QR code fraud among digitally vulnerable users.**

TrustShield AI is a security layer that sits *before* a payment. A user shows it a suspicious SMS, a QR code
or a pending UPI request; it analyses the input, returns a **Fraud Risk Score from 0 to 100**, and explains —
in English, Hindi or Telugu — exactly why the input is or is not dangerous.

It is **not a payment application**. It never moves money, never holds a balance and never connects to a bank
account. The final decision always belongs to the user.

---

## Screenshots

<p align="center"><a href="https://trustshield-ai-4bio.onrender.com"><img src="docs/screenshots/01-home.png" alt="TrustShield AI home page" width="880"></a></p>

<table>
<tr><td width="50%" valign="top"><a href="docs/screenshots/02-sms-result.png"><img src="docs/screenshots/02-sms-result.png" alt="SMS check"></a><br><sub><b>SMS check</b>. A 0-100 fraud risk score with the reasons spelled out in plain language.</sub></td><td width="50%" valign="top"><a href="docs/screenshots/04-dashboard.png"><img src="docs/screenshots/04-dashboard.png" alt="Dashboard"></a><br><sub><b>Dashboard</b>. Checks, risk over time and recent results at a glance.</sub></td></tr>
</table>

## Quick start

```bash
cd Project_Code

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env            # add your own settings

python -m app.ml.train          # optional: retrains the models
python run.py                   # http://127.0.0.1:5000
```

Register an account in the app: checks, history and the check API require signing in. To give an account admin access:

```bash
flask --app run make-admin you@example.com
```

Run the tests:

```bash
python -m pytest tests/ -v
```

---

## Features

| Feature | What it does |
|---|---|
| **Three scanners** | SMS, QR (live camera) and UPI request risk scoring with explanations |
| **Guardian chat** | Gemini-powered follow-up questions about a result, in English, Hindi or Telugu |
| **Screenshot scanning** | Gemini reads the text from a message screenshot; the local engine scores it |
| **Community threat intelligence** | Users report UPI IDs, links and numbers; moderated or multiply-reported entries raise scores |
| **Safety lookup** | Check an ID, link or number before paying |
| **Recovery kit** | First-hour checklist plus cyber-crime and bank complaint drafts; nothing is stored |
| **Scam quiz** | Short awareness game |
| **Accessibility** | Read-aloud verdicts, larger text, share warning, save as PDF |
| **Installable app** | Progressive Web App with an offline page |
| **Admin panel** | Report moderation and disputed-verdict review |
| **Security** | CSRF tokens, per-IP rate limits, sign-in required for checks and history, secure headers |

The AI features are optional and never change the risk score. Set `GEMINI_API_KEY` in `.env`
(see `.env.example`) to enable them. Deployment steps are in [DEPLOY.md](DEPLOY.md).

---

## What it detects

| Channel | Input | What is analysed |
|---|---|---|
| **SMS** | Pasted message text | Phishing patterns, credential requests, KYC panic, reward and refund lures, collect-request scams, impersonation, plus reputation analysis of every link found |
| **QR** | **Live camera scan**, uploaded photo, or pasted payload | Decoded via the browser's native `BarcodeDetector` or OpenCV, then inspected: payee VPA, locked amounts, auto-debit mandates, foreign currency, embedded phishing URLs, hidden action schemes (`tel:`, `wifi:`, `intent:`) |
| **UPI** | Payment details the user describes | 20 transaction features scored by a Hybrid Contrastive + Attention neural network, plus explicit fraud rules |

### Risk bands

| Score | Band | Meaning |
|---|---|---|
| 0–30 | **Low Risk** | No meaningful fraud signals found |
| 31–60 | **Suspicious** | Patterns fraudsters commonly use — verify before acting |
| 61–100 | **High Risk** | Multiple strong indicators — do not proceed |

---

## How a score is produced

Two independent sources of evidence are fused with a damped noisy-OR rather than averaged:

```
P(fraud) = 1 − (1 − 0.92 · p_model) · (1 − 0.88 · p_rules)
```

This means either source alone can raise the alarm — a confident model on unfamiliar phrasing, or an
unmistakable rule hit the model was never trained on — while neither saturates the score, so an explanation
is always meaningful. Agreement between the two is reported as *confidence*.

### 1 · Statistical layer

- **SMS** — TF-IDF over word (1–2) and character (3–5) n-grams feeding a soft-voting ensemble of Logistic
  Regression and a 300-tree Random Forest.
- **UPI** — a **Hybrid Contrastive Learning** network: a shared-weight Siamese encoder with feature
  self-attention, trained on a combined contrastive + classification objective.

  It is implemented **directly in NumPy with hand-derived backpropagation** — no PyTorch or TensorFlow
  runtime is needed to train or serve it. The gradients are verified against numerical differentiation
  to a worst-case relative error of **2.6 × 10⁻⁷** (`tests/test_trustshield.py::test_gradients_match_numerical`).

  Architecture: feature tokenisation, self-attention, shared encoder, contrastive and classification
  losses, optimised with Adam under a cosine-annealed schedule with early stopping.

### 2 · Rule layer

Explicit fraud-pattern rules across 11 families, plus offline URL reputation analysis (shorteners,
typosquats, look-alike brand domains, risky TLDs, punycode, credential-harvesting paths). This layer is what
makes the explanations possible, and it keeps working for Hindi and Telugu messages that the English-trained
classifier has never seen.

### 3 · Explanation layer

Engines emit signals as `{code, weight}`. The explainer looks each code up in the language catalogue, so the
*same detection* renders in any supported language without the engines knowing anything about language.
Adding a language means adding one JSON file.

---

## Model performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SMS, held-out messages | 99.07% | 99.15% | 98.77% | 98.96% | 99.01% |
| SMS, unseen phrasing | 87.26% | 78.30% | 99.41% | 87.60% | 98.50% |
| UPI payment risk (simulated data) | 91.60% | 72.75% | 85.30% | 78.53% | 95.92% |

## Limitations

- The UPI model is trained on a synthetic corpus modelled on common Indian fraud patterns.
- The SMS classifier is trained on English; Hindi and Telugu rely on the rule layer.
- URL analysis is heuristic and offline.
- A low score is not a guarantee of safety.

---

## Project layout

```
trustshield/
├── run.py                     entry point
├── config.py                  configuration and risk bands
├── requirements.txt
├── models/                    trained artefacts + metrics.json
├── tests/test_trustshield.py  core tests (runnable without pytest) and feature tests
└── app/
    ├── __init__.py            application factory
    ├── models.py              User, Detection, Feedback, BlocklistEntry
    ├── blueprints/            main, auth, detect, api
    ├── i18n/                  en.json, hi.json, te.json
    ├── ml/
    │   ├── hybrid_model.py    Siamese + attention + contrastive (NumPy)
    │   ├── sms_engine.py      TF-IDF + LR/RF ensemble and rules
    │   ├── qr_engine.py       OpenCV decoding + payload analysis
    │   ├── upi_engine.py      feature building + rules
    │   ├── url_analyzer.py    offline URL reputation
    │   ├── risk_engine.py     score fusion and bands
    │   ├── explainer.py       localised explanations
    │   ├── datasets.py        synthetic corpora
    │   └── train.py           training + evaluation
    ├── templates/             Jinja2 + Tailwind
    └── static/
        ├── css/app.css        design system
        └── js/
            ├── app.js         interactions
            ├── shield3d.js    Three.js hero scene
            └── gauge3d.js     Three.js risk gauge
```

---

## Front end

Flask + Jinja2 templates, Tailwind CSS (CDN) and vanilla JavaScript — no build step.

Three.js powers two 3D components: a landing-page scene in which a phone checks an SMS, a QR code and a UPI
payment behind a protective barrier (with pointer parallax) and a volumetric risk gauge
that fills to the score and pulses at a rate set by the danger level. Both detect WebGL failure and fall back
gracefully — the gauge degrades to a clean SVG ring — and both honour `prefers-reduced-motion`.

The interface is dark-first with a light mode, glassmorphic surfaces and an aurora background. Because the
target users include people with low digital literacy and older eyes, there is a **"Larger text"** toggle,
large touch targets, high-contrast risk colours, and every warning leads with plain language before any
technical detail.

---

## JSON API

| Endpoint | Method | Body |
|---|---|---|
| `/api/status` | GET | — |
| `/api/check/sms` | POST | `{"message": "...", "lang": "en"}` |
| `/api/check/qr` | POST | `{"payload": "..."}` or `{"image_base64": "..."}` or multipart `image` |
| `/api/qr/decode` | POST | multipart `image` or `{"image_base64": "..."}` — decode only, used by the live scanner; scores nothing and stores nothing |
| `/api/check/upi` | POST | `{"payee_vpa": "...", "amount": 4999, "request_type": "collect", ...}` |
| `/api/history` | GET | `?limit=25` |
| `/api/detection/<id>` | GET | — |

```bash
curl -X POST http://127.0.0.1:5000/api/check/sms \
  -H "Content-Type: application/json" \
  -d '{"message":"Your KYC expired. Update at http://sbi-kyc-update.xyz","lang":"hi"}'
```

---

## Acknowledgements

- The network design draws on M. S. A. Mozumder et al., "Hybrid Contrastive Learning With Attention-Based
  Neural Networks for Robust Fraud Detection in Digital Payment Systems", IEEE Open Journal of the Computer
  Society, vol. 6, 2025, doi:10.1109/OJCS.2025.3581950.
- Optional SMS data: UCI SMS Spam Collection.

---

If money has already been lost: call **1930** (India's national cyber-crime helpline) and report at
[cybercrime.gov.in](https://cybercrime.gov.in) within the first few hours.
