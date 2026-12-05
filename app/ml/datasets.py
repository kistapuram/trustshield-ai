"""Synthetic training corpora for TrustShield AI.

Design note
-----------
A naive generator that draws fraud and genuine samples from disjoint
distributions produces a task any classifier solves perfectly, which teaches
the model nothing and makes it dangerously overconfident on real traffic.
Both generators here are therefore built to be *hard on purpose*:

* **UPI** - every transaction is drawn from one shared population. The label
  comes from a latent risk function with interaction terms (a collect request
  is mildly odd on its own, and seriously alarming only when it also comes
  from an unknown payee), plus Gaussian noise that creates genuine,
  irreducible Bayes error. No single feature separates the classes.
* **SMS** - the corpus deliberately includes *hard negatives* (real bill
  reminders that carry payment links and deadlines) and *hard positives*
  (quiet, polite scams with no link, no capitals and no obvious keywords).
  Templates are grouped into families so the trainer can hold entire
  phrasings out of training and measure real generalisation.

The resulting accuracy figures are lower than a toy generator would give, and
they are the honest ones.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# UPI transaction features
# ---------------------------------------------------------------------------
UPI_FEATURES = [
    "amount_log",             # log1p(amount) scaled
    "amount_deviation",       # z-score against the user's usual spend
    "hour_sin",               # cyclical time-of-day
    "hour_cos",
    "is_night",               # 23:00-05:00 window
    "new_payee",              # first ever transfer to this VPA
    "payee_age_days",         # how long the VPA has been known to us
    "txn_count_24h",          # user velocity
    "failed_attempts_24h",    # failed/declined attempts
    "is_collect_request",     # UPI pull request (highest-abuse flow)
    "handle_risk",            # PSP handle reputation
    "vpa_entropy",            # randomness of the VPA local part
    "name_mismatch",          # claimed name vs registered name
    "in_contacts",            # payee present in the user's contact book
    "device_change",          # new device/SIM since last session
    "location_change",        # geo jump since last transaction
    "note_urgency",           # urgency wording in the payment note
    "round_amount",           # suspiciously round high-value amount
    "velocity_spike",         # burst of transfers in a short window
    "beneficiary_reports",    # community reports against this beneficiary
]

N_UPI_FEATURES = len(UPI_FEATURES)


def generate_upi_dataset(n_samples=24000, fraud_ratio=0.18, seed=42,
                         noise=0.35, label_noise=0.008, gain=2.6):
    """Return ``(X, y, feature_names)`` for the UPI fraud model.

    ``noise`` blurs the latent risk score before the label is drawn.
    ``gain`` sharpens the latent score around its mean: at gain 1 most
    transactions sit in the ambiguous middle of the sigmoid and the labels are
    near-coin-flips, which caps the achievable AUC no matter how good the
    model is. Raising the gain makes fraud genuinely distinguishable while the
    overlap and interaction structure are preserved, which is the realistic
    regime: most payments are clearly fine, a few are clearly bad, and a
    meaningful minority are genuinely ambiguous.
    """
    rng = np.random.default_rng(seed)
    n = int(n_samples * 1.8)          # oversample, then rebalance to the ratio

    # ---- one shared population -----------------------------------------
    # Most users are habitual payers; a minority behave erratically. The
    # "propensity" variable creates correlated behaviour without determining
    # the label on its own.
    propensity = rng.beta(2.0, 5.0, n)

    amount = np.exp(rng.normal(6.4 + propensity * 1.9, 1.15, n))
    usual = 900.0
    hour = _sample_hours(rng, n, propensity)

    new_payee = (rng.random(n) < (0.16 + propensity * 0.62)).astype(float)
    in_contacts = (rng.random(n) < (0.82 - propensity * 0.6) * (1 - new_payee * 0.55)).astype(float)
    payee_age = np.where(new_payee > 0,
                         rng.gamma(1.2, 6, n),
                         rng.gamma(4.0, 80, n))

    collect = (rng.random(n) < (0.10 + propensity * 0.45)).astype(float)
    handle_risk = np.clip(rng.beta(1.6 + propensity * 4, 8 - propensity * 5, n), 0, 1)
    vpa_entropy = np.clip(rng.normal(0.44 + propensity * 0.32, 0.15, n), 0, 1)
    name_mismatch = (rng.random(n) < (0.05 + propensity * 0.55)).astype(float)

    txn_24h = rng.poisson(3 + propensity * 5, n).astype(float)
    failed_24h = rng.poisson(0.2 + propensity * 1.4, n).astype(float)
    device_change = (rng.random(n) < (0.06 + propensity * 0.36)).astype(float)
    location_change = (rng.random(n) < (0.08 + propensity * 0.38)).astype(float)
    note_urgency = np.clip(rng.beta(1.3 + propensity * 4.5, 10 - propensity * 7, n), 0, 1)
    velocity = np.clip(rng.beta(1.4 + propensity * 3.5, 9 - propensity * 6, n), 0, 1)
    reports = np.clip(rng.beta(1.1 + propensity * 2.6, 9 - propensity * 5.5, n), 0, 1)

    is_night = ((hour >= 23) | (hour <= 5)).astype(float)
    amount_dev = np.clip((np.log1p(amount) - np.log1p(usual)) / 1.6, -3, 6)
    round_amt = ((amount >= 5000) & (np.abs(amount % 1000) < 1)).astype(float)

    # ---- latent risk: additive terms are weak, interactions carry the signal
    z = (
        -2.55
        + 0.40 * amount_dev
        + 0.55 * collect
        + 0.45 * new_payee
        + 1.05 * handle_risk
        + 0.60 * name_mismatch
        - 0.85 * in_contacts
        + 0.50 * note_urgency
        + 0.35 * device_change
        + 0.30 * location_change
        + 0.75 * reports
        + 0.40 * velocity
        + 0.25 * is_night
        + 0.30 * vpa_entropy
        + 0.20 * np.clip(failed_24h / 6.0, 0, 1)
        # --- interactions: the combinations that actually signal fraud -----
        + 1.75 * collect * (1 - in_contacts)            # pull from a stranger
        + 1.15 * collect * new_payee
        + 0.95 * new_payee * np.clip(amount_dev, 0, None) * 0.5
        + 0.85 * is_night * np.clip(amount_dev, 0, None) * 0.5
        + 0.90 * name_mismatch * (1 - in_contacts)
        + 0.80 * device_change * new_payee
        + 0.70 * handle_risk * vpa_entropy * 2.0
        - 0.95 * in_contacts * (1 - new_payee)          # habitual, safe payment
    )
    z = z + rng.normal(0, noise, n)                     # irreducible error
    z = z.mean() + gain * (z - z.mean())                # sharpen (see docstring)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p).astype(float)

    # a small share of labels are simply wrong, as in any real-world dataset
    flip = rng.random(n) < label_noise
    y[flip] = 1 - y[flip]

    # ---- assemble the feature matrix ------------------------------------
    X = np.column_stack([
        np.log1p(amount) / 12.0,
        amount_dev,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        is_night,
        new_payee,
        np.clip(np.log1p(payee_age) / 7.0, 0, 1),
        np.clip(txn_24h / 15.0, 0, 1),
        np.clip(failed_24h / 6.0, 0, 1),
        collect,
        handle_risk,
        vpa_entropy,
        name_mismatch,
        in_contacts,
        device_change,
        location_change,
        note_urgency,
        round_amt,
        velocity,
        reports,
    ]).astype(np.float64)

    # measurement noise on the continuous columns
    cont = [0, 1, 6, 7, 8, 10, 11, 16, 18, 19]
    X[:, cont] += rng.normal(0, 0.035, (n, len(cont)))
    X = np.clip(X, -3.5, 6.5)

    X, y = _rebalance(X, y, fraud_ratio, n_samples, rng)
    return X, y, list(UPI_FEATURES)


def _sample_hours(rng, n, propensity):
    """Erratic users transact later at night, but plenty of genuine users do too."""
    day = rng.normal(14.5, 4.2, n) % 24
    night = (rng.normal(1.5, 3.0, n)) % 24
    pick = rng.random(n) < (0.12 + propensity * 0.4)
    return np.where(pick, night, day).astype(int) % 24


def _rebalance(X, y, fraud_ratio, n_samples, rng):
    """Trim to the requested size and fraud ratio without reordering bias."""
    n_fraud = int(n_samples * fraud_ratio)
    n_genuine = n_samples - n_fraud

    fraud_idx = np.flatnonzero(y == 1)
    genuine_idx = np.flatnonzero(y == 0)
    rng.shuffle(fraud_idx)
    rng.shuffle(genuine_idx)

    take_f = fraud_idx[:min(n_fraud, len(fraud_idx))]
    take_g = genuine_idx[:min(n_genuine, len(genuine_idx))]
    idx = np.concatenate([take_f, take_g])
    rng.shuffle(idx)
    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# SMS corpus
# ---------------------------------------------------------------------------
# Each entry is (family, template). Families let the trainer hold entire
# phrasings out of training, so the test score measures generalisation to
# wording the model has never seen rather than template memorisation.

_FRAUD_TEMPLATES = [
    # ---- loud, obvious scams ------------------------------------------
    ("payment_panic", "Dear customer, Rs.{amt} has been debited from your account {acct}. If not done by you click {url} to cancel immediately."),
    ("payment_panic", "ALERT: Your account was debited Rs.{amt} towards {merch}. To reverse this transaction visit {url} within 30 minutes."),
    ("payment_panic", "Your UPI ID has been used for a payment of Rs.{amt}. Not you? Report now at {url} or call {phone}."),
    ("kyc", "Dear User, your {bank} KYC has expired. Your account will be BLOCKED today. Update KYC now: {url}"),
    ("kyc", "URGENT: {bank} account suspended due to incomplete KYC. Complete verification within 24 hours {url}"),
    ("kyc", "Your PAN card is not linked with {bank} account. Account will be frozen. Link now {url}"),
    ("kyc", "Your Aadhaar is not updated with {bank}. Services will stop in 12 hrs. Update: {url}"),
    ("lottery", "Congratulations! You have won Rs.{big} in {bank} lucky draw. Claim your prize here {url}"),
    ("lottery", "Dear winner, your mobile number won {big} in KBC lottery. Contact {phone} to claim. Send your bank details."),
    ("lottery", "Congrats! Rs.{big} approved as loan without documents. Accept now {url}"),
    ("cashback", "You have received a cashback of Rs.{amt}! Click {url} and enter your UPI PIN to credit the amount."),
    ("cashback", "Your {merch} reward points worth Rs.{amt} expire today. Redeem instantly at {url}"),
    ("cashback", "FREE Rs.{amt} recharge offer! Limited time. Register at {url} with your UPI id and PIN."),
    ("refund", "Your electricity bill refund of Rs.{amt} is pending. Submit account details at {url} to receive it."),
    ("refund", "Income Tax refund of Rs.{amt} is approved. Update your bank account {url} to receive the amount."),
    ("utility", "Dear Consumer, your electricity connection will be disconnected tonight at 9:30 PM as your previous bill is not updated. Contact {phone} immediately."),
    ("utility", "Your gas connection subsidy is on hold. Update details today at {url} to avoid cancellation."),
    ("parcel", "Your parcel is held at customs due to incomplete address. Pay Rs.{amt} clearance fee here {url}"),
    ("parcel", "{merch} delivery failed. Reschedule your package by paying Rs.{amt} at {url}"),
    ("credential", "Share the OTP received on your mobile to complete your {bank} account verification. Failure will block the account."),
    ("credential", "Dear customer, kindly share your debit card number, CVV and expiry to reactivate your blocked card. Call {phone}"),
    ("credential", "{bank} security team: confirm your UPI PIN at {url} to stop unauthorised access to your account."),
    ("job", "Work from home and earn Rs.{amt} daily. Register with Rs.499 joining fee at {url}"),
    ("job", "Part time job offer! Earn Rs.{big} per month. Only for selected candidates. Whatsapp {phone}"),
    ("investment", "Double your money in 30 days with guaranteed returns. Invest now {url}. Limited slots."),
    ("investment", "Your trading account is approved. Deposit Rs.{amt} today and get {big} bonus {url}"),

    # ---- HARD POSITIVES: quiet, polite, no link, no capitals ------------
    ("soft_social", "Hi, I sent Rs.{amt} to your number by mistake while paying someone else. Could you please return it? Sorry for the trouble."),
    ("soft_social", "Hello, this is {name} from the office. I am in a meeting and cannot use my phone. Please pay Rs.{amt} to the vendor, I will return it by evening."),
    ("soft_social", "Beta, I am at the hospital with your uncle and my card is not working. Please send Rs.{amt} quickly, I will explain later."),
    ("soft_social", "Sir, I am posted at the army camp and being transferred. I want to buy your item at your price. I am sending the payment request, please accept it."),
    ("soft_collect", "I have sent the payment request for Rs.{amt} on your UPI app. Please approve it so the amount reaches you."),
    ("soft_collect", "Payment request sent for the refund amount. Kindly approve from your side to receive Rs.{amt}."),
    ("soft_collect", "To receive your security deposit of Rs.{amt} back, please accept the request I have sent on your UPI."),
    ("soft_impersonation", "Good morning, calling from {bank} branch regarding your account. Please confirm your registered mobile and the last six digits on your card."),
    ("soft_impersonation", "This is regarding your {merch} order. There is an issue with the payment. Our executive will call you from {phone} shortly."),
    ("soft_rental", "I liked your flat listing. I am transferring the advance of Rs.{amt} today. Please confirm your UPI id and accept the request I send."),
]

_LEGIT_TEMPLATES = [
    # ---- plainly genuine -----------------------------------------------
    ("bank_alert", "Rs.{amt} debited from A/c XX{last4} on {date} to {merch} UPI Ref {ref}. Not you? Call {bank} helpline in your passbook."),
    ("bank_alert", "Rs.{amt} credited to your A/c XX{last4} on {date}. Avl Bal Rs.{bal}. - {bank}"),
    ("bank_alert", "A/c XX{last4} debited Rs.{amt} on {date} towards ATM withdrawal. Avl bal Rs.{bal}. -{bank}"),
    ("bank_alert", "Your A/c XX{last4} is credited with salary Rs.{bal} on {date}. -{bank}"),
    ("bank_alert", "Cheque no {ref} for Rs.{amt} has been cleared from your account XX{last4} on {date}."),
    ("bank_alert", "Interest of Rs.{amt} credited to your savings account XX{last4} on {date}."),
    ("otp", "{otp} is your OTP for the transaction of Rs.{amt} at {merch}. Valid for 10 minutes. Do not share this OTP with anyone. -{bank}"),
    ("otp", "Use OTP {otp} to login. This OTP is valid for 5 minutes. {bank} never asks for OTP."),
    ("otp", "{otp} is your one time password for {merch} account verification. Never share it with anyone."),
    ("otp", "Your verification code is {otp}. Do not share this code with anyone including {bank} staff."),
    ("delivery", "Your {merch} order {ref} has been shipped and will arrive on {date}. Track in the app."),
    ("delivery", "Your {merch} order {ref} is out for delivery today. Delivery agent will contact you."),
    ("delivery", "Your {merch} order {ref} has been delivered. Thank you for shopping with us."),
    ("travel", "PNR {ref} confirmed. Train departs on {date}. Happy journey. -IRCTC"),
    ("travel", "Your cab is arriving in 3 minutes. Vehicle number DL{last4}. Driver will call you."),
    ("travel", "Your flight {ref} on {date} is on time. Web check-in is now open in the app."),
    ("appointment", "Your appointment at {merch} clinic is confirmed for {date} at 11:00 AM."),
    ("appointment", "Reminder: parent teacher meeting on {date} at 10 AM in the school auditorium."),
    ("civic", "Your LPG subsidy of Rs.{amt} has been credited to your bank account on {date}."),
    ("civic", "Your passport application {ref} has been dispatched. Track on the official website."),
    ("promo", "Flat 40% off on all items at {merch} this weekend. Visit your nearest store. T&C apply."),
    ("promo", "{merch} Big Sale starts {date}. Shop your favourites in the app. Reply STOP to opt out."),
    ("promo", "Get 10% cashback on your next {merch} purchase using the app. Offer valid till {date}."),

    # ---- HARD NEGATIVES: genuine, but with links, deadlines and money ----
    ("bill_link", "Your {merch} bill of Rs.{amt} is due on {date}. Pay now at {safe_url} to avoid late charges."),
    ("bill_link", "Reminder: your {bank} credit card payment of Rs.{amt} is due {date}. Pay via {safe_url} or the {bank} app."),
    ("bill_link", "Your electricity bill Rs.{amt} is overdue. Kindly pay before {date} to avoid disconnection. Visit {safe_url}"),
    ("bill_link", "Your broadband plan expires on {date}. Renew Rs.{amt} at {safe_url} to continue uninterrupted service."),
    ("bill_link", "Your insurance premium of Rs.{amt} is due on {date}. Renew online at {safe_url} or visit your branch."),
    ("urgent_legit", "URGENT: Your {merch} subscription ends today. Renew now in the app to keep your benefits."),
    ("urgent_legit", "Last day! Your {merch} offer of Rs.{amt} cashback expires tonight. Shop in the app now."),
    ("urgent_legit", "Action required: complete your {merch} profile before {date} to continue using the service."),
    ("kyc_legit", "Dear customer, your {bank} KYC is due for periodic update. Please visit your nearest branch with ID proof before {date}. We will never ask for OTP or PIN over phone."),
    ("kyc_legit", "As per RBI guidelines, please re-verify your {bank} account details at any branch. {bank} never asks for card details or OTP on call or SMS."),
    ("refund_legit", "Your refund of Rs.{amt} for order {ref} has been processed and will reflect in your account XX{last4} within 5 working days. -{merch}"),
    ("refund_legit", "Refund of Rs.{amt} initiated for your cancelled {merch} order {ref}. No action is needed from your side."),
    ("collect_legit", "{merch} has sent you a payment request of Rs.{amt} for order {ref}. Approve only if you placed this order."),
]

_BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "PNB", "Kotak Bank",
          "Bank of Baroda", "Canara Bank", "Union Bank", "IndusInd Bank"]
_MERCHANTS = ["Amazon", "Flipkart", "Myntra", "Swiggy", "Zomato", "Jio",
              "Airtel", "BigBasket", "Paytm Mall", "Reliance Digital",
              "Apollo Pharmacy", "Croma"]
_NAMES = ["Rakesh", "Suresh", "Priya", "Anil", "Meena", "Vijay", "Lakshmi", "Ravi"]
_SHORT_URLS = ["bit.ly/{s}", "tinyurl.com/{s}", "rb.gy/{s}", "cutt.ly/{s}",
               "is.gd/{s}", "t.ly/{s}", "shorturl.at/{s}"]
_FAKE_DOMAINS = [
    "sbi-kyc-update.{tld}/verify", "hdfc-secure-login.{tld}/update",
    "icici-verify.{tld}/kyc", "npci-upi-refund.{tld}/claim",
    "axis-netbanking.{tld}/reactivate", "paytm-cashback-offer.{tld}/claim",
    "bank-verify-portal.{tld}/form", "upi-refund-portal.{tld}/accept",
    "kyc-update-online.{tld}/submit",
]
_TLDS = ["xyz", "top", "info", "online", "site", "club", "icu", "cf", "tk", "buzz"]
# genuine short links that appear in real bill reminders
_SAFE_URLS = ["www.amazon.in/payments", "www.flipkart.com/orders",
              "www.icicibank.com/pay", "www.hdfcbank.com/paynow",
              "www.airtel.in/recharge", "www.jio.com/pay",
              "www.bankofbaroda.in/billpay", "www.irctc.co.in"]


def generate_sms_dataset(n_samples=12000, fraud_ratio=0.45, seed=42,
                         label_noise=0.008, holdout_families=None):
    """Return ``(texts, labels, families)``.

    ``families`` names the template family each message came from, so the
    caller can split by family and measure generalisation to unseen phrasings.
    ``holdout_families`` optionally restricts generation to (or excludes) a
    set of families.
    """
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    fraud_pool = _FRAUD_TEMPLATES
    legit_pool = _LEGIT_TEMPLATES
    if holdout_families:
        keep = set(holdout_families)
        fraud_pool = [t for t in _FRAUD_TEMPLATES if t[0] in keep] or _FRAUD_TEMPLATES
        legit_pool = [t for t in _LEGIT_TEMPLATES if t[0] in keep] or _LEGIT_TEMPLATES

    texts, labels, families = [], [], []

    for _ in range(n_fraud):
        family, tpl = fraud_pool[rng.integers(len(fraud_pool))]
        texts.append(_fill_fraud(tpl, rng, family))
        labels.append(1)
        families.append(family)

    for _ in range(n_legit):
        family, tpl = legit_pool[rng.integers(len(legit_pool))]
        texts.append(_fill_legit(tpl, rng, family))
        labels.append(0)
        families.append(family)

    labels = np.asarray(labels)
    flip = rng.random(len(labels)) < label_noise
    labels[flip] = 1 - labels[flip]

    idx = rng.permutation(len(texts))
    return ([texts[i] for i in idx], labels[idx],
            [families[i] for i in idx])


def sms_families():
    """All template families, split by class."""
    return {
        "fraud": sorted({f for f, _ in _FRAUD_TEMPLATES}),
        "legit": sorted({f for f, _ in _LEGIT_TEMPLATES}),
    }


def _rand_token(rng, n=7):
    chars = "abcdefghijkmnopqrstuvwxyz0123456789"
    return "".join(chars[i] for i in rng.integers(0, len(chars), n))


def _fill_fraud(tpl, rng, family):
    soft = family.startswith("soft_")

    if rng.random() < 0.55:
        url = _SHORT_URLS[rng.integers(len(_SHORT_URLS))].format(s=_rand_token(rng, 6))
    else:
        url = _FAKE_DOMAINS[rng.integers(len(_FAKE_DOMAINS))].format(
            tld=_TLDS[rng.integers(len(_TLDS))])
    if rng.random() < 0.7:
        url = "http://" + url

    text = tpl.format(
        amt=f"{rng.integers(199, 49999):,}",
        big=f"{rng.integers(5, 95)},00,000",
        acct=f"XX{rng.integers(1000, 9999)}",
        bank=_BANKS[rng.integers(len(_BANKS))],
        merch=_MERCHANTS[rng.integers(len(_MERCHANTS))],
        name=_NAMES[rng.integers(len(_NAMES))],
        url=url,
        phone=f"+91{rng.integers(70, 99)}{rng.integers(10000000, 99999999)}",
    )
    # hard positives stay calm: no shouting, no extra pressure lines
    return _add_noise(text, rng, loud=not soft)


def _fill_legit(tpl, rng, family):
    text = tpl.format(
        amt=f"{rng.integers(50, 25000):,}",
        bal=f"{rng.integers(1000, 250000):,}",
        last4=f"{rng.integers(1000, 9999)}",
        otp=f"{rng.integers(100000, 999999)}",
        ref=f"{rng.integers(100000000, 999999999)}",
        date=f"{rng.integers(1, 28):02d}-{rng.integers(1, 12):02d}-2025",
        bank=_BANKS[rng.integers(len(_BANKS))],
        merch=_MERCHANTS[rng.integers(len(_MERCHANTS))],
        safe_url="https://" + _SAFE_URLS[rng.integers(len(_SAFE_URLS))],
    )
    # hard negatives may shout a little, just like real marketing does
    loud = family in ("urgent_legit", "promo") and rng.random() < 0.35
    return _add_noise(text, rng, loud=loud)


def _add_noise(text, rng, loud):
    """Surface variation so the classifier cannot memorise templates."""
    if loud and rng.random() < 0.3:
        text = text.upper()
    if loud and rng.random() < 0.25:
        text += " Hurry! Offer valid for limited time only."
    if loud and rng.random() < 0.18:
        text = text.replace("a", "@", 1)
    if rng.random() < 0.15:
        text = text.replace("Rs.", "INR ")
    if rng.random() < 0.12:
        text = text.replace(" ", "  ", 1)
    if rng.random() < 0.10:
        text += " -Team " + _MERCHANTS[rng.integers(len(_MERCHANTS))]
    if rng.random() < 0.08:                 # dropped/typo characters
        i = int(rng.integers(0, max(len(text) - 1, 1)))
        text = text[:i] + text[i + 1:]
    return text.strip()
