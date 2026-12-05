"""Lookup, community reporting, recovery kit, quiz, developer docs, PWA and admin."""
from __future__ import annotations

from datetime import datetime
from functools import wraps

from flask import (Blueprint, abort, current_app, flash, redirect, render_template,
                   request, send_from_directory, url_for)
from flask_login import current_user, login_required

from .. import community
from ..extensions import db
from ..ml.qr_engine import vpa_risk
from ..ml.url_analyzer import analyze_url
from ..models import Detection, Feedback, ScamReport, User
from ..quiz import QUESTIONS
from ..security import rate_limit

bp = Blueprint("tools", __name__)


# -- lookup -----------------------------------------------------------------
@bp.route("/lookup")
def lookup():
    query = (request.args.get("q") or "").strip()[:190]
    info = None
    heuristic = None
    if query:
        kind, value = community.detect_kind(query)
        if not kind:
            flash("Enter a UPI ID, a website link or a 10-digit mobile number.", "error")
        else:
            info = community.status_of(kind, value)
            if kind == "vpa":
                score, signals, _ = vpa_risk(value)
                heuristic = {"score": score, "official": False,
                             "notes": [s["text"] for s in signals]}
            elif kind == "domain":
                rep = analyze_url(query)
                heuristic = {"score": rep["score"], "official": rep["is_official"],
                             "notes": [s["text"] for s in rep["signals"]]}
    return render_template("lookup.html", query=query, info=info, heuristic=heuristic,
                           kinds=community.KINDS)


# -- community reports --------------------------------------------------------
@bp.route("/report", methods=["GET", "POST"])
@rate_limit(10)
def report():
    form = {"value": request.args.get("value", "")[:190]}
    if request.method == "POST":
        if not current_user.is_authenticated:
            flash("Please sign in to report a scam.", "info")
            return redirect(url_for("auth.login", next=url_for("tools.report")))
        form = request.form.to_dict()
        kind = form.get("kind", "")
        value = community.normalise(kind, form.get("value")) if kind in community.KINDS else None
        category = form.get("category", "")
        if not value:
            flash("That does not look like a valid UPI ID, link or mobile number.", "error")
        elif category not in community.CATEGORIES:
            flash("Choose the type of scam.", "error")
        elif kind == "domain" and community.is_official(value):
            flash("That is a recognised official website, so it cannot be reported.", "error")
        elif ScamReport.query.filter_by(kind=kind, value=value, user_id=current_user.id).first():
            flash("You have already reported this one.", "info")
        else:
            db.session.add(ScamReport(
                kind=kind, value=value, category=category, user_id=current_user.id,
                description=(form.get("description") or "").strip()[:500]))
            db.session.commit()
            flash("Thank you. Your report has been recorded.", "success")
            return redirect(url_for("tools.report"))

    return render_template("report.html", form=form, kinds=community.KINDS,
                           categories=community.CATEGORIES, flagged=community.flagged(),
                           threshold=community.REPORT_THRESHOLD)


# -- recovery kit -------------------------------------------------------------
@bp.route("/recovery", methods=["GET", "POST"])
@rate_limit(20)
def recovery():
    """Build complaint drafts. Nothing submitted here is stored."""
    form, drafts = {}, None
    if request.method == "POST":
        form = {k: (v or "").strip()[:1500] for k, v in request.form.items() if k != "csrf_token"}
        if not form.get("amount") or not form.get("what"):
            flash("Enter at least the amount lost and what happened.", "error")
        else:
            drafts = build_drafts(form)
    return render_template("recovery.html", form=form, drafts=drafts)


def build_drafts(f):
    def line(label, key):
        return f"{label}: {f.get(key) or '[fill in]'}"

    facts = "\n".join([
        line("Amount lost (Rs.)", "amount"),
        line("Date and time of transaction", "when"),
        line("Payment method / app", "method"),
        line("Transaction ID / UTR", "utr"),
        line("My bank and account (last 4 digits only)", "bank"),
        line("Fraudster's UPI ID / account", "payee"),
        line("Fraudster's phone number / link", "contact"),
    ])
    name = f.get("name") or "[your name]"
    today = datetime.now().strftime("%d %B %Y")
    cyber = (f"Date: {today}\n\nTo: The Cyber Crime Cell\nSubject: Complaint of online "
             f"payment fraud of Rs.{f['amount']}\n\nRespected Sir/Madam,\n\n"
             f"I wish to report that I have been defrauded. The details are below.\n\n{facts}\n\n"
             f"What happened:\n{f['what']}\n\nI request you to register my complaint, freeze "
             f"the beneficiary account and help recover the amount. I can provide screenshots "
             f"and bank statements.\n\nYours faithfully,\n{name}")
    bank = (f"Date: {today}\n\nTo: The Branch Manager\nSubject: Fraudulent transaction of "
            f"Rs.{f['amount']} - request to dispute and block\n\nDear Sir/Madam,\n\n"
            f"Please treat this as formal notice of a fraudulent transaction.\n\n{facts}\n\n"
            f"What happened:\n{f['what']}\n\nPlease block further debits, raise a dispute with "
            f"the beneficiary bank, and give me a written acknowledgement with a complaint "
            f"number.\n\nYours faithfully,\n{name}")
    return [("Cyber crime complaint", cyber), ("Letter to your bank", bank)]


# -- quiz, developers ---------------------------------------------------------
@bp.route("/quiz")
def quiz():
    return render_template("quiz.html", questions=QUESTIONS)


@bp.route("/developers")
def developers():
    return render_template("developers.html")


# -- PWA ------------------------------------------------------------------------
@bp.route("/manifest.webmanifest")
def manifest():
    return send_from_directory(current_app.static_folder, "manifest.webmanifest",
                               mimetype="application/manifest+json")


@bp.route("/sw.js")
def service_worker():
    resp = send_from_directory(current_app.static_folder, "js/sw.js",
                               mimetype="text/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@bp.route("/offline")
def offline():
    return render_template("offline.html")


# -- admin ----------------------------------------------------------------------
def admin_required(view):
    @wraps(view)
    @login_required
    def wrapper(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)
    return wrapper


@bp.route("/admin")
@admin_required
def admin():
    stats = {
        "Users": User.query.count(),
        "Checks": Detection.query.count(),
        "High risk": Detection.query.filter_by(risk_band="high").count(),
        "Reports pending": ScamReport.query.filter_by(status="pending").count(),
        "Helpful votes": Feedback.query.filter_by(agrees=True).count(),
        "Disputed verdicts": Feedback.query.filter_by(agrees=False).count(),
    }
    pending = (ScamReport.query.filter_by(status="pending")
               .order_by(ScamReport.created_at.desc()).limit(100).all())
    disputed = (Feedback.query.filter_by(agrees=False)
                .order_by(Feedback.created_at.desc()).limit(25).all())
    return render_template("admin.html", stats=stats, pending=pending, disputed=disputed)


@bp.route("/admin/report/<int:report_id>", methods=["POST"])
@admin_required
def moderate(report_id):
    row = db.session.get(ScamReport, report_id)
    status = request.form.get("status")
    if row is None or status not in ("approved", "rejected"):
        abort(404)
    row.status = status
    db.session.commit()
    flash(f"Report {status}.", "success")
    return redirect(url_for("tools.admin"))
