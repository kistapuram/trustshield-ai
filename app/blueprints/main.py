"""Public pages, dashboard and detection history."""
from __future__ import annotations

import csv
import io
from collections import Counter, OrderedDict
from datetime import datetime, timedelta

from flask import (Blueprint, Response, current_app, flash, g, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func

from ..extensions import db
from ..models import Detection
from ..security import owns, scoped_detections

bp = Blueprint("main", __name__)


@bp.route("/")
def index():
    total = db.session.query(func.count(Detection.id)).scalar() or 0
    blocked = db.session.query(func.count(Detection.id)).filter(
        Detection.risk_band.in_(["high", "medium"])).scalar() or 0
    return render_template("index.html", total_checks=total, threats_found=blocked)


@bp.route("/dashboard")
@login_required
def dashboard():
    q = scoped_detections()
    detections = q.order_by(Detection.created_at.desc()).limit(8).all()

    counts = Counter()
    channels = Counter()
    for band, channel in q.with_entities(Detection.risk_band, Detection.channel).all():
        counts[band] += 1
        channels[channel] += 1

    total = sum(counts.values())

    # 14-day risk trend
    today = datetime.utcnow().date()
    trend = OrderedDict()
    for i in range(13, -1, -1):
        day = today - timedelta(days=i)
        trend[day.strftime("%d %b")] = {"count": 0, "avg_risk": 0, "_sum": 0}

    since = datetime.utcnow() - timedelta(days=14)
    for created, score in q.with_entities(
            Detection.created_at, Detection.risk_score).filter(
            Detection.created_at >= since).all():
        key = created.date().strftime("%d %b")
        if key in trend:
            trend[key]["count"] += 1
            trend[key]["_sum"] += score
    for row in trend.values():
        row["avg_risk"] = round(row["_sum"] / row["count"]) if row["count"] else 0
        row.pop("_sum")

    stats = {
        "total": total,
        "low": counts.get("low", 0),
        "medium": counts.get("medium", 0),
        "high": counts.get("high", 0),
        "threats": counts.get("high", 0) + counts.get("medium", 0),
        "channels": {"sms": channels.get("sms", 0),
                     "qr": channels.get("qr", 0),
                     "upi": channels.get("upi", 0)},
        "trend": trend,
    }
    return render_template("dashboard.html", stats=stats, detections=detections)


@bp.route("/history")
@login_required
def history():
    channel = request.args.get("channel", "all")
    band = request.args.get("band", "all")
    page = max(request.args.get("page", 1, type=int), 1)
    per_page = 15

    q = scoped_detections()
    if channel in ("sms", "qr", "upi"):
        q = q.filter_by(channel=channel)
    if band in ("low", "medium", "high"):
        q = q.filter_by(risk_band=band)

    total = q.count()
    detections = (q.order_by(Detection.created_at.desc())
                   .offset((page - 1) * per_page).limit(per_page).all())
    pages = max((total + per_page - 1) // per_page, 1)

    return render_template("history.html", detections=detections, channel=channel,
                           band=band, page=page, pages=pages, total=total)


@bp.route("/history/<int:det_id>")
@login_required
def detail(det_id):
    det = db.session.get(Detection, det_id)
    if det is None:
        flash("That check could not be found.", "error")
        return redirect(url_for("main.history"))
    if not owns(det):
        flash("That check belongs to another account.", "error")
        return redirect(url_for("main.history"))
    return render_template("detail.html", det=det)


@bp.route("/history/<int:det_id>/delete", methods=["POST"])
@login_required
def delete(det_id):
    det = db.session.get(Detection, det_id)
    if det is None:
        flash("That check could not be found.", "error")
    elif not owns(det):
        flash("That check belongs to another account.", "error")
    else:
        db.session.delete(det)
        db.session.commit()
        flash("Check deleted.", "success")
    return redirect(url_for("main.history"))


@bp.route("/history/export.csv")
@login_required
def export_csv():
    rows = scoped_detections().order_by(Detection.created_at.desc()).limit(2000).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "date", "type", "risk_score", "band", "verdict",
                     "confidence", "input", "explanation", "action"])
    def cell(value):
        # stop spreadsheet apps from running a pasted scam message as a formula
        text = str(value or "").replace("\n", " ")
        return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text

    for d in rows:
        writer.writerow([
            d.id,
            d.created_at.strftime("%Y-%m-%d %H:%M:%S") if d.created_at else "",
            d.channel, d.risk_score, d.risk_band, cell(d.verdict),
            round(d.confidence or 0, 3), cell(d.input_preview),
            cell(d.explanation), d.user_action or "",
        ])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=trustshield-history.csv"},
    )


@bp.route("/learn")
def learn():
    return render_template("learn.html")


@bp.route("/about")
def about():
    return render_template("about.html")


@bp.route("/healthz")
def healthz():
    return {"status": "ok", **current_app.guardian.status}
