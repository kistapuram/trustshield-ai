"""Database models for TrustShield AI."""
import json
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db, login_manager


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(190), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    language = db.Column(db.String(8), default="en", nullable=False)
    phone = db.Column(db.String(24))
    is_admin = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    last_seen = db.Column(db.DateTime, default=datetime.utcnow)

    detections = db.relationship(
        "Detection", backref="user", lazy="dynamic", cascade="all, delete-orphan"
    )

    def set_password(self, raw):
        self.password_hash = generate_password_hash(raw)

    def check_password(self, raw):
        return check_password_hash(self.password_hash, raw)

    @property
    def initials(self):
        parts = [p for p in self.name.split() if p]
        return "".join(p[0].upper() for p in parts[:2]) or "U"

    def __repr__(self):
        return f"<User {self.email}>"


class Detection(db.Model):
    """One security check performed by the Digital Guardian."""

    __tablename__ = "detections"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)

    guest_id = db.Column(db.String(32), index=True)  # owner when not signed in

    channel = db.Column(db.String(16), nullable=False, index=True)  # sms | qr | upi
    risk_score = db.Column(db.Integer, nullable=False)
    risk_band = db.Column(db.String(16), nullable=False, index=True)  # low | medium | high
    verdict = db.Column(db.String(64), nullable=False)
    confidence = db.Column(db.Float, default=0.0)

    input_preview = db.Column(db.String(400))
    raw_input = db.Column(db.Text)
    explanation = db.Column(db.Text)
    _signals = db.Column("signals", db.Text)          # JSON list of reason codes
    _details = db.Column("details", db.Text)          # JSON dict of engine internals

    language = db.Column(db.String(8), default="en")
    user_action = db.Column(db.String(24))            # proceeded | blocked | unknown
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    # ---- JSON helpers -------------------------------------------------
    @property
    def signals(self):
        return json.loads(self._signals) if self._signals else []

    @signals.setter
    def signals(self, value):
        self._signals = json.dumps(value, ensure_ascii=False)

    @property
    def details(self):
        return json.loads(self._details) if self._details else {}

    @details.setter
    def details(self, value):
        self._details = json.dumps(value, ensure_ascii=False, default=str)

    def to_dict(self):
        return {
            "id": self.id,
            "channel": self.channel,
            "risk_score": self.risk_score,
            "risk_band": self.risk_band,
            "verdict": self.verdict,
            "confidence": round(self.confidence or 0, 4),
            "input_preview": self.input_preview,
            "explanation": self.explanation,
            "signals": self.signals,
            "details": self.details,
            "language": self.language,
            "user_action": self.user_action,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<Detection {self.channel} {self.risk_score}>"


class Feedback(db.Model):
    """User agreement / disagreement with a verdict - drives model review."""

    __tablename__ = "feedback"

    id = db.Column(db.Integer, primary_key=True)
    detection_id = db.Column(db.Integer, db.ForeignKey("detections.id"), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    agrees = db.Column(db.Boolean, nullable=False)
    note = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    detection = db.relationship("Detection", backref=db.backref("feedback", lazy="dynamic"))


class BlocklistEntry(db.Model):
    """Community/curated list of known-bad UPI handles and domains."""

    __tablename__ = "blocklist"

    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(16), nullable=False, index=True)  # domain | vpa | keyword
    value = db.Column(db.String(190), nullable=False, index=True)
    reason = db.Column(db.String(255))
    severity = db.Column(db.Integer, default=40)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ScamReport(db.Model):
    """A user's report of a fraudulent UPI ID, domain or phone number."""

    __tablename__ = "scam_reports"
    __table_args__ = (db.UniqueConstraint("kind", "value", "user_id"),)

    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(16), nullable=False, index=True)  # vpa | domain | phone
    value = db.Column(db.String(190), nullable=False, index=True)
    category = db.Column(db.String(60), nullable=False)
    description = db.Column(db.String(500))
    status = db.Column(db.String(12), default="pending", nullable=False)  # pending | approved | rejected
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    reporter = db.relationship("User")
