import json
import os
from typing import Any, Dict, List, Optional, Set

import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google.oauth2 import service_account
from google.auth.transport.requests import Request

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID", "galexi-eebbe")
FIREBASE_SERVICE_ACCOUNT = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")
FCM_SCOPE = "https://www.googleapis.com/auth/firebase.messaging"


class PushData(BaseModel):
    token: Optional[str] = None
    topic: Optional[str] = None
    title: str
    body: str
    subtitle: Optional[str] = None
    send_id: Optional[str] = None
    chat_id: Optional[str] = None
    sender_id: Optional[str] = None
    sender_name: Optional[str] = None
    sender_pic: Optional[str] = None
    image_url: Optional[str] = None


def get_access_token() -> str:
    if not FIREBASE_SERVICE_ACCOUNT:
        raise RuntimeError("Missing FIREBASE_SERVICE_ACCOUNT environment variable")
    service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT)
    credentials = service_account.Credentials.from_service_account_info(
        service_account_info,
        scopes=[FCM_SCOPE],
    )
    credentials.refresh(Request())
    return credentials.token


def supabase_headers() -> Dict[str, str]:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }


def supabase_get(path: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return []
    res = requests.get(
        f"{SUPABASE_URL}/rest/v1/{path}",
        headers=supabase_headers(),
        params=params,
        timeout=10,
    )
    if res.ok:
        data = res.json()
        return data if isinstance(data, list) else []
    return []


def send_fcm(access_token: str, data: PushData) -> Dict[str, Any]:
    url = f"https://fcm.googleapis.com/v1/projects/{PROJECT_ID}/messages:send"
    fcm_data = {
        "title": data.title,
        "body": data.body,
        "subtitle": data.subtitle or "",
        "send_id": data.send_id or "",
        "chat_id": data.chat_id or "",
        "sender_id": data.sender_id or "",
        "sender_name": data.sender_name or "",
        "sender_pic": data.sender_pic or "",
        "image_url": data.image_url or "",
    }
    fcm_message: Dict[str, Any] = {
        "data": fcm_data,
        "android": {"priority": "HIGH"},
    }
    if data.topic:
        fcm_message["topic"] = data.topic
    else:
        fcm_message["token"] = data.token

    res = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={"message": fcm_message},
        timeout=15,
    )
    try:
        body = res.json()
    except ValueError:
        body = {"message": res.text}
    return {"ok": res.ok, "status": res.status_code, "response": body}


def parse_message_preview(raw_msg: str, msg_type: str) -> tuple[str, Optional[str]]:
    raw = (raw_msg or "").strip()
    if msg_type == "reply":
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "body" in obj:
                return (str(obj.get("body") or "Replied to a message"), None)
        except Exception:
            pass
        if "rpy" in raw:
            parts = raw.split("rpy")
            if len(parts) >= 3:
                return (parts[2].strip() or "Replied to a message", None)

    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj.get("url"):
            caption = str(obj.get("caption") or "").strip()
            return (caption if caption else "Sent a photo", str(obj["url"]))
    except Exception:
        pass

    if msg_type == "image" and raw.startswith("http"):
        return ("Sent a photo", raw)

    return (raw or "New message", None)


@app.get("/")
def home():
    return {"status": "running"}


@app.get("/check")
def check():
    return {
        "project_id_configured": bool(PROJECT_ID),
        "service_account_configured": bool(FIREBASE_SERVICE_ACCOUNT),
        "supabase_configured": bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY),
    }


@app.post("/send")
def send_notification(data: PushData):
    if not data.token and not data.topic:
        raise HTTPException(status_code=400, detail="Either 'token' or 'topic' is required")
    access_token = get_access_token()
    result = send_fcm(access_token, data)
    if not result["ok"]:
        raise HTTPException(status_code=result["status"], detail=result["response"])
    return {"status": result["status"], "response": result["response"]}


@app.post("/supabase-webhook")
def supabase_webhook(
    payload: Dict[str, Any],
    x_webhook_secret: Optional[str] = Header(default=None),
):
    if WEBHOOK_SECRET and x_webhook_secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    if payload.get("type") != "INSERT" or payload.get("table") != "messages":
        return {"skipped": "not a messages INSERT"}

    record = payload.get("record") or {}
    chat_id = str(record.get("chat_id") or "")
    sender_id = str(record.get("sender_id") or "")
    receiver_id = str(record.get("receiver_id") or "")
    sender_name = str(record.get("sender_name") or "Aera")
    raw_msg = str(record.get("msg") or "")
    msg_type = str(record.get("type") or "message")

    if not chat_id or not sender_id:
        return {"skipped": "missing chat_id or sender_id"}

    if receiver_id in ("Aurex AI", "chatbot") or sender_id == receiver_id:
        return {"skipped": "chatbot or self message"}

    preview_body, image_url = parse_message_preview(raw_msg, msg_type)
    access_token = get_access_token()

    is_group = (not receiver_id) and ("@" not in chat_id)

    if is_group:
        grp_rows = supabase_get(
            "user_contacts",
            {"select": "name,profile_pic", "chat_id": f"eq.{chat_id}", "limit": "1"},
        )
        grp_name = (grp_rows[0].get("name") if grp_rows else None) or "Group"
        grp_pic = (grp_rows[0].get("profile_pic") if grp_rows else None) or ""
        res = send_fcm(
            access_token,
            PushData(
                topic=chat_id,
                title=grp_name,
                body=preview_body,
                send_id=chat_id,
                chat_id=chat_id,
                sender_id=sender_id,
                sender_name=sender_name,
                sender_pic=grp_pic,
                image_url=image_url,
            ),
        )
        return {"mode": "group", "result": res}

    # 1-to-1 direct message: fetch sender avatar + all receiver device tokens
    sender_rows = supabase_get(
        "users",
        {"select": "profile_pic", "user_id": f"eq.{sender_id}", "limit": "1"},
    )
    sender_pic = (sender_rows[0].get("profile_pic") if sender_rows else None) or ""

    tokens: Set[str] = set()
    device_rows = supabase_get(
        "user_fcm_tokens",
        {"select": "fcm_token", "user_id": f"eq.{receiver_id}"},
    )
    for row in device_rows:
        t = str(row.get("fcm_token") or "").strip()
        if t:
            tokens.add(t)

    user_rows = supabase_get(
        "users",
        {"select": "fcm_token", "user_id": f"eq.{receiver_id}", "limit": "1"},
    )
    if user_rows:
        fallback = str(user_rows[0].get("fcm_token") or "").strip()
        if fallback:
            tokens.add(fallback)

    if not tokens:
        return {"skipped": "no receiver tokens"}

    results = [
        send_fcm(
            access_token,
            PushData(
                token=tok,
                title=sender_name,
                body=preview_body,
                send_id=sender_id,
                chat_id=chat_id,
                sender_id=sender_id,
                sender_name=sender_name,
                sender_pic=sender_pic,
                image_url=image_url,
            ),
        )
        for tok in tokens
    ]
    return {"mode": "direct", "sent_count": len(results), "results": results}
