import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
import time
from typing import Any, Dict, List, Optional, Set

import requests
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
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

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

GEMINI_API_KEYS = [
    k.strip()
    for k in os.environ.get(
        "GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", "")
    ).split(",")
    if k.strip()
]

AUREX_AVATAR_URL = (
    "https://qbppenfcbrszswmfmiop.supabase.co/storage/v1/object/public/images/uploads/ai.png"
)

AUREX_SYSTEM_DIRECTIVE = (
    "Imagine you are an AI built by Astro named Aurex, running in a messaging app named Aera. "
    "Do not always mention all info about yourself; answer what was asked in a friendly, concise tone."
)

# Shared HTTP session for TCP/TLS keep-alive across warm invocations
_http = requests.Session()
_cached_credentials: Optional[service_account.Credentials] = None
_cached_access_token: Optional[str] = None
_cached_token_expiry: float = 0.0
_cached_gemini_keys: Optional[List[str]] = None
_cached_gemini_keys_at: float = 0.0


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
    extra_data: Optional[Dict[str, Any]] = None


class AurexRequest(BaseModel):
    prompt: str = ""
    chat_id: Optional[str] = None
    sender_id: str = ""
    receiver_id: str = ""
    is_group: bool = False
    is_chatbot: bool = False
    members: List[str] = []
    use_context_search: bool = True
    replied_message: str = ""
    replied_sender: str = ""
    context_snippet: str = ""
    image_urls: List[str] = []
    inline_images: List[Dict[str, str]] = []
    save_to_supabase: bool = False


class SearchRequest(BaseModel):
    chat_id: str
    query: str
    limit: int = 12


def get_access_token() -> str:
    global _cached_credentials, _cached_access_token, _cached_token_expiry

    now = time.time()
    if _cached_access_token and now < (_cached_token_expiry - 120):
        return _cached_access_token

    if not FIREBASE_SERVICE_ACCOUNT:
        raise RuntimeError("Missing FIREBASE_SERVICE_ACCOUNT environment variable")

    if _cached_credentials is None:
        service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT)
        _cached_credentials = service_account.Credentials.from_service_account_info(
            service_account_info,
            scopes=[FCM_SCOPE],
        )

    _cached_credentials.refresh(Request())
    _cached_access_token = _cached_credentials.token
    if _cached_credentials.expiry is not None:
        _cached_token_expiry = _cached_credentials.expiry.replace(
            tzinfo=timezone.utc
        ).timestamp()
    else:
        _cached_token_expiry = now + 3000
    return _cached_access_token


def supabase_headers() -> Dict[str, str]:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }


def supabase_get(path: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return []
    res = _http.get(
        f"{SUPABASE_URL}/rest/v1/{path}",
        headers=supabase_headers(),
        params=params,
        timeout=6,
    )
    if res.ok:
        data = res.json()
        return data if isinstance(data, list) else []
    return []


def supabase_post(path: str, payload: Dict[str, Any]) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return False
    res = _http.post(
        f"{SUPABASE_URL}/rest/v1/{path}",
        headers={**supabase_headers(), "Prefer": "return=minimal"},
        json=payload,
        timeout=8,
    )
    if not res.ok:
        print(f"[SUPABASE POST] {path} status={res.status_code} body={res.text[:200]}")
    return res.ok


def supabase_patch(path: str, params: Dict[str, str], payload: Dict[str, Any]) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return False
    res = _http.patch(
        f"{SUPABASE_URL}/rest/v1/{path}",
        headers={**supabase_headers(), "Prefer": "return=minimal"},
        params=params,
        json=payload,
        timeout=8,
    )
    if not res.ok:
        print(f"[SUPABASE PATCH] {path} status={res.status_code} body={res.text[:200]}")
    return res.ok


def supabase_delete(path: str, params: Dict[str, str]) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return False
    try:
        res = _http.delete(
            f"{SUPABASE_URL}/rest/v1/{path}",
            headers=supabase_headers(),
            params=params,
            timeout=5,
        )
        return res.ok
    except Exception:
        return False


def get_gemini_keys() -> List[str]:
    global _cached_gemini_keys, _cached_gemini_keys_at
    if GEMINI_API_KEYS:
        return GEMINI_API_KEYS
    now = time.time()
    if _cached_gemini_keys and now - _cached_gemini_keys_at < 300:
        return _cached_gemini_keys
    rows = supabase_get("aurex_api", {"select": "keys", "limit": "1"})
    if rows and isinstance(rows[0].get("keys"), list):
        _cached_gemini_keys = [str(k).strip() for k in rows[0]["keys"] if str(k).strip()]
        _cached_gemini_keys_at = now
        return _cached_gemini_keys
    return []


def embed_text(text: str) -> Optional[List[float]]:
    clean = (text or "").strip()
    if not clean or not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        return None
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}"
        "/ai/run/@cf/baai/bge-base-en-v1.5"
    )
    try:
        r = _http.post(
            url,
            headers={
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"text": [clean]},
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json().get("result", {}).get("data", [])
            if data and isinstance(data[0], list) and len(data[0]) == 768:
                return data[0]
        print(f"[CF EMBED] status={r.status_code} body={r.text[:200]}")
    except Exception as exc:
        print(f"[CF EMBED] err={exc}")
    return None


def save_embedding_background(convo_id: Any, sender_name: str, preview_body: str) -> None:
    if not convo_id or not preview_body or preview_body in ("Sent a photo", "Disappearing message"):
        return
    vec = embed_text(f"{sender_name}: {preview_body}")
    if vec:
        supabase_patch(
            "messages",
            {"conversation_id": f"eq.{convo_id}"},
            {"embedding": "[" + ",".join(str(x) for x in vec) + "]"},
        )


def match_similar_messages(
    chat_id: str, query: str, limit: int = 8
) -> List[Dict[str, Any]]:
    vec = embed_text(query)
    if not vec or not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return []
    try:
        res = _http.post(
            f"{SUPABASE_URL}/rest/v1/rpc/match_messages",
            headers=supabase_headers(),
            json={
                "query_embedding": "[" + ",".join(str(x) for x in vec) + "]",
                "match_chat_id": chat_id,
                "match_count": limit,
            },
            timeout=10,
        )
        if res.ok and isinstance(res.json(), list):
            return res.json()
    except Exception:
        pass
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
    if data.extra_data:
        fcm_data.update({str(k): str(v) for k, v in data.extra_data.items()})

    fcm_message: Dict[str, Any] = {
        "data": fcm_data,
        "android": {"priority": "HIGH"},
    }
    if data.topic:
        fcm_message["topic"] = data.topic
    else:
        fcm_message["token"] = data.token

    res = _http.post(
        url,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={"message": fcm_message},
        timeout=10,
    )
    try:
        body = res.json()
    except ValueError:
        body = {"message": res.text}
    return {"ok": res.ok, "status": res.status_code, "response": body}


def parse_message_preview(raw_msg: str, msg_type: str) -> tuple[str, Optional[str]]:
    raw = (raw_msg or "").strip()

    # Handle Vanish Mode / disappearing messages
    if raw.startswith('{"_v":1,'):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("_v") == 1:
                body = str(obj.get("body") or "").strip()
                return (f"⏱ {body}" if body else "Disappearing message", None)
        except Exception:
            return ("Disappearing message", None)

    if msg_type == "reply":
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "body" in obj:
                q_sender = str(obj.get("sender") or "").strip()
                reply_txt = str(obj.get("body") or "Replied to a message")
                prefix = f"↩ Replied to {q_sender}: " if q_sender else "↩ "
                return (f"{prefix}{reply_txt}", None)
        except Exception:
            pass
        if "rpy" in raw:
            parts = raw.split("rpy")
            if len(parts) >= 3:
                return (f"↩ {parts[2].strip() or 'Replied to a message'}", None)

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
        "gemini_configured": bool(get_gemini_keys()),
        "cloudflare_configured": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
    }


@app.post("/search")
def semantic_search(data: SearchRequest):
    results = match_similar_messages(data.chat_id, data.query, data.limit)
    return {"results": results}


@app.post("/aurex")
def generate_aurex_reply(data: AurexRequest):
    keys = get_gemini_keys()
    if not keys:
        raise HTTPException(status_code=500, detail="No Gemini API keys configured")

    parts: List[Dict[str, Any]] = []

    for img in data.inline_images:
        raw_b64 = (img.get("data") or "").strip()
        mime_type = (img.get("mime_type") or "image/jpeg").strip()
        if raw_b64:
            parts.append({"inline_data": {"mime_type": mime_type, "data": raw_b64}})

    for url in data.image_urls:
        if not url.startswith("http"):
            continue
        try:
            r = _http.get(url, timeout=10)
            if r.ok and r.content:
                lower = url.lower()
                mime = (
                    "image/png"
                    if lower.endswith(".png")
                    else "image/webp"
                    if lower.endswith(".webp")
                    else "image/gif"
                    if lower.endswith(".gif")
                    else "image/jpeg"
                )
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime,
                            "data": base64.b64encode(r.content).decode("utf-8"),
                        }
                    }
                )
        except Exception:
            pass

    prompt_text = data.prompt.strip()
    if not prompt_text and parts:
        prompt_text = "Analyze or describe the attached image(s) and help the user."

    replied_block = ""
    if data.replied_message.strip():
        who = data.replied_sender.strip() or "a previous message"
        replied_block = (
            f'\nThe user is replying directly to {who}\'s message: '
            f'"{data.replied_message.strip()}". Answer based on it.'
        )

    vector_block = ""
    if data.use_context_search and data.chat_id and prompt_text:
        matches = match_similar_messages(data.chat_id, prompt_text, 6)
        if matches:
            lines = [
                f"- {m.get('sender_name', 'User')}: {parse_message_preview(str(m.get('msg') or ''), str(m.get('type') or 'message'))[0]}"
                for m in matches
            ]
            vector_block = "\nRelevant past messages from this chat:\n" + "\n".join(
                lines
            )
    elif data.context_snippet.strip():
        vector_block = f"\nConversation context: {data.context_snippet}"

    parts.append(
        {"text": f"{prompt_text}{replied_block}{vector_block}\n\n{AUREX_SYSTEM_DIRECTIVE}"}
    )

    for api_key in keys:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        try:
            res = _http.post(
                url,
                json={"contents": [{"role": "user", "parts": parts}]},
                timeout=30,
            )
            if res.status_code == 200:
                body = res.json()
                text = (
                    body.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if text:
                    saved = False
                    if data.save_to_supabase and data.chat_id:
                        now_iso = datetime.now(timezone.utc).isoformat()
                        if data.is_chatbot:
                            row = {
                                "chat_id": data.chat_id,
                                "sender_id": "chatbot",
                                "receiver_id": data.sender_id or data.receiver_id,
                                "sender_name": "Aurex AI",
                                "type": "message",
                                "msg": text,
                                "msg_seen": json.dumps({}),
                            }
                        elif data.is_group:
                            row = {
                                "chat_id": data.chat_id,
                                "sender_id": "Aurex AI",
                                "receiver_id": "",
                                "sender_name": "Aurex AI",
                                "sender_prof_pic": AUREX_AVATAR_URL,
                                "type": "message",
                                "members": data.members,
                                "msg": text,
                                "msg_seen": {},
                            }
                        else:
                            row = {
                                "chat_id": data.chat_id,
                                "sender_id": "Aurex AI",
                                "receiver_id": data.receiver_id,
                                "sender_name": "Aurex AI",
                                "type": "message",
                                "members": data.members,
                                "msg": text,
                                "msg_seen": json.dumps({}),
                            }
                        saved = supabase_post("messages", row)
                        if saved and not data.is_chatbot:
                            supabase_patch(
                                "user_contacts",
                                {"chat_id": f"eq.{data.chat_id}"},
                                {
                                    "last_msg": text[:120],
                                    "last_msg_time": now_iso,
                                },
                            )
                    return {"reply": text, "saved": saved}
            if res.status_code in (401, 403, 429):
                continue
            break
        except Exception:
            continue

    raise HTTPException(status_code=502, detail="Gemini generation failed")


@app.post("/send")
def send_notification(data: PushData):
    if not data.token and not data.topic:
        raise HTTPException(
            status_code=400, detail="Either 'token' or 'topic' is required"
        )
    access_token = get_access_token()
    result = send_fcm(access_token, data)
    if not result["ok"]:
        raise HTTPException(status_code=result["status"], detail=result["response"])
    return {"status": result["status"], "response": result["response"]}


@app.post("/supabase-webhook")
def supabase_webhook(
    payload: Dict[str, Any],
    background_tasks: BackgroundTasks,
    x_webhook_secret: Optional[str] = Header(default=None),
):
    if WEBHOOK_SECRET and x_webhook_secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    if payload.get("type") != "INSERT" or payload.get("table") != "messages":
        return {"skipped": "not a messages INSERT"}

    record = payload.get("record") or {}
    convo_id = record.get("conversation_id")
    chat_id = str(record.get("chat_id") or "")
    sender_id = str(record.get("sender_id") or "")
    receiver_id = str(record.get("receiver_id") or "")
    sender_name = str(record.get("sender_name") or "Aera")
    raw_msg = str(record.get("msg") or "")
    msg_type = str(record.get("type") or "message")

    if not chat_id or not sender_id:
        return {"skipped": "missing chat_id or sender_id"}

    preview_body, image_url = parse_message_preview(raw_msg, msg_type)

    # Queue embedding generation AFTER response/FCM so notifications are instant
    if convo_id and not raw_msg.strip().startswith('{"_v":1,'):
        background_tasks.add_task(
            save_embedding_background, convo_id, sender_name, preview_body
        )

    if receiver_id in ("Aurex AI", "chatbot") or sender_id == receiver_id:
        return {"skipped": "chatbot or self message"}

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

    # Fetch sender avatar and receiver device tokens in parallel
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_sender = pool.submit(
            supabase_get,
            "users",
            {"select": "profile_pic", "user_id": f"eq.{sender_id}", "limit": "1"},
        )
        f_devices = pool.submit(
            supabase_get,
            "user_fcm_tokens",
            {"select": "fcm_token", "user_id": f"eq.{receiver_id}"},
        )
        f_fallback = pool.submit(
            supabase_get,
            "users",
            {"select": "fcm_token", "user_id": f"eq.{receiver_id}", "limit": "1"},
        )
        sender_rows = f_sender.result()
        device_rows = f_devices.result()
        user_rows = f_fallback.result()

    sender_pic = (sender_rows[0].get("profile_pic") if sender_rows else None) or ""

    tokens: Set[str] = set()
    for row in device_rows:
        t = str(row.get("fcm_token") or "").strip()
        if t:
            tokens.add(t)
    if user_rows:
        fallback = str(user_rows[0].get("fcm_token") or "").strip()
        if fallback:
            tokens.add(fallback)

    if not tokens:
        return {"skipped": "no receiver tokens"}

    def _send_one(tok: str) -> Dict[str, Any]:
        r = send_fcm(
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
        if r.get("status") == 404:
            supabase_delete(
                "user_fcm_tokens",
                {"user_id": f"eq.{receiver_id}", "fcm_token": f"eq.{tok}"},
            )
        return r

    with ThreadPoolExecutor(max_workers=min(8, len(tokens))) as pool:
        results = list(pool.map(_send_one, tokens))

    return {
        "mode": "direct",
        "sent_count": len(results),
        "results": results,
    }
