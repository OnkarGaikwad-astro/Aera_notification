import json
import os
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.oauth2 import service_account
from google.auth.transport.requests import Request
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://aera-web-eight.vercel.app",
        "http://localhost",
        "*",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID", "galexi-eebbe")
FIREBASE_SERVICE_ACCOUNT = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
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


def get_access_token() -> str:
    if not FIREBASE_SERVICE_ACCOUNT:
        raise RuntimeError(
            "Missing FIREBASE_SERVICE_ACCOUNT environment variable"
        )

    try:
        service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "FIREBASE_SERVICE_ACCOUNT must contain valid service-account JSON"
        ) from exc

    credentials = service_account.Credentials.from_service_account_info(
        service_account_info,
        scopes=[FCM_SCOPE],
    )
    credentials.refresh(Request())
    return credentials.token


@app.get("/")
def home():
    return {"status": "running"}


@app.get("/check")
def check():
    return {
        "project_id_configured": bool(PROJECT_ID),
        "service_account_configured": bool(FIREBASE_SERVICE_ACCOUNT),
    }


@app.post("/send")
def send_notification(data: PushData):
    if not PROJECT_ID:
        raise HTTPException(
            status_code=500,
            detail="Missing FIREBASE_PROJECT_ID environment variable",
        )

    if not data.token and not data.topic:
        raise HTTPException(
            status_code=400,
            detail="Either 'token' or 'topic' must be provided",
        )

    try:
        access_token = get_access_token()
    except Exception as exc:
        print(f"Could not obtain Firebase access token: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Firebase authentication is not configured correctly",
        ) from exc

    url = (
        f"https://fcm.googleapis.com/v1/projects/"
        f"{PROJECT_ID}/messages:send"
    )

    fcm_data = {
        "title": data.title,
        "body": data.body,
        "subtitle": data.subtitle or "",
        "send_id": data.send_id or "",
        "chat_id": data.chat_id or "",
        "sender_id": data.sender_id or "",
    }

    notification_body = (
        f"{data.subtitle}\n{data.body}" if data.subtitle else data.body
    )

    fcm_message: dict = {
        "notification": {
            "title": data.title,
            "body": notification_body,
        },
        "data": fcm_data,
        "android": {
            "priority": "HIGH",
            "notification": {
                "channel_id": "high_importance_channel",
                "visibility": "PUBLIC",
                "default_sound": True,
            },
        },
    }

    if data.topic:
        fcm_message["topic"] = data.topic
    else:
        fcm_message["token"] = data.token

    payload = {"message": fcm_message}

    try:
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=15,
        )
    except requests.RequestException as exc:
        print(f"FCM request failed: {exc}")
        raise HTTPException(
            status_code=502,
            detail="Could not reach Firebase Cloud Messaging",
        ) from exc

    try:
        response_body = response.json()
    except ValueError:
        response_body = {"message": response.text}

    if not response.ok:
        raise HTTPException(
            status_code=response.status_code,
            detail=response_body,
        )

    return {"status": response.status_code, "response": response_body}
