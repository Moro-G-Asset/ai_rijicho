"""共用部私物放置 通報受付モジュール

LINE Webhook で届いたイベントのうち、リッチメニュー「共用部私物放置報告」が
送信する目印テキスト「共用部私物放置」で始まる一連の本文・写真を、1件の通報
として束ねて永続ストレージへ保存する。

設計方針（2026-11-27 旦那様の指示）:
- 目印だけでは通報を作らない。本文または写真が最初に届いた時点で受付番号を
  採番し、その場で保存する（保存を30分後まで待たない）。
- 30分は「同じ通報にまとめる期限」。最後の取り込みから30分を超えた後の
  本文・写真は、その通報には追加しない。
- 受付中に別のメニュー相当の文（お問合せ／無断駐車報告／管理人 等）が届いたら、
  その文を含めずに受付を区切る。
- セッション・受付番号・処理済みIDは全てストレージに保存し、サーバーの
  スリープ・再起動をまたいでも継続・重複防止が効くようにする。
- 再送（同一 message_id / webhook_event_id）は二重登録しない。
- 目印の外で届いた通常の問い合わせは、台帳に保存しない。
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

JST = timezone(timedelta(hours=9))

MARKER_TEXT = "共用部私物放置"

# 受付を区切る文（他のリッチメニュー／キーワード応答の対象）
DEFAULT_CLOSE_TEXTS = {
    "お問合せ",
    "お問い合わせ",
    "無断駐車報告",
    "無断駐車",
    "管理人",
    "管理会社",
}

WINDOW_MINUTES = 30


def _iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=JST).isoformat()


class LocalJsonStorage:
    """テスト・ローカル用の永続ストレージ（JSONファイル）。

    本番（Render）では SheetsStorage を使う。インターフェースは同一。
    """

    def __init__(self, path: str, photo_dir: str):
        self.path = path
        self.photo_dir = photo_dir
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        os.makedirs(photo_dir, exist_ok=True)
        if not os.path.exists(path):
            self._save({"counter_date": "", "counter": 0, "sessions": {},
                        "reports": {}, "processed_ids": []})

    def _load(self) -> dict:
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def transact(self, fn: Callable[[dict], object]):
        with self._lock:
            data = self._load()
            result = fn(data)
            self._save(data)
            return result

    def save_photo(self, report_no: str, message_id: str, content: bytes) -> str:
        name = f"{report_no}_{message_id}.jpg"
        p = os.path.join(self.photo_dir, name)
        with open(p, "wb") as f:
            f.write(content)
        return p


class SheetsStorage:
    """本番用ストレージ: Google Sheets（台帳）+ Google Drive（写真）。

    必要な環境変数:
      GOOGLE_SERVICE_ACCOUNT_JSON  サービスアカウント鍵JSON（文字列）
      INTAKE_SHEET_ID              台帳スプレッドシートID
      INTAKE_PHOTO_FOLDER_ID       写真保存先DriveフォルダID

    シート構成:
      reports   : report_no をキーに1通報1行（本文・写真IDはJSONで保持）
      sessions  : source_id をキーに受付中セッション
      processed : 処理済み message_id / event_id（再送の二重登録防止）
      meta      : 受付番号カウンタ
    """

    def __init__(self):
        import httpx
        from google.auth.transport.requests import Request as GoogleRequest

        scopes = ["https://www.googleapis.com/auth/spreadsheets",
                  "https://www.googleapis.com/auth/drive"]
        if os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON"):
            from google.oauth2 import service_account
            info = json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"])
            self._creds = service_account.Credentials.from_service_account_info(info, scopes=scopes)
        else:
            # Render managed OIDC: GOOGLE_APPLICATION_CREDENTIALS が指す
            # 外部アカウント設定ファイル（Workload Identity Federation）を使う
            import google.auth
            self._creds, _ = google.auth.default(scopes=scopes)
        self._req = GoogleRequest()
        self._http = httpx
        self.sheet_id = os.environ["INTAKE_SHEET_ID"]
        self.photo_folder = os.environ["INTAKE_PHOTO_FOLDER_ID"]
        self._lock = threading.Lock()

    def _token(self) -> str:
        if not self._creds.valid:
            self._creds.refresh(self._req)
        return self._creds.token

    def _get(self, sheet: str) -> List[List[str]]:
        r = self._http.get(
            f"https://sheets.googleapis.com/v4/spreadsheets/{self.sheet_id}/values/{sheet}",
            headers={"Authorization": f"Bearer {self._token()}"}, timeout=30)
        r.raise_for_status()
        return r.json().get("values", [])

    def _put_row(self, sheet: str, row_idx_1based: int, values: List[str]) -> None:
        r = self._http.put(
            f"https://sheets.googleapis.com/v4/spreadsheets/{self.sheet_id}/values/{sheet}!A{row_idx_1based}",
            headers={"Authorization": f"Bearer {self._token()}"},
            params={"valueInputOption": "RAW"},
            json={"values": [values]}, timeout=30)
        r.raise_for_status()

    def _append(self, sheet: str, values: List[str]) -> None:
        r = self._http.post(
            f"https://sheets.googleapis.com/v4/spreadsheets/{self.sheet_id}/values/{sheet}:append",
            headers={"Authorization": f"Bearer {self._token()}"},
            params={"valueInputOption": "RAW"},
            json={"values": [values]}, timeout=30)
        r.raise_for_status()

    # -- state の読み書き（transact相当をシート単位で再構成） --
    def load_state(self) -> dict:
        state = {"counter_date": "", "counter": 0, "sessions": {}, "reports": {},
                 "processed_ids": []}
        for row in self._get("meta")[1:]:
            if row and row[0] == "counter":
                state["counter_date"], state["counter"] = row[1], int(row[2])
        for row in self._get("sessions")[1:]:
            if row:
                state["sessions"][row[0]] = json.loads(row[1])
        for row in self._get("reports")[1:]:
            if row:
                state["reports"][row[0]] = json.loads(row[1])
        state["processed_ids"] = [r[0] for r in self._get("processed")[1:] if r]
        return state

    def save_state(self, state: dict) -> None:
        # reports / sessions はキー行を更新、無ければ追加。processed は差分追加。
        rep_rows = self._get("reports")
        idx = {r[0]: i + 1 for i, r in enumerate(rep_rows) if r}
        for no, rep in state["reports"].items():
            payload = [no, json.dumps(rep, ensure_ascii=False)]
            if no in idx:
                self._put_row("reports", idx[no], payload)
            else:
                self._append("reports", payload)
        ses_rows = self._get("sessions")
        sidx = {r[0]: i + 1 for i, r in enumerate(ses_rows) if r}
        for sid, ses in state["sessions"].items():
            payload = [sid, json.dumps(ses, ensure_ascii=False)]
            if sid in sidx:
                self._put_row("sessions", sidx[sid], payload)
            else:
                self._append("sessions", payload)
        for sid in list(sidx):
            if sid not in state["sessions"]:
                self._put_row("sessions", sidx[sid], [sid, "{}"])
        old = [r[0] for r in self._get("processed")[1:] if r]
        for pid in state["processed_ids"]:
            if pid not in old:
                self._append("processed", [pid])
        meta_rows = self._get("meta")
        midx = {r[0]: i + 1 for i, r in enumerate(meta_rows) if r}
        payload = ["counter", state["counter_date"], str(state["counter"])]
        if "counter" in midx:
            self._put_row("meta", midx["counter"], payload)
        else:
            self._append("meta", payload)

    def transact(self, fn):
        with self._lock:
            state = self.load_state()
            result = fn(state)
            self.save_state(state)
            return result

    def save_photo(self, report_no: str, message_id: str, content: bytes) -> str:
        meta = {"name": f"{report_no}_{message_id}.jpg", "parents": [self.photo_folder]}
        boundary = "----intakeboundary"
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            + json.dumps(meta)
            + f"\r\n--{boundary}\r\nContent-Type: image/jpeg\r\n\r\n"
        ).encode() + content + f"\r\n--{boundary}--".encode()
        r = self._http.post(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id",
            headers={"Authorization": f"Bearer {self._token()}",
                     "Content-Type": f"multipart/related; boundary={boundary}"},
            content=body, timeout=60)
        r.raise_for_status()
        return r.json()["id"]


class GwsStorage:
    """検証用ストレージ: Google Workspace CLI（利用者の認証済みセッション）経由で
    SheetsStorage と同じシート構成へ読み書きする。検証環境専用。
    必要な環境変数: GWS_SHEET_ID, GWS_PHOTO_FOLDER_ID
    """

    CLI = "/opt/hatch/bin/hatch_gws_cli"

    def __init__(self):
        import subprocess  # noqa: F401
        self.sheet_id = os.environ["GWS_SHEET_ID"]
        self.photo_folder = os.environ["GWS_PHOTO_FOLDER_ID"]
        self._lock = threading.Lock()

    def _run(self, args: list, json_body: dict | None = None) -> dict:
        import subprocess
        cmd = [self.CLI] + args + ["--format", "json"]
        if json_body is not None:
            cmd += ["--json", json.dumps(json_body)]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            raise RuntimeError(f"gws cli failed: {out.stderr[:300]}")
        return json.loads(out.stdout)

    def _get(self, sheet: str):
        d = self._run(["sheets", "spreadsheets", "values", "get", "--params",
                       json.dumps({"spreadsheetId": self.sheet_id, "range": sheet})])
        return d.get("values", [])

    def _put_row(self, sheet: str, row_idx_1based: int, values: list) -> None:
        self._run(["sheets", "spreadsheets", "values", "update", "--params",
                   json.dumps({"spreadsheetId": self.sheet_id,
                               "range": f"{sheet}!A{row_idx_1based}",
                               "valueInputOption": "RAW"})],
                  json_body={"values": [values]})

    def _append(self, sheet: str, values: list) -> None:
        self._run(["sheets", "spreadsheets", "values", "append", "--params",
                   json.dumps({"spreadsheetId": self.sheet_id, "range": sheet,
                               "valueInputOption": "RAW"})],
                  json_body={"values": [values]})

    # 状態の読み書きは SheetsStorage と同一手順
    load_state = SheetsStorage.load_state
    save_state = SheetsStorage.save_state

    def transact(self, fn):
        with self._lock:
            state = self.load_state()
            result = fn(state)
            self.save_state(state)
            return result

    def save_photo(self, report_no: str, message_id: str, content: bytes) -> str:
        import subprocess, tempfile
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            cmd = [self.CLI, "drive", "files", "create",
                   "--json", json.dumps({"name": f"{report_no}_{message_id}.jpg",
                                         "parents": [self.photo_folder]}),
                   "--upload", path, "--upload-content-type", "image/jpeg",
                   "--format", "json"]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if out.returncode != 0:
                raise RuntimeError(f"photo upload failed: {out.stderr[:300]}")
            return json.loads(out.stdout)["id"]
        finally:
            os.unlink(path)


# ========= 案B: Render → Apps Script 転送の署名エンベロープ =========
# core（JSON文字列）に対し、ts と event_id を含めて HMAC-SHA256 で署名する。
# LINE の署名とは別の共有秘密（INTAKE_FORWARD_SECRET）を使う。

def sign_envelope(secret: str, core: str, ts_ms: int, event_id: str) -> str:
    import hashlib, hmac
    msg = f"{ts_ms}.{event_id}.{core}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def make_envelope(secret: str, core_obj: dict, event_id: str) -> dict:
    import time
    core = json.dumps(core_obj, ensure_ascii=False, separators=(",", ":"))
    ts = int(time.time() * 1000)
    return {"core": core, "ts": ts, "event_id": event_id,
            "sig": sign_envelope(secret, core, ts, event_id)}


class GasStorage:
    """案B用ストレージ: Apps Script Web アプリへ署名付きで転送し、
    保存実体（検証シート／写真フォルダ）は Apps Script 側が担う。

    必要な環境変数:
      INTAKE_GAS_URL         Apps Script Web アプリの URL
      INTAKE_FORWARD_SECRET  転送用共有秘密（LINE用とは別）
    """

    def __init__(self):
        import httpx
        self._http = httpx.Client(trust_env=False, follow_redirects=True)
        self.url = os.environ["INTAKE_GAS_URL"]
        self.secret = os.environ["INTAKE_FORWARD_SECRET"]
        self._lock = threading.Lock()
        self._seq = 0

    def _call(self, op: str, payload: dict) -> dict:
        self._seq += 1
        event_id = f"gas-{int(datetime.now(JST).timestamp()*1000)}-{self._seq}"
        env = make_envelope(self.secret, {"op": op, "payload": payload}, event_id)
        r = self._http.post(self.url, json=env, timeout=60)
        r.raise_for_status()
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"GAS error: {data.get('error')}")
        return data.get("result")

    def load_state(self) -> dict:
        return self._call("load_state", {})

    def save_state(self, state: dict) -> None:
        self._call("save_state", {"state": state})

    def transact(self, fn):
        with self._lock:
            state = self.load_state()
            result = fn(state)
            self.save_state(state)
            return result

    def save_photo(self, report_no: str, message_id: str, content: bytes) -> str:
        import base64
        return self._call("save_photo", {
            "report_no": report_no, "message_id": message_id,
            "photo_b64": base64.b64encode(content).decode("ascii")})


def make_storage() -> object:
    kind = os.getenv("INTAKE_STORAGE", "sheets")
    if kind == "gas":
        return GasStorage()
    if kind == "gws":
        return GwsStorage()
    if kind == "local":
        return LocalJsonStorage(
            os.getenv("INTAKE_LOCAL_PATH", "/tmp/intake_state.json"),
            os.getenv("INTAKE_PHOTO_DIR", "/tmp/intake_photos"))
    return SheetsStorage()


class IntakeProcessor:
    def __init__(self, storage, photo_fetcher: Callable[[str], bytes]):
        self.storage = storage
        self.photo_fetcher = photo_fetcher
        close_env = os.getenv("INTAKE_CLOSE_TEXTS", "")
        self.close_texts = set(DEFAULT_CLOSE_TEXTS)
        if close_env:
            self.close_texts |= {t.strip() for t in close_env.split(",") if t.strip()}
        self.window = timedelta(minutes=WINDOW_MINUTES)

    # 戻り値: そのイベントで起きたこと（テスト・運用ログ用）
    def handle(self, source_id: str, kind: str, text: Optional[str],
               message_id: Optional[str], event_id: Optional[str],
               timestamp_ms: int) -> str:
        dedupe_keys = [k for k in (message_id, event_id) if k]

        def _process(state: dict) -> str:
            for k in dedupe_keys:
                if k in state["processed_ids"]:
                    return "duplicate_ignored"
            for k in dedupe_keys:
                state["processed_ids"].append(k)

            now_iso = _iso(timestamp_ms)
            session = state["sessions"].get(source_id)

            def session_expired(s) -> bool:
                last = datetime.fromisoformat(s["last_event_iso"])
                return datetime.fromtimestamp(timestamp_ms / 1000, tz=JST) - last > self.window

            # 目印: 受付を開く（通報はまだ作らない）
            if kind == "text" and text == MARKER_TEXT:
                if session and session.get("report_no"):
                    # 既に通報がある状態で目印が再送されたら、前の受付を区切って新規受付へ
                    state["sessions"][source_id] = {
                        "opened_iso": now_iso, "last_event_iso": now_iso, "report_no": None}
                    return "session_reopened"
                state["sessions"][source_id] = {
                    "opened_iso": now_iso, "last_event_iso": now_iso,
                    "report_no": (session or {}).get("report_no")}
                return "session_opened"

            # 別のメニュー相当の文: その文を含めず受付を区切る
            if kind == "text" and text in self.close_texts:
                if source_id in state["sessions"]:
                    del state["sessions"][source_id]
                    return "session_closed_by_other_menu"
                return "ignored_no_session"

            # 本文・写真の取り込み
            if kind in ("text", "image"):
                if not session:
                    return "ignored_no_session"
                if session_expired(session):
                    del state["sessions"][source_id]
                    return "ignored_session_expired"
                report_no = session.get("report_no")
                if not report_no:
                    # 最初の本文・写真の時点で受付番号を採番し、即保存する
                    date_key = datetime.fromtimestamp(timestamp_ms / 1000, tz=JST).strftime("%Y%m%d")
                    if state["counter_date"] != date_key:
                        state["counter_date"] = date_key
                        state["counter"] = 0
                    state["counter"] += 1
                    report_no = f"UK-{date_key}-{state['counter']:03d}"
                    state["reports"][report_no] = {
                        "report_no": report_no,
                        "source_id": source_id,
                        "first_received_iso": now_iso,
                        "last_event_iso": now_iso,
                        "texts": [],
                        "photos": [],
                        "status": "receiving",
                    }
                    session["report_no"] = report_no
                report = state["reports"][report_no]
                if kind == "text":
                    report["texts"].append({"iso": now_iso, "text": text,
                                            "message_id": message_id})
                    outcome = "text_added"
                else:
                    # 写真はこの時点で取得し、台帳へは参照（ファイルID等）を残す
                    ref = self.photo_fetcher(report_no, message_id)
                    report["photos"].append({"iso": now_iso, "message_id": message_id,
                                             "photo_ref": ref})
                    outcome = "photo_added"
                report["last_event_iso"] = now_iso
                session["last_event_iso"] = now_iso
                state["sessions"][source_id] = session
                return outcome

            return "ignored_event_kind"

        return self.storage.transact(_process)
