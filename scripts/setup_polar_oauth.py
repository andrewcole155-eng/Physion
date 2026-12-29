import base64
import getpass
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

print("=== PHYSION x POLAR VANTAGE M3 OAUTH2 & REGISTRATION ===")
cid = input("1. Paste your Polar Client ID and press Enter: ").strip()
csec = getpass.getpass("2. Paste your Polar Client Secret (hidden) and press Enter: ").strip()

redir = "ht" + "tp://localhost:8989/callback"
auth_base = "ht" + "tps://flow.polar.com/oauth2/authorization"
tok_url = "ht" + "tps://polarremote.com/v2/oauth2/token"
api_base = "ht" + "tps://www.polaraccesslink.com/v3"

params = urllib.parse.urlencode({
    "response_type": "code",
    "client_id": cid,
    "redirect_uri": redir,
    "scope": "accesslink.read_all",
})
print(f"\n3. Open this URL in your browser and click Authorize:\n\n   {auth_base}?{params}\n")
print("   (After authorizing, your browser redirects to localhost:8989/callback?code=... — even if the browser shows 'Unable to connect', copy that full URL or the code= value from the address bar!)")
raw_in = input("\n4. Paste the full redirected URL (or just the code) and press Enter: ").strip()

if "code=" in raw_in:
    # Strip any accidental markdown brackets if clipboard wrapped the URL
    clean_url = raw_in.strip("[]()").split("](")[-1]
    parsed_q = urllib.parse.parse_qs(urllib.parse.urlparse(clean_url).query)
    code = parsed_q["code"][0].strip()
else:
    code = raw_in.strip()

b64_basic = base64.b64encode(f"{cid}:{csec}".encode()).decode()
tok_body = urllib.parse.urlencode({
    "grant_type": "authorization_code",
    "code": code,
    "redirect_uri": redir,
}).encode()

req = urllib.request.Request(
    tok_url,
    data=tok_body,
    headers={
        "Authorization": f"Basic {b64_basic}",
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    },
    method="POST",
)

try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        tok_data = json.loads(resp.read().decode())
except urllib.error.HTTPError as he:
    err_body = he.read().decode("utf-8", errors="replace")
    raise SystemExit(f"\n[ERROR] Token exchange failed (HTTP {he.code}): {err_body}")

access_token = tok_data["access_token"]
polar_uid = str(tok_data["x_user_id"])
print(f"\n[OK] Token issued! Polar x_user_id={polar_uid} | expires_in={tok_data.get('expires_in')}s (~1 year)")

# Mandatory Step: Register user via POST /v3/users
reg_req = urllib.request.Request(
    f"{api_base}/users",
    data=json.dumps({"member-id": f"physion_{polar_uid}"}).encode(),
    headers={
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(reg_req, timeout=20) as r_resp:
        print(f"[OK] User registered with AccessLink v3 (HTTP {r_resp.status})!")
except urllib.error.HTTPError as he:
    if he.code == 409:
        print("[OK] User already registered on this AccessLink client (HTTP 409).")
    else:
        err_body = he.read().decode("utf-8", errors="replace")
        raise SystemExit(f"\n[ERROR] User registration failed (HTTP {he.code}): {err_body}")

kv = {
    "POLAR_CLIENT_ID": cid,
    "POLAR_CLIENT_SECRET": csec,
    "POLAR_ACCESS_TOKEN": access_token,
    "POLAR_USER_ID": polar_uid,
}
for env_rel in (".env", "docker/postgres/.pg_secrets.env"):
    ep = Path(env_rel)
    if ep.exists():
        lines = [ln for ln in ep.read_text("utf-8").splitlines() if not any(ln.startswith(f"{k}=") for k in kv)]
        for k, v in kv.items():
            lines.append(f"{k}={v}")
        ep.write_text("\n".join(lines) + "\n", "utf-8")
        print(f"[OK] Saved Polar credentials into {env_rel}")
