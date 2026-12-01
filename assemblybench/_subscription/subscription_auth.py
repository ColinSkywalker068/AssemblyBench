"""Dedicated official Sign in with ChatGPT registration; never reads lab/Codex keys."""
import base64
from contextlib import contextmanager
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import stat
import tempfile
import time
from urllib.parse import parse_qs, urlencode, urlparse
import urllib.error
import urllib.request
import uuid

AUTH = 'https://auth.openai.com'
RESOURCE = 'https://api.openai.com/v1'
SCOPES = 'openid profile email offline_access resource.invoke chatgpt.tokens.use.direct'
DEFAULT_PROFILE = (
    Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config').expanduser()
    / 'assemblybench' / 'subscription' / 'profile.json'
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def private_directory(path):
    path = Path(path).absolute()
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink():
            raise ValueError('Credential directory cannot contain symlinks')
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Credential directory requires owner-only permissions (0700)')
    return path


def read_private(path):
    path = Path(path).absolute()
    private_directory(path.parent)
    if path.is_symlink():
        raise ValueError('Credential file cannot be a symlink')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Credential file requires owner-only permissions (0600) and a regular file')
        return json.load(stream)


def save_private(path, value):
    path = Path(path).absolute()
    private_directory(path.parent)
    if path.is_symlink():
        raise ValueError('Credential file cannot be a symlink')
    if path.exists():
        read_private(path)
    fd, name = tempfile.mkstemp(prefix='.credential-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def profile_lock(path):
    path = Path(path).absolute()
    private_directory(path.parent)
    fd = os.open(str(path) + '.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Unsafe credential lock permissions')
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def validate_profile(value):
    if not isinstance(value, dict):
        raise ValueError('Invalid subscription profile')
    for key in ('client_id', 'subject', 'access_token', 'refresh_token'):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError('Incomplete subscription authorization; run login')
    if (value['client_id'] == 'dynamic_agent_client' or value['access_token'].startswith('sk-')
            or value.get('issuer') != AUTH or value.get('token_type', '').lower() != 'bearer'):
        raise ValueError('Expected dedicated ChatGPT OAuth credentials, never an API key')
    scopes = value.get('scopes')
    if not isinstance(scopes, list) or not {'chatgpt.tokens.use.direct', 'resource.invoke'} <= set(scopes):
        raise ValueError('ChatGPT plan usage permission is missing; run login and grant access')
    expiry = value.get('expires_at')
    if type(expiry) not in (int, float) or not math.isfinite(expiry):
        raise ValueError('Invalid subscription token expiry')
    return value


def load_profile(path):
    return validate_profile(read_private(path))


def host_id(directory):
    path = Path(directory) / 'host.json'
    with profile_lock(path):
        if path.exists():
            value = read_private(path)['ext_agent_host_id']
            if not isinstance(value, str) or not value.startswith('urn:uuid:'):
                raise ValueError('Invalid saved host ID')
            return value
        value = 'urn:uuid:' + str(uuid.uuid4())
        save_private(path, {'ext_agent_host_id': value})
        return value


def open_official(request, timeout=30):
    # Disable inherited HTTP proxies: never send OAuth credentials through a lab proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(request, timeout=timeout)


def token_request(fields):
    request = urllib.request.Request(AUTH + '/api/accounts/oauth/token',
        data=urlencode(fields).encode(), headers={'Content-Type':'application/x-www-form-urlencoded'}, method='POST')
    try:
        with open_official(request) as reply:
            result = json.load(reply)
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        raise RuntimeError(f'OAuth token exchange failed: HTTP {status}; credentials retained, no inference sent') from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError('OAuth connection failed; credentials retained, retry later') from None
    if not isinstance(result, dict):
        raise ValueError('Invalid OAuth token response')
    return result


def verify_identity(token, client_id, nonce, key=None):
    import jwt
    if key is None:
        with open_official(AUTH + '/.well-known/openid-configuration') as reply:
            discovery = json.load(reply)
        jwks = discovery.get('jwks_uri', '')
        if discovery.get('issuer') != AUTH or not jwks.startswith(AUTH + '/'):
            raise ValueError('Unexpected OpenAI identity provider metadata')
        with open_official(jwks) as reply:
            keys = json.load(reply)
        header = jwt.get_unverified_header(token)
        matches = [item for item in keys['keys'] if item.get('kid') == header.get('kid')]
        if len(matches) != 1:
            raise ValueError('Unknown identity signing key')
        key = jwt.PyJWK.from_dict(matches[0]).key
    claims = jwt.decode(token, key, algorithms=['RS256'], audience=client_id, issuer=AUTH,
                        options={'require':['exp','iss','aud','sub','nonce']})
    if not isinstance(claims['sub'], str) or not claims['sub'] or not secrets.compare_digest(claims['nonce'], nonce):
        raise ValueError('Identity nonce mismatch')
    return claims


def access_token(path):
    with profile_lock(path):
        value = load_profile(path)
        if value['expires_at'] > time.time() + 90:
            return value['access_token']
        tokens = token_request(dict(grant_type='refresh_token', client_id=value['client_id'],
                                    refresh_token=value['refresh_token'], resource=RESOURCE))
        if not isinstance(tokens.get('access_token'), str) or not tokens['access_token']:
            raise ValueError('OAuth refresh did not return an access token; saved credentials unchanged')
        scopes = tokens.get('scope')
        updated = {**value, **{k:tokens[k] for k in ('access_token','refresh_token','id_token','token_type') if k in tokens},
                   'expires_at':time.time() + float(tokens.get('expires_in', 0))}
        if scopes is not None:
            updated['scopes'] = scopes.split()
        validate_profile(updated)
        if updated['expires_at'] <= time.time():
            raise ValueError('OAuth refresh did not return a usable expiry')
        save_private(path, updated)
        return updated['access_token']


def login(path, port=14565, timeout=600):
    """Browser OAuth via a loopback callback; authorize only this named application."""
    path = Path(path)
    host = host_id(path.parent)
    with profile_lock(path):
        old = read_private(path) if path.exists() else {}
        client = old.get('client_id', 'dynamic_agent_client')
        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        callback = f'http://127.0.0.1:{port}/auth/callback'
        result = {}

        class Callback(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # Callback URLs contain authorization codes.

            def do_GET(self):
                parsed = urlparse(self.path)
                values = parse_qs(parsed.query)
                valid = parsed.path == '/auth/callback' and values.get('state') == [state]
                if valid:
                    result.update(values)
                self.send_response(200 if valid else 400)
                self.send_header('Content-Type', 'text/plain')
                self.end_headers()
                self.wfile.write(b'Return to the RAX terminal.' if valid else b'Invalid callback.')

        # Bind before displaying the link, so an occupied port fails before sign-in.
        with HTTPServer(('127.0.0.1', port), Callback) as server:
            params = dict(client_id=client, ext_agent_host_id=host, response_type='code',
                redirect_uri=callback, scope=SCOPES, resource=RESOURCE, state=state, nonce=nonce,
                code_challenge_method='S256', code_challenge=base64.urlsafe_b64encode(
                    hashlib.sha256(verifier.encode()).digest()).decode().rstrip('='))
            if client == 'dynamic_agent_client':
                params['agent_name_hint'] = 'RAX Assembly Research'
            print('Continue with ChatGPT. Select your PERSONAL account/workspace and grant plan usage.', flush=True)
            print('For a remote workstation, first forward this port over SSH from your browser machine.', flush=True)
            print(AUTH + '/api/accounts/authorize?' + urlencode(params), flush=True)
            server.timeout = 1
            deadline = time.monotonic() + timeout
            while not result and time.monotonic() < deadline:
                server.handle_request()
        if not result:
            raise TimeoutError('ChatGPT login timed out; no model request sent')
        if result.get('error'):
            raise ValueError('ChatGPT authorization was declined; no model request sent')
        supplied_client = result.get('client_id', [client])[0]
        if supplied_client == 'dynamic_agent_client' or (client != 'dynamic_agent_client' and supplied_client != client):
            raise ValueError('Missing or mismatched issued OAuth client ID')
        code = result.get('code', [])
        if len(code) != 1:
            raise ValueError('Missing authorization code')
        # Retain an issued registration even if the one-use code exchange fails.
        save_private(path, {**old, 'client_id':supplied_client, 'ext_agent_host_id':host})
        tokens = token_request(dict(grant_type='authorization_code', client_id=supplied_client,
            code=code[0], code_verifier=verifier, redirect_uri=callback, resource=RESOURCE))
        claims = verify_identity(tokens['id_token'], supplied_client, nonce)
        if old.get('subject') and old['subject'] != claims['sub']:
            raise ValueError('Reauthorization changed account identity; use a separate profile')
        value = dict(client_id=supplied_client, ext_agent_host_id=host,
            issuer=AUTH, subject=claims['sub'], email=claims.get('email',''),
            **{k:tokens[k] for k in ('access_token','refresh_token','id_token','token_type')},
            scopes=tokens.get('scope','').split(), expires_at=time.time()+float(tokens.get('expires_in',0)))
        validate_profile(value)
        save_private(path, value)
        print('Personal ChatGPT authorization saved. No inference has been sent.', flush=True)
        return value
