"""Official subscription Responses adapter for the unchanged native research loop."""
from copy import deepcopy
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from . import subscription_auth as auth

MODEL = 'gpt-6-astra'
USAGE_URL = 'https://chatgpt.com/settings/usage'
ALLOWED = {'model','input','instructions','tools','tool_choice','parallel_tool_calls',
           'store','stream','reasoning','text','include','max_output_tokens'}


class SubscriptionError(RuntimeError):
    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


def subscription_request(request, *, accept_no_output_cap=False):
    if set(request) - ALLOWED:
        raise ValueError('Unsupported subscription request fields: ' + ', '.join(sorted(set(request)-ALLOWED)))
    if request.get('model') != MODEL or not isinstance(request.get('input'), list):
        raise ValueError('Subscription experiments require gpt-6-astra and full input history')
    if 'max_output_tokens' in request and not accept_no_output_cap:
        raise ValueError('Subscription route cannot enforce the output token cap; explicit acknowledgment required')
    value = deepcopy(request)
    value.pop('max_output_tokens', None)
    for item in value['input']:
        if item.get('role') == 'system':
            raise ValueError('Use instructions/developer messages on the subscription route')
    tools = value.pop('tools', [])
    if any(tool.get('type') not in {'function','custom'} for tool in tools):
        raise ValueError('Only existing client-executed function/custom tools are supported by this adapter')
    if tools:
        value['input'].insert(0, dict(type='additional_tools', role='developer', tools=tools))
    value.update(store=False, stream=True)
    return value


def safe(value, secrets=()):
    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'\bsk-[A-Za-z0-9_.-]+', '[REDACTED]', text)
    text = re.sub(r'\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+', '[REDACTED]', text)
    return text[:4000]


def read_sse(stream):
    """Accept no partial output. Errors, missing completion and truncation stop the loop."""
    data = []
    items = {}
    total = 0
    for raw in stream:
        total += len(raw)
        if total > 32 * 1024 * 1024:
            raise SubscriptionError('Subscription response exceeded local 32 MiB stream limit')
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('data:'):
            data.append(line[5:].lstrip(' '))
        elif not line and data:
            payload = '\n'.join(data)
            data = []
            if payload == '[DONE]':
                break
            try:
                event = json.loads(payload)
            except ValueError:
                raise SubscriptionError('Malformed subscription stream') from None
            kind = event.get('type')
            if kind == 'response.output_item.done':
                index, item = event.get('output_index'), event.get('item')
                if type(index) is not int or index < 0 or not isinstance(item, dict) or index in items:
                    raise SubscriptionError('Invalid or duplicate completed output item')
                items[index] = item
            if kind in {'error','response.failed','response.incomplete'}:
                response = event.get('response') or {}
                detail = response.get('error') or event.get('error') or {}
                incomplete = response.get('incomplete_details') or {}
                code = detail.get('code') if isinstance(detail, dict) else None
                reason = incomplete.get('reason') if isinstance(incomplete, dict) else None
                # Retry only a narrowly classified incomplete generation. Never
                # retry explicit usage/policy/context limits or execute its output.
                retryable = (kind == 'response.incomplete' and not detail
                             and reason in (None, 'server_error', 'internal_error'))
                diagnostic = dict(event=kind, code=code, reason=reason,
                                  message=detail.get('message') if isinstance(detail, dict) else None,
                                  status=response.get('status'), usage=response.get('usage'))
                raise SubscriptionError('Subscription inference stopped: ' + safe(json.dumps(diagnostic))
                    + '; no partial action executed', retryable=retryable)
            if kind == 'response.completed':
                response = event.get('response')
                if not isinstance(response, dict) or response.get('status') != 'completed':
                    raise SubscriptionError('Invalid completed subscription response')
                if not response.get('output') and items:
                    if sorted(items) != list(range(len(items))):
                        raise SubscriptionError('Subscription stream has missing completed output items')
                    response = {**response, 'output':[items[index] for index in range(len(items))]}
                return response
    raise SubscriptionError('Subscription stream ended without response.completed; no action executed')


def api_call(profile_path, route, body=None, timeout=120):
    if route not in {'models','responses'} or ((route == 'responses') != (body is not None)):
        raise ValueError('Only official model discovery and Responses inference are permitted')
    token = auth.access_token(profile_path)
    request = urllib.request.Request(auth.RESOURCE + '/' + route,
        data=None if body is None else json.dumps(body, allow_nan=False).encode(),
        headers={'Authorization':'Bearer '+token, 'Content-Type':'application/json',
                 'Accept':'application/json' if body is None else 'text/event-stream'},
        method='GET' if body is None else 'POST')
    try:
        with auth.open_official(request, timeout=timeout) as reply:
            return json.load(reply) if body is None else read_sse(reply)
    except urllib.error.HTTPError as error:
        status, request_id = error.code, (error.headers or {}).get('x-request-id', '')
        try:
            diagnostic = json.loads(error.read(65536))
        except (ValueError, OSError, UnicodeError):
            diagnostic = {'detail':'Non-JSON upstream response'}
        finally:
            error.close()
        raise SubscriptionError(safe(json.dumps(dict(http_status=status, request_id=request_id,
            body=diagnostic)), (token,)) + '; no fallback; ' + USAGE_URL) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise SubscriptionError('Subscription transport failed; no retry, fallback or action executed') from None
    except Exception as error:
        # Even a malformed SSE error code or header exception must never log the
        # credential used for this request.
        raise SubscriptionError(safe(error, (token,)),
            retryable=isinstance(error, SubscriptionError) and error.retryable) from None


def require_astra(catalog):
    # The official OAuth catalog differs from the Platform API's data/id shape.
    for model in catalog.get('models', []):
        if model.get('slug') == MODEL:
            return model
    raise SubscriptionError('gpt-6-astra is absent from this subscription account catalog; no substitute selected')


class SubscriptionAgent:
    model = MODEL
    budget = None  # The lab dollar ledger/token-count endpoint is never called.

    def __init__(self, profile_path, output, timeout=120, *, accept_no_output_cap=False):
        self.profile_path = Path(profile_path)
        self.output = Path(output)
        self.timeout = timeout
        self.accept_no_output_cap = accept_no_output_cap
        if not accept_no_output_cap:
            raise ValueError('Explicit acknowledgment of the unsupported output token cap is required')
        require_astra(api_call(self.profile_path, 'models', timeout=timeout))

    def generate(self, request, label):
        wire = subscription_request(request, accept_no_output_cap=self.accept_no_output_cap)
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / f'{label}_request.json').write_text(json.dumps(wire, indent=2, allow_nan=False))
        started = time.monotonic()
        try:
            for attempt in range(2):
                try:
                    response = api_call(self.profile_path, 'responses', wire, timeout=self.timeout)
                    break
                except SubscriptionError as error:
                    (self.output / f'{label}_attempt_{attempt+1}_error.json').write_text(json.dumps(dict(
                        error_type=type(error).__name__, message=safe(error), retryable=error.retryable,
                        billing='chatgpt-subscription', fallback=False)))
                    if not error.retryable or attempt == 1:
                        raise
            if response.get('model') != self.model:
                raise SubscriptionError('Upstream did not confirm the requested gpt-6-astra model; no action executed')
        except Exception as error:
            (self.output / f'{label}_error.json').write_text(json.dumps(dict(
                error_type=type(error).__name__, message=safe(error), billing='chatgpt-subscription', fallback=False)))
            raise
        (self.output / f'{label}_response.json').write_text(json.dumps(response, indent=2))
        (self.output / f'{label}_timing.json').write_text(json.dumps(dict(
            wall_seconds=time.monotonic()-started, usage=response.get('usage'),
            billing='chatgpt-subscription', server_output_token_cap=False, fallback=False)))
        return response
