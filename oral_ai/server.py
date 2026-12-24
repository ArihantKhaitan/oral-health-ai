"""Web server: one page, one endpoint that checks a photo, one that builds the report."""
import base64
import io
import json
import logging
from functools import lru_cache
from pathlib import Path

from PIL import Image
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

from . import __version__
from .chart import dental_chart
from .content import DISEASE_DATABASE, TRANSLATIONS
from .model import NOT_A_MOUTH, OralModel, load_photo, photo_issues
from .report import build_report

WEB = Path(__file__).resolve().parent.parent / 'web'
MAX_BYTES = 15 * 1024 * 1024
RISKS = ('risk_tobacco', 'risk_paan', 'risk_smoke', 'risk_alcohol')
WARNINGS = ('warn_sore', 'warn_patch', 'warn_lump', 'warn_bleed', 'warn_open', 'warn_swallow')
SECURITY = {
    'Content-Security-Policy': "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                               "frame-ancestors 'self' https://huggingface.co https://*.hf.space",
    'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer'}
Image.MAX_IMAGE_PIXELS = 80_000_000
log = logging.getLogger('oral_health_ai')
templates = Jinja2Templates(directory=WEB)


class PhotoError(Exception):
    """Carries the text key and HTTP status shown to the person."""
    def __init__(self, key, status):
        self.key, self.status = key, status


@lru_cache(maxsize=1)
def get_model():
    return OralModel()


async def read_photo(form):
    upload = form.get('photo')
    data = await upload.read(MAX_BYTES + 1) if hasattr(upload, 'read') else b''
    if len(data) > MAX_BYTES:
        raise PhotoError('too_large', 413)
    try:
        return await run_in_threadpool(load_photo, io.BytesIO(data))
    except Exception as error:
        raise PhotoError('bad_image', 422) from error


def data_uri(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, 'JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


async def home(request):
    try:
        info = get_model().info
    except Exception:
        log.exception('Could not load the model')
        info = {'metrics': None, 'classes': []}
    lang = 'hi' if request.query_params.get('lang') == 'hi' else 'en'
    groups = {level: [k for k, v in DISEASE_DATABASE.items() if k != 'Normal_Mouth' and v['en']['risk_level'] == level] for level in ('high', 'medium', 'low')}
    page = {'text': TRANSLATIONS, 'conditions': DISEASE_DATABASE, 'metrics': info['metrics']}
    return templates.TemplateResponse(request, 'index.html', {
        't': TRANSLATIONS[lang], 'lang': lang, 'conditions': DISEASE_DATABASE, 'groups': groups, 'metrics': info['metrics'], 'risks': RISKS,
        'warnings': WARNINGS, 'chart': dental_chart(), 'version': __version__, 'healthy': 'Normal_Mouth',
        'page_data': json.dumps(page, ensure_ascii=False).replace('<', '\\u003c')}, headers=SECURITY)


async def check(request):
    async with request.form(max_files=1, max_fields=20) as form:
        photo = await read_photo(form)
    model = get_model()
    result = await run_in_threadpool(model.predict, photo)
    return JSONResponse({
        'status': result.status, 'top': result.top, 'confidence': round(result.confidence, 1), 'scores': [[k, round(v, 1)] for k, v in result.scores.items()],
        'suspicious': round(result.suspicious, 1), 'flagged': result.flagged, 'alert_level': model.info['alert_level'] * 100,
        'issues': photo_issues(photo) if result.top != NOT_A_MOUTH else [], 'heatmap': None if result.heatmap is None else data_uri(result.heatmap)},
        headers={'Cache-Control': 'no-store'})


async def report(request):
    async with request.form(max_files=1, max_fields=20) as form:
        photo = await read_photo(form)
        ticked = set(form.getlist('answer'))
        lang = 'hi' if form.get('lang') == 'hi' else 'en'
        when = str(form.get('when') or '')[:40]
    model = get_model()
    result = await run_in_threadpool(model.predict, photo)
    page = build_report(result, photo, lang, [k for k in RISKS if k in ticked], [k for k in WARNINGS if k in ticked], model.info['alert_level'], when)
    return Response(page, media_type='text/html', headers={'Cache-Control': 'no-store', 'Content-Disposition': 'attachment; filename="mouth-photo-check.html"'})


async def health(request):
    return PlainTextResponse('ok')


async def photo_error(request, error):
    return JSONResponse({'error': error.key}, status_code=error.status)


async def server_error(request, error):
    log.exception('Request failed', exc_info=error)
    return JSONResponse({'error': 'analysis_failed'}, status_code=500)


app = Starlette(
    routes=[Route('/', home), Route('/health', health), Route('/api/check', check, methods=['POST']),
            Route('/api/report', report, methods=['POST']), Mount('/static', StaticFiles(directory=WEB / 'static'))],
    middleware=[Middleware(GZipMiddleware, minimum_size=1000)],
    exception_handlers={PhotoError: photo_error, Exception: server_error})
