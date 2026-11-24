"""Standalone QA API entry point without STT/ML imports."""
import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from counsel_assist import __version__
from counsel_assist.api.policy_qa import principal, router
from counsel_assist.pilot_auth import PilotAuthenticator
from .demo import demo_inputs, demo_server
from .models import Contract
from .reports import markdown
from .repository import MemoryRepository, build_repository
from .runner import execute_ephemeral


class DemoRun(Contract):
    scenario: Literal['good', 'bad']


def create_app(repository=None, auth=None, *, allow_memory_runs=False, demo=False):
    repo = MemoryRepository() if demo else (repository or build_repository())
    assets = Path(__file__).with_name('web')

    @asynccontextmanager
    async def lifespan(app):
        await repo.initialize()
        try:
            with (demo_server() if demo else nullcontext()) as base:
                app.state.fixture_base = base
                app.state.fixture_lock = asyncio.Lock()
                yield
        finally:
            await repo.close()

    app = FastAPI(title='Counsel Assist Policy QA', version=__version__, lifespan=lifespan)
    app.state.qa_repository = repo
    app.state.pilot_auth = auth or PilotAuthenticator()
    app.state.qa_allow_memory_runs = allow_memory_runs
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        detail = [{name: error[name] for name in ('loc', 'msg', 'type')} for error in exc.errors()]
        return JSONResponse(status_code=422, content={'detail': detail})

    @app.middleware('http')
    async def protect_evidence(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith('/v1/policy-qa'):
            response.headers['Cache-Control'] = 'no-store'
        if request.url.path == '/' or request.url.path.startswith('/workbench/'):
            response.headers['Content-Security-Policy'] = (
                "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            )
            response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.get('/', include_in_schema=False)
    async def workbench():
        return FileResponse(assets / 'index.html')

    @app.get('/favicon.ico', include_in_schema=False, status_code=204)
    async def no_favicon():
        return Response(status_code=204)

    @app.get('/health')
    async def health():
        return dict(status='ok', durable_queue=repo.durable, production_eligible=False,
                    demo=demo, auth_required=app.state.pilot_auth.enabled, version=__version__)

    if demo:
        @app.get('/v1/policy-qa/demo/inputs')
        async def demo_example(subject=Depends(principal)):
            pair, cases, _, _ = demo_inputs(app.state.fixture_base, conversation=True)
            return dict(pair=pair, cases=cases)

        @app.post('/v1/policy-qa/demo/runs')
        async def demo_run(payload: DemoRun, subject=Depends(principal)):
            if app.state.fixture_lock.locked():
                raise HTTPException(409, 'a demo run is already in progress')
            async with app.state.fixture_lock:
                inputs = demo_inputs(app.state.fixture_base, payload.scenario == 'bad', conversation=True)
                report = await execute_ephemeral(*inputs, execution='fixture', tenant=subject.tenant_id)
                return dict(report=report, markdown=markdown(report), json=json.dumps(report, ensure_ascii=False, indent=2))

    if assets.is_dir():
        app.mount('/workbench', StaticFiles(directory=assets), name='workbench')

    return app


app = create_app()


def run():
    import uvicorn

    parser = argparse.ArgumentParser(description='Start the Policy QA workbench on loopback.')
    parser.add_argument('--demo', action='store_true', help='use the built-in synthetic test target and judges')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if args.demo and os.getenv('PILOT_AUTH_MODE', 'off').strip().lower() != 'off':
        parser.error('use a clean local environment with PILOT_AUTH_MODE=off for --demo')
    application = create_app(demo=args.demo)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])
    uvicorn.run(application, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    run()
