"""Run with python -m counsel_assist.policy_qa.worker; one leased run per worker."""
import argparse
import asyncio
import logging
import uuid

from .repository import build_repository
from .runner import execute


async def work(once=False):
    repo = build_repository()
    if not repo.durable:
        raise RuntimeError('QA worker requires POLICY_QA_DATABASE_URL or PILOT_DATABASE_URL')
    await repo.initialize()
    try:
        while True:
            owner = str(uuid.uuid4())
            run = await repo.claim(owner)
            if run:
                try:
                    await execute(repo, run, owner)
                except Exception as exc:
                    # Lease expiry allows recovery; never fabricate a successful final report.
                    logging.error('QA run %s interrupted: %s', run['id'], type(exc).__name__)
            if once:
                break
            if not run:
                await asyncio.sleep(1)
    finally:
        await repo.close()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    asyncio.run(work(args.once))


if __name__ == '__main__':
    run()
