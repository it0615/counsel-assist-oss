"""CLI through the same service and runner as the API worker."""
import argparse
import asyncio
import json
from pathlib import Path

from .demo import demo_inputs, demo_server
from .reports import export_report
from .runner import execute_ephemeral


async def execute_inputs(pair, cases, target, panel, *, output, limits=None, execution='live', tenant='qa-local'):
    if Path(output).exists():
        raise FileExistsError('output must be a new directory')
    report = await execute_ephemeral(pair, cases, target, panel, limits=limits, execution=execution, tenant=tenant)
    export_report(report, output)
    return report


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair')
    parser.add_argument('--cases')
    parser.add_argument('--target')
    parser.add_argument('--panel')
    parser.add_argument('--limits')
    parser.add_argument('--tenant', default='qa-local')
    parser.add_argument('--output', required=True)
    parser.add_argument('--demo', choices=['good', 'bad'])
    args = parser.parse_args()
    if args.demo:
        with demo_server() as base:
            inputs = demo_inputs(base, args.demo == 'bad')
            report = asyncio.run(execute_inputs(*inputs, output=args.output, execution='fixture', tenant=args.tenant))
    else:
        if not all((args.pair, args.cases, args.target, args.panel)):
            parser.error('--pair, --cases, --target and --panel are required without --demo')
        def read(path):
            return json.loads(Path(path).read_text(encoding='utf-8'))
        report = asyncio.run(execute_inputs(*(read(p) for p in (args.pair, args.cases, args.target, args.panel)),
            output=args.output, tenant=args.tenant, limits=read(args.limits) if args.limits else None))
    print(json.dumps(dict(run_id=report['run_id'], gate=report['gate'], diagnostic_only=report['diagnostic_only'],
                         output=str(Path(args.output).resolve())), ensure_ascii=False))
    raise SystemExit(0 if report['gate'] == 'ELIGIBLE_FOR_APPROVAL' else 2)


if __name__ == '__main__':
    run()
