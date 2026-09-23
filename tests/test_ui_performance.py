"""Queue regressions; uses a local fake ComfyUI, never the GPU or user files."""
import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ui


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = 0
        self.fail = False

        async def queue(request):
            self.calls += 1
            if self.fail:
                raise web.HTTPServiceUnavailable()
            return web.json_response({'queue_pending': [[i, f'p{i}'] for i in range(500)]})

        app = web.Application()
        app.router.add_get('/queue', queue)
        self.server = TestServer(app)
        await self.server.start_server()
        self.url_patch = patch.object(ui, 'COMFY_URL', str(self.server.make_url('')).rstrip('/'))
        self.url_patch.start()
        ui.QUEUE_LOCK = asyncio.Lock()
        ui.QUEUE_SNAPSHOT.update(expires=0, pending={})
        ui.JOBS.clear()

    async def asyncTearDown(self):
        self.url_patch.stop()
        await self.server.close()
        ui.JOBS.clear()

    async def test_500_concurrent_queue_readers_share_one_request(self):
        async with aiohttp.ClientSession() as session:
            start = time.perf_counter()
            snapshots = await asyncio.gather(*(ui.pending_positions(session) for _ in range(500)))
            self.assertEqual(self.calls, 1)
            self.assertTrue(all(s['p499'] == 500 for s in snapshots))
            print(f'500 concurrent queue readers: {self.calls} HTTP request, {time.perf_counter() - start:.3f}s')
            ui.QUEUE_SNAPSHOT['expires'] = 0
            await ui.pending_positions(session)
            self.assertEqual(self.calls, 2)

    async def test_queue_failure_does_not_cause_request_storm(self):
        self.fail = True
        async with aiohttp.ClientSession() as session:
            results = await asyncio.gather(*(ui.pending_positions(session) for _ in range(500)))
        self.assertEqual(self.calls, 1)
        self.assertTrue(all(r == {} for r in results))

    async def test_waiting_job_needs_no_history_or_websocket(self):
        ui.JOBS['job'] = {'status': 'running'}
        task = asyncio.create_task(ui.track_job('job', 'p499', 'unused', 'client'))
        try:
            with patch.object(aiohttp.ClientSession, 'ws_connect', side_effect=AssertionError('queued websocket')):
                await asyncio.sleep(2.2)
                self.assertFalse(task.done())
                self.assertEqual(ui.JOBS['job']['queue_pos'], 500)
                self.assertEqual(self.calls, 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_generate_accepts_500_jobs_without_waiting_for_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'inputs').mkdir()
            (root / 'inputs' / 'test.png').touch()
            request = AsyncMock()
            request.json.return_value = {
                'image': 'test.png', 'prompts': ['A character walks in place'] * 10,
                'repeats': 50, 'outdir': str(root / 'outputs'),
            }
            with patch.object(ui, 'ROOT', root), patch.object(ui, 'submit_jobs_task', new_callable=AsyncMock) as submit:
                start = time.perf_counter()
                response = await ui.handle_generate(request)
                self.assertEqual(json.loads(response.text)['count'], 500)
                self.assertEqual(len(ui.JOBS), 500)
                submit.assert_not_awaited()
                print(f'500-job acceptance: {time.perf_counter() - start:.3f}s')
                await asyncio.sleep(0)
                submit.assert_awaited_once()

    async def test_batch_copies_each_source_once(self):
        submitted = []

        async def prompt(request):
            submitted.append(await request.json())
            return web.json_response({'prompt_id': str(len(submitted))})

        app = web.Application()
        app.router.add_post('/prompt', prompt)
        async with TestServer(app) as server:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                specs = [{'job_id': str(i), 'source': str(root / 'input.png'),
                          'prompt': 'walk', 'seed': i, 'run_base': 'run', 'run_name': f'run-{i}'}
                         for i in range(20)]
                ui.JOBS.update({s['job_id']: {'status': 'running'} for s in specs})
                params = dict(bg='green', length=97, fps=24, loop=False, scale=1, engine='hunyuan')
                with patch.object(ui, 'COMFY_URL', str(server.make_url('')).rstrip('/')), \
                     patch.object(ui, 'ROOT', root), \
                     patch.object(ui, 'ensure_comfy', new_callable=AsyncMock, return_value=True), \
                     patch.object(ui.shutil, 'copy2') as copy, \
                     patch.object(ui, 'build_workflow', return_value={}), \
                     patch.object(ui, 'track_job', new_callable=AsyncMock):
                    await ui.submit_jobs_task(specs, None, params)
                    await asyncio.sleep(0)
                    copy.assert_called_once()
                self.assertEqual(len(submitted), 20)


class RunListingTests(unittest.TestCase):
    def test_local_preview_does_not_scan_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = root / 'outputs'
            outputs.mkdir()
            target = outputs / 'preview.png'
            with patch.object(ui, 'ROOT', root), patch.object(ui, 'OUTPUTS', outputs), \
                 patch.object(ui, 'load_registry', side_effect=AssertionError('unnecessary registry scan')):
                self.assertEqual(ui.resolve_under('outputs/preview.png'), target.resolve())

    def test_registered_output_is_scanned_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'test-walk-1'
            run.mkdir()
            (run / 'frame_00001.png').touch()
            original = Path.glob
            scans = []

            def glob(path, pattern):
                if pattern == 'frame_*.png':
                    scans.append(path)
                return original(path, pattern)

            with patch.object(ui, 'OUTPUTS', root), patch.object(ui, 'load_registry', return_value=[{'dir': str(run)}]), patch.object(Path, 'glob', glob):
                runs = ui.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]['frames'], 1)
            self.assertEqual(len(scans), 1)


if __name__ == '__main__':
    unittest.main()
