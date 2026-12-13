"""Persistence and collision regressions, isolated from real project data."""
import asyncio
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ui


class OwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_800_results_keep_original_chats_without_registry_or_live_jobs(self):
        batches = []

        async def capture(specs, end_source, params):
            batches.append((specs, end_source, params))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'inputs').mkdir()
            (root / 'inputs' / 'same.png').touch()
            tree = {'projects': [{'id': 'project', 'chats': [{'id': 'a'}, {'id': 'b'}]}]}
            original_submit = ui.submit_jobs_task
            ui.JOBS.clear()
            with patch.object(ui, 'ROOT', root), patch.object(ui, 'OUTPUTS', root / 'outputs'), \
                 patch.object(ui, 'REGISTRY_FILE', root / 'registry.json'), \
                 patch.object(ui, 'load_projects', return_value=tree):
                with patch.object(ui, 'submit_jobs_task', capture):
                    for chat in ('a', 'b'):
                        request = AsyncMock()
                        request.json.return_value = {
                            'project': 'project', 'chat': chat, 'image': 'same.png', 'seed': 123,
                            'prompts': ['A character walks in place'] * 8, 'repeats': 50,
                        }
                        response = await ui.handle_generate(request)
                        self.assertEqual(json.loads(response.text)['count'], 400)
                        await asyncio.sleep(0)
                self.assertEqual(len({j['run'] for j in ui.JOBS.values()}), 800)

                async def prompt(request):
                    body = await request.json()
                    directory = root / 'outputs' / body['prompt']['test_run']
                    # Ownership must already be durable when ComfyUI sees the prompt.
                    self.assertIn(ui.run_metadata(directory)['chat'], ('a', 'b'))
                    (directory / 'frame_00001.png').touch()
                    (directory / 'reference_00001_.png').touch()
                    return web.json_response({'prompt_id': directory.name})

                app = web.Application()
                app.router.add_post('/prompt', prompt)
                async with TestServer(app) as server:
                    with patch.object(ui, 'COMFY_URL', str(server.make_url('')).rstrip('/')), \
                         patch.object(ui, 'ensure_comfy', new_callable=AsyncMock, return_value=True), \
                         patch.object(ui.shutil, 'copy2'), \
                         patch.object(ui, 'build_workflow', side_effect=lambda image, prompt, seed, name, *args: {'test_run': f'{name}-{seed}'}), \
                         patch.object(ui, 'track_job', new_callable=AsyncMock):
                        for batch in batches:
                            await original_submit(*batch)
                        await asyncio.sleep(0)
                ui.JOBS.clear()  # simulate a UI restart: no in-memory ownership remains
                runs = await asyncio.to_thread(ui.list_runs)
                self.assertEqual(len(runs), 800)
                for chat in ('a', 'b'):
                    group = [r for r in runs if r['chat'] == chat]
                    self.assertEqual(len(group), 400)
                    self.assertTrue(all(r['project'] == 'project' for r in group))
                    self.assertTrue(all(Path(r['reference']).is_file() for r in group))

    async def test_duplicate_uploads_do_not_replace_existing_preview(self):
        data = io.BytesIO()
        Image.new('RGB', (2, 2)).save(data, format='PNG')
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, 'ROOT', Path(tmp)):
            names = []
            for _ in range(2):
                part = AsyncMock()
                part.name, part.filename = 'file', 'preview.png'
                part.read_chunk.side_effect = [data.getvalue(), b'']
                request = AsyncMock()
                request.multipart.return_value.next.return_value = part
                response = await ui.handle_upload(request)
                names.append(json.loads(response.text)['name'])
            self.assertNotEqual(*names)
            self.assertTrue(all((Path(tmp) / 'inputs' / name).is_file() for name in names))

    async def test_invalid_chat_is_rejected_before_jobs_are_created(self):
        ui.JOBS.clear()
        request = AsyncMock()
        request.json.return_value = {'project': 'gone', 'chat': 'gone'}
        with patch.object(ui, 'load_projects', return_value={'projects': []}):
            with self.assertRaises(web.HTTPBadRequest):
                await ui.handle_generate(request)
        self.assertEqual(ui.JOBS, {})


class RegistryTests(unittest.TestCase):
    def test_registry_preserves_more_than_2000_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [{'name': f'old-{i}', 'dir': str(root / f'old-{i}'), 'project': 'p', 'chat': 'old'} for i in range(2001)]
            with patch.object(ui, 'REGISTRY_FILE', root / 'registry.json'):
                ui.save_registry(entries)
                run = root / 'new'
                run.mkdir()
                ui.registry_add('new', run, 'p', 'new')
                restored = ui.load_registry()
                self.assertEqual(len(restored), 2002)
                self.assertEqual(restored[-1]['chat'], 'old')
                self.assertEqual(ui.run_metadata(run)['chat'], 'new')

    def test_interrupted_registry_write_keeps_previous_document(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, 'REGISTRY_FILE', Path(tmp) / 'registry.json'):
            ui.save_registry([{'name': 'original'}])
            with patch.object(ui.os, 'replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    ui.save_registry([{'name': 'new'}])
            self.assertEqual(ui.load_registry(), [{'name': 'original'}])


if __name__ == '__main__':
    unittest.main()
