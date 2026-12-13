"""Мультивыбор анимаций: задачи создаются по каждой выбранной × промпты × повторы."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ui

REAL_ROOT = Path(__file__).resolve().parents[1]


class MultiPresetTests(unittest.IsolatedAsyncioTestCase):
    def _tmp_root(self, root):
        (root / 'inputs').mkdir()
        (root / 'inputs' / 'hero.png').touch()
        prompts_dir = root / 'workflows' / 'prompts'
        prompts_dir.mkdir(parents=True)
        for name in ('walk.txt', 'run.txt', 'idle.txt'):
            (prompts_dir / name).write_bytes((REAL_ROOT / 'workflows' / 'prompts' / name).read_bytes())

    async def _generate(self, body):
        request = AsyncMock()
        request.json.return_value = body
        ui.JOBS.clear()
        submit = AsyncMock()
        with patch.object(ui, 'ROOT', body['_root']), \
             patch.object(ui, 'submit_jobs_task', submit):
            response = await ui.handle_generate(request)
            await asyncio.sleep(0)   # фоновая задача успевает забрать specs
        return json.loads(response.text), submit.call_args[0][0]

    async def test_walk_and_run_each_get_their_own_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tmp_root(root)
            result, specs = await self._generate({
                '_root': root, 'image': 'hero.png', 'presets': ['walk', 'run'],
                'repeats': 3, 'seed': 7, 'outdir': str(root / 'outputs'),
            })
            try:
                self.assertEqual(result['count'], 6)
                by_preset = {}
                for j in ui.JOBS.values():
                    by_preset.setdefault(j['preset'], []).append(j)
                self.assertEqual(sorted(by_preset), ['run', 'walk'])
                for preset, group in by_preset.items():
                    self.assertEqual(len(group), 3)
                    self.assertTrue(all(f'-{preset}-' in j['run'] for j in group))
                    self.assertEqual({j['preset_n'] for j in group}, {2})
                    self.assertEqual({j['preset_i'] for j in group}, {1 if preset == 'walk' else 2})
                    # у стандартных анимаций промптов нет — только текст пресета
                    self.assertEqual({j['prompt_n'] for j in group}, {0})
                prompts = {s['run_base']: s['prompt'] for s in specs}
                walk_base = next(b for b in prompts if b.endswith('-walk'))
                run_base = next(b for b in prompts if b.endswith('-run'))
                self.assertTrue(prompts[walk_base] and prompts[run_base])
                self.assertNotEqual(prompts[walk_base], prompts[run_base])
                # сквозной счётчик seed: имена прогонов не пересекаются
                self.assertEqual(sorted(j['seed'] for j in ui.JOBS.values()), list(range(7, 13)))
            finally:
                ui.JOBS.clear()

    async def test_custom_prompts_multiply_with_standard_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tmp_root(root)
            result, specs = await self._generate({
                '_root': root, 'image': 'hero.png', 'presets': ['idle', 'custom'],
                'prompts': [{'name': 'выпад', 'text': 'A character lunges forward twice'},
                            {'text': 'A character spins around, loop'}],
                'repeats': 2, 'outdir': str(root / 'outputs'),
            })
            try:
                # idle (1) + custom (2 промпта) = 3 единицы × 2 повтора
                self.assertEqual(result['count'], 6)
                idle = [j for j in ui.JOBS.values() if j['preset'] == 'idle']
                custom = [j for j in ui.JOBS.values() if j['preset'] == 'custom']
                self.assertEqual(len(idle), 2)
                self.assertEqual(len(custom), 4)
                self.assertEqual({j['prompt_n'] for j in custom}, {2})
                self.assertEqual({j['prompt_i'] for j in custom}, {1, 2})
                self.assertEqual(sorted(j['prompt_name'] for j in custom), ['', '', 'выпад', 'выпад'])
                # чип очереди: заданное название как есть, без названия — первые 2 слова текста
                self.assertEqual({j['prompt_label'] for j in custom}, {'A character', 'выпад'})
                custom_prompts = {s['prompt'] for s in specs if 'lunges' in s['prompt'] or 'spins' in s['prompt']}
                self.assertEqual(len(custom_prompts), 2)
            finally:
                ui.JOBS.clear()

    async def test_prompt_count_is_unlimited_up_to_task_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tmp_root(root)
            request = AsyncMock()
            request.json.return_value = {
                'image': 'hero.png', 'preset': 'custom',
                'prompts': [{'text': f'A character does move number {i:03d} in place'} for i in range(25)],
                'repeats': 1, 'outdir': str(root / 'outputs'),
            }
            ui.JOBS.clear()
            try:
                with patch.object(ui, 'ROOT', root), \
                     patch.object(ui, 'submit_jobs_task', new_callable=AsyncMock):
                    response = await ui.handle_generate(request)
                # раньше здесь был лимит «1–20 промптов» — теперь число не ограничено,
                # потолок задаёт только общий лимит задач (500)
                self.assertEqual(json.loads(response.text)['count'], 25)
            finally:
                ui.JOBS.clear()

    async def test_single_preset_api_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tmp_root(root)
            result, _ = await self._generate({
                '_root': root, 'image': 'hero.png', 'preset': 'run', 'repeats': 1,
                'outdir': str(root / 'outputs'),
            })
            try:
                self.assertEqual(result['count'], 1)
                job = next(iter(ui.JOBS.values()))
                self.assertEqual(job['preset'], 'run')
                self.assertEqual(job['preset_n'], 1)
            finally:
                ui.JOBS.clear()


if __name__ == '__main__':
    unittest.main()
