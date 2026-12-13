"""Tests for Hugging Face model inspection, custom model registry, binding, workflows, and UI endpoints."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp import web
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import generate
import models as model_mgr
import ui


class HfUrlParsingTests(unittest.TestCase):
    def test_parse_various_hf_url_formats(self):
        r = model_mgr.parse_hf_url('https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged')
        self.assertEqual(r['kind'], 'hf_repo')
        self.assertEqual(r['repo'], 'Comfy-Org/Wan_2.2_ComfyUI_Repackaged')
        self.assertEqual(r['revision'], 'main')

        r = model_mgr.parse_hf_url('https://hf.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors?download=true')
        self.assertEqual(r['kind'], 'hf_file')
        self.assertEqual(r['path'], 'split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors')

        r = model_mgr.parse_hf_url('https://huggingface.co/owner/repo/resolve/v2/sub/model.gguf')
        self.assertEqual(r['kind'], 'hf_file')
        self.assertEqual(r['revision'], 'v2')
        self.assertEqual(r['path'], 'sub/model.gguf')

        r = model_mgr.parse_hf_url('Comfy-Org/HunyuanVideo_1.5_repackaged')
        self.assertEqual(r['kind'], 'hf_repo')
        self.assertEqual(r['repo'], 'Comfy-Org/HunyuanVideo_1.5_repackaged')

        r = model_mgr.parse_hf_url('https://example.com/weights/my_model.safetensors')
        self.assertEqual(r['kind'], 'direct_url')
        self.assertEqual(r['path'], 'my_model.safetensors')

    def test_rejects_invalid_and_traversal_urls(self):
        for bad in ('', 'not-a-url', 'https://huggingface.co/datasets/foo/bar',
                    'https://huggingface.co/a/b/blob/main/../secret.safetensors'):
            with self.assertRaises(ValueError):
                model_mgr.parse_hf_url(bad)

    def test_classify_and_detect_family(self):
        self.assertEqual(model_mgr.classify_file('split_files/vae/wan2.2_vae.safetensors'), ('vae', 'vae'))
        self.assertEqual(model_mgr.classify_file('loras/wan_lightx2v_lora.safetensors'), ('loras', 'lora'))
        self.assertEqual(model_mgr.classify_file('wan2.2_i2v_high_noise_14B_fp8.safetensors'), ('diffusion_models', 'unet_high'))
        self.assertEqual(model_mgr.classify_file('wan2.2_Q4_K_M.gguf'), ('unet', 'unet'))

        fam, params = model_mgr.detect_family('Comfy-Org/Wan_2.2_ComfyUI_Repackaged', [
            {'name': 'wan2.2_ti2v_5B_fp16.safetensors', 'role': 'unet'}
        ])
        self.assertEqual(fam, 'wan22_5b')
        self.assertEqual(params['steps'], 20)

        fam, _ = model_mgr.detect_family('Lightricks/LTX-Video', [
            {'name': 'ltx-video-2b-v0.9.5.safetensors', 'role': 'checkpoint'}
        ])
        self.assertEqual(fam, 'ltxv')

        fam, _ = model_mgr.detect_family('someone/my-loras', [
            {'name': 'walk_style_lora.safetensors', 'role': 'lora'}
        ])
        self.assertEqual(fam, 'lora')


class HfInspectAndRegistryTests(unittest.TestCase):
    def test_inspect_file_auto_pairs_moe_and_suggests_companions(self):
        listing = [
            {'type': 'file', 'path': 'split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors',
             'size': 28577914792, 'lfs': {'oid': 'aaa'}},
            {'type': 'file', 'path': 'split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors',
             'size': 28577914792, 'lfs': {'oid': 'bbb'}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Pretend umt5 is already installed locally
            enc = root / 'runtime/ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors'
            enc.parent.mkdir(parents=True)
            enc.write_bytes(b'1234')
            with patch.object(model_mgr, '_hf_get_json', return_value=listing):
                info = model_mgr.inspect_hf_url(
                    'https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors',
                    root=root,
                )
        self.assertEqual(info['suggested_family'], 'wan22_moe')
        selected = [f['name'] for f in info['files'] if f['selected']]
        self.assertEqual(sorted(selected), [
            'wan2.2_i2v_high_noise_14B_fp16.safetensors',
            'wan2.2_i2v_low_noise_14B_fp16.safetensors',
        ])
        comp_by_role = {c['role']: c for c in info['companions']}
        self.assertIn('text_encoder', comp_by_role)
        self.assertTrue(comp_by_role['text_encoder']['already_exists'])
        self.assertIn('vae', comp_by_role)
        self.assertFalse(comp_by_role['vae']['already_exists'])

    def test_add_update_and_delete_preserves_shared_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unique_file = root / 'runtime/ComfyUI/models/diffusion_models/custom_wan.safetensors'
            shared_vae = root / 'runtime/ComfyUI/models/vae/wan_2.1_vae.safetensors'
            unique_file.parent.mkdir(parents=True)
            shared_vae.parent.mkdir(parents=True)
            unique_file.write_bytes(b'unet')
            shared_vae.write_bytes(b'vae')

            created = model_mgr.add_model({
                'name': 'Custom Wan 2.1',
                'family': 'wan21',
                'source_url': 'https://huggingface.co/test/wan',
                'files': [
                    {'role': 'unet', 'folder': 'diffusion_models', 'name': 'custom_wan.safetensors', 'repo': 'test/wan', 'remote_path': 'custom_wan.safetensors'},
                    {'role': 'vae', 'folder': 'vae', 'name': 'wan_2.1_vae.safetensors', 'repo': 'test/wan', 'remote_path': 'wan_2.1_vae.safetensors'},
                ],
            }, root=root)
            self.assertTrue(created['installed'])

            # Add a LoRA and bind it directly to the custom model
            lora_file = root / 'runtime/ComfyUI/models/loras/fast.safetensors'
            lora_file.parent.mkdir(parents=True)
            lora_file.write_bytes(b'lora')
            model_mgr.add_model({
                'name': 'Fast LoRA',
                'family': 'lora',
                'bind_to_model': created['id'],
                'params': {'strength': 0.8},
                'files': [{'role': 'lora', 'folder': 'loras', 'name': 'fast.safetensors', 'repo': 'test/lora', 'remote_path': 'fast.safetensors'}],
            }, root=root)
            reloaded = model_mgr.get_model(created['id'], root=root)
            self.assertEqual(reloaded['loras'], [{'name': 'fast.safetensors', 'strength': 0.8}])

            # Delete custom model with delete_files=True: unique file deleted, shared VAE kept (still used by built-in 'wan')
            res = model_mgr.delete_model(created['id'], delete_files=True, root=root)
            self.assertIn('custom_wan.safetensors', res['removed_files'])
            self.assertFalse(unique_file.exists())
            self.assertTrue(shared_vae.exists())


class WorkflowBuilderTests(unittest.TestCase):
    def _make_input_png(self, root):
        p = root / 'runtime/ComfyUI/input/hero.png'
        p.parent.mkdir(parents=True)
        Image.new('RGBA', (64, 64), (255, 0, 0, 255)).save(p)

    def test_workflows_for_all_families_and_lora_gguf_custom_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_input_png(root)
            with patch.object(generate, 'ROOT', root):
                # 1. Wan 2.2 5B TI2V
                g5b = generate.workflow('hero.png', 'walk', 42, 'hero-walk', engine='wan22_5b')
                self.assertEqual(g5b['35']['class_type'], 'Wan22ImageToVideoLatent')
                self.assertEqual(g5b['36']['inputs']['unet_name'], 'wan2.2_ti2v_5B_fp16.safetensors')
                self.assertEqual(g5b['34']['inputs']['vae_name'], 'wan2.2_vae.safetensors')

                # 2. Custom Wan 2.1 GGUF + LoRA
                spec_gguf = {
                    'id': 'hf-gguf', 'family': 'wan21',
                    'params': {'steps': 15, 'cfg': 5.0, 'shift': 7.0},
                    'loras': [{'name': 'speed.safetensors', 'strength': 0.9}],
                    'files': [
                        {'role': 'unet', 'folder': 'unet', 'name': 'wan21_Q4.gguf'},
                        {'role': 'text_encoder', 'folder': 'text_encoders', 'name': 'umt5.safetensors'},
                        {'role': 'vae', 'folder': 'vae', 'name': 'wan_2.1_vae.safetensors'},
                    ],
                }
                g_gguf = generate.workflow('hero.png', 'run', 7, 'hero-run', engine='hf-gguf', model_spec=spec_gguf)
                self.assertEqual(g_gguf['36']['class_type'], 'UnetLoaderGGUF')
                self.assertEqual(g_gguf['101']['class_type'], 'LoraLoaderModelOnly')
                self.assertEqual(g_gguf['38']['inputs']['model'], ['101', 0])
                self.assertEqual(g_gguf['40']['inputs']['steps'], 15)

                # 3. LTX-Video (rounds length 13 -> 17 = 8k+1)
                spec_ltx = {
                    'id': 'hf-ltx', 'family': 'ltxv',
                    'params': {'steps': 25, 'cfg': 3.5},
                    'files': [
                        {'role': 'checkpoint', 'folder': 'checkpoints', 'name': 'ltx-video.safetensors'},
                        {'role': 'text_encoder', 'folder': 'text_encoders', 'name': 't5xxl.safetensors'},
                    ],
                }
                g_ltx = generate.workflow('hero.png', 'jump', 9, 'hero-jump', length=13, engine='hf-ltx', model_spec=spec_ltx)
                self.assertEqual(g_ltx['56']['class_type'], 'LTXVImgToVideo')
                self.assertEqual(g_ltx['56']['inputs']['length'], 17)
                self.assertEqual(g_ltx['51']['class_type'], 'CheckpointLoaderSimple')

                # 4. Custom workflow JSON with placeholders
                spec_wf = {
                    'id': 'hf-wf', 'family': 'custom_workflow',
                    'files': [{'role': 'unet', 'folder': 'diffusion_models', 'name': 'my_custom.safetensors'}],
                    'workflow_json': {
                        '99': {'class_type': 'MyNode', 'inputs': {
                            'model': '{{UNET}}', 'prompt': '{{PROMPT}}', 'seed': '{{SEED}}', 'prefix': '{{PREFIX}}'
                        }}
                    },
                }
                g_wf = generate.workflow('hero.png', 'attack', 11, 'hero-attack', engine='hf-wf', model_spec=spec_wf)
                self.assertEqual(g_wf['99']['inputs']['model'], 'my_custom.safetensors')
                self.assertEqual(g_wf['99']['inputs']['seed'], 11)
                self.assertEqual(g_wf['99']['inputs']['prefix'], 'hero-attack-11')


class UiModelEndpointsTests(unittest.IsolatedAsyncioTestCase):
    async def test_models_crud_and_generate_with_custom_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'inputs').mkdir()
            (root / 'inputs/hero.png').touch()
            prompts_dir = root / 'workflows/prompts'
            prompts_dir.mkdir(parents=True)
            (prompts_dir / 'walk.txt').write_text('walk on {chroma}', encoding='utf-8')

            with patch.object(ui, 'ROOT', root), \
                 patch.object(ui, 'CONFIG_FILE', root / '.ui-config.json'), \
                 patch.object(ui, 'submit_jobs_task', new_callable=AsyncMock) as submit:
                # Add a custom model without starting download
                req = AsyncMock()
                req.json.return_value = {
                    'name': 'My HF Wan',
                    'family': 'wan21',
                    'source_url': 'https://huggingface.co/foo/bar',
                    'start_download': False,
                    'files': [
                        {'role': 'unet', 'folder': 'diffusion_models', 'name': 'my_wan.safetensors', 'repo': 'foo/bar', 'remote_path': 'my_wan.safetensors'},
                    ],
                }
                resp = await ui.handle_models_add(req)
                added = json.loads(resp.text)['model']
                mid = added['id']

                # Generate should fail while weights are missing
                gen_req = AsyncMock()
                gen_req.json.return_value = {'image': 'hero.png', 'preset': 'walk', 'engine': mid, 'outdir': str(root / 'outputs')}
                with self.assertRaises(web.HTTPBadRequest):
                    await ui.handle_generate(gen_req)

                # Create the weight file on disk -> generate now succeeds and passes model_spec
                wf = root / 'runtime/ComfyUI/models/diffusion_models/my_wan.safetensors'
                wf.parent.mkdir(parents=True)
                wf.write_bytes(b'weights')
                ui.JOBS.clear()
                try:
                    resp2 = await ui.handle_generate(gen_req)
                    await asyncio.sleep(0)
                    self.assertEqual(json.loads(resp2.text)['count'], 1)
                    job = next(iter(ui.JOBS.values()))
                    self.assertEqual(job['engine'], mid)
                    self.assertEqual(job['engine_name'], 'My HF Wan')
                    submit.assert_awaited_once()
                    passed_params = submit.call_args[0][2]
                    self.assertEqual(passed_params['model_spec']['id'], mid)
                finally:
                    ui.JOBS.clear()

                # Setup skip option works and persists setup_skipped_models
                setup_req = AsyncMock()
                setup_req.can_read_body = True
                setup_req.text = AsyncMock(return_value=json.dumps({'model_id': 'skip'}))
                with patch.object(ui, 'setup_all_task', new_callable=AsyncMock) as run_setup:
                    sresp = await ui.handle_setup_run(setup_req)
                    await asyncio.sleep(0)
                    self.assertEqual(json.loads(sresp.text)['model_id'], 'skip')
                    run_setup.assert_called_once_with('skip')

    async def test_models_list_reports_disk_free_and_inspect_has_companions_by_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(ui, 'ROOT', root):
                resp = await ui.handle_models_list(AsyncMock())
                data = json.loads(resp.text)
                self.assertGreater(data['disk_free_bytes'], 0)
            listing = [{'type': 'file', 'path': 'wan21.safetensors', 'size': 1000, 'lfs': {'oid': 'abc'}}]
            with patch.object(model_mgr, '_hf_get_json', return_value=listing):
                info = model_mgr.inspect_hf_url('https://huggingface.co/foo/bar/blob/main/wan21.safetensors', root=root)
            self.assertIn('hunyuan', info['companions_by_family'])
            self.assertIn('wan22_5b', info['companions_by_family'])
            self.assertTrue(any(c['name'] == 'wan2.2_vae.safetensors' for c in info['companions_by_family']['wan22_5b']))


class OptimizationRegressionTests(unittest.TestCase):
    def test_zip_stores_media_and_deflates_json(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'hero-walk-1'
            run.mkdir()
            (run / 'frame_00001_.png').write_bytes(b'PNGDATA' * 20)
            (run / 'walk.mp4').write_bytes(b'MP4DATA' * 20)
            (run / 'history.json').write_text('{"ok": true}' * 20, encoding='utf-8')
            out_zip = root / 'out.zip'
            ui._build_zip(str(out_zip), [run])
            with zipfile.ZipFile(out_zip) as zf:
                infos = {Path(i.filename).name: i for i in zf.infolist()}
                self.assertEqual(infos['frame_00001_.png'].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos['walk.mp4'].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos['history.json'].compress_type, zipfile.ZIP_DEFLATED)

    def test_list_runs_uses_cache_on_unchanged_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'hero-walk-7'
            run.mkdir()
            (run / 'frame_00001_.png').touch()
            ui.RUN_INFO_CACHE.clear()
            scans = []
            orig_glob = Path.glob

            def spy_glob(self_path, pattern):
                if pattern == 'frame_*.png':
                    scans.append(self_path)
                return orig_glob(self_path, pattern)

            with patch.object(ui, 'OUTPUTS', root), patch.object(ui, 'load_registry', return_value=[]), \
                 patch.object(Path, 'glob', spy_glob):
                r1 = ui.list_runs()
                r2 = ui.list_runs()
            self.assertEqual(len(r1), 1)
            self.assertEqual(len(r2), 1)
            self.assertEqual(len(scans), 1)

    def test_export_frames_and_find_loop(self):
        import export_frames
        import find_loop
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for i in range(20):
                p = root / f'frame_{i+1:05d}_.png'
                img = Image.new('RGB', (32, 32), (0, 255, 0))
                # Draw a small red square in center
                for x in range(12, 20):
                    for y in range(12, 20):
                        img.putpixel((x, y), (220, 40, 40))
                img.save(p)
                frames.append(p)
            suggestion = find_loop.suggest(frames)
            self.assertIsNotNone(suggestion)
            out_dir = root / 'exported'
            meta = export_frames.export(frames, 0, 8, 2, 24.0, out_dir, 'green')
            self.assertEqual(meta['frames'], 4)
            self.assertTrue((out_dir / 'walk_000.png').is_file())
            self.assertTrue((out_dir / 'walk-atlas.png').is_file())
            self.assertTrue((out_dir / 'walk-preview.webp').is_file())
            self.assertTrue((out_dir / 'walk-loop.mp4').is_file())
            with Image.open(out_dir / 'walk_000.png') as first:
                self.assertEqual(first.mode, 'RGBA')
                # Corner is green background -> transparent
                self.assertEqual(first.getpixel((0, 0))[3], 0)
                # Center red square -> opaque
                self.assertGreater(first.getpixel((15, 15))[3], 240)


class PromptExportAndUiV2Tests(unittest.IsolatedAsyncioTestCase):
    def test_compose_prompt_views_and_negative(self):
        for view in ('auto', 'front', 'side', 'iso', 'top'):
            out = generate.compose_prompt('The character jumps {view_pose}. {view_camera}. {chroma}', 'green', view=view)
            self.assertNotIn('{view_pose}', out)
            self.assertNotIn('{view_camera}', out)
            self.assertNotIn('{chroma}', out)
            self.assertIn('green RGB(0,255,0)', out)
            self.assertIn(generate.VIEW_POSE[view], out)
        # Auto-stabilization tail and chroma tail added when missing
        short = generate.compose_prompt('swings sword', 'blue', view='side', stabilize=True)
        self.assertIn('Preserve the exact character identity', short)
        self.assertIn('chroma-key blue', short)
        raw = generate.compose_prompt('swings sword', 'blue', view='side', stabilize=False, append_chroma=False)
        self.assertEqual(raw, 'swings sword')
        # Negative prompt propagates to workflow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / 'runtime/ComfyUI/input'
            inp.mkdir(parents=True)
            Image.new('RGBA', (64, 64), (200, 100, 50, 255)).save(inp / 'hero.png')
            (root / 'workflows/prompts').mkdir(parents=True)
            (root / 'workflows/prompts/walk.txt').write_text('Walk {view_pose}. {view_camera}. {chroma}', encoding='utf-8')
            with patch.object(generate, 'ROOT', root):
                wf = generate.workflow('hero.png', 'walk', 42, 'run', engine='wan', negative='blurry, extra limbs')
        self.assertIn('blurry, extra limbs', wf['33']['inputs']['text'])

    def test_smart_export_trim_cell_size_and_atlas_json(self):
        import export_frames
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for i in range(6):
                p = root / f'frame_{i+1:05d}_.png'
                img = Image.new('RGB', (48, 48), (0, 255, 0))
                for x in range(18, 30):
                    for y in range(16, 32):
                        img.putpixel((x, y), (200, 50, 50))
                img.save(p)
                frames.append(p)
            out_phaser = root / 'phaser'
            meta_p = export_frames.export(
                frames, 0, 6, 2, 24.0, out_phaser, 'green',
                chroma_tol=0.10, trim=True, cell_size=64, atlas_format='phaser',
            )
            self.assertEqual(meta_p['cell'], [64, 64])
            self.assertTrue((out_phaser / 'walk-atlas.json').is_file())
            atlas_p = json.loads((out_phaser / 'walk-atlas.json').read_text('utf-8'))
            self.assertIn('frames', atlas_p)
            self.assertEqual(len(atlas_p['frames']), 3)
            with Image.open(out_phaser / 'walk_000.png') as cell:
                self.assertEqual(cell.size, (64, 64))

            out_unity = root / 'unity'
            export_frames.export(
                frames, 0, 4, 2, 24.0, out_unity, 'green',
                trim=True, cell_size=32, atlas_format='unity',
            )
            atlas_u = json.loads((out_unity / 'walk-atlas.json').read_text('utf-8'))
            self.assertIn('sprites', atlas_u)
            self.assertEqual(len(atlas_u['sprites']), 2)
            self.assertEqual(atlas_u['sprites'][0]['rect']['width'], 32)

    def test_vram_estimate_gguf_flag_and_hf_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(model_mgr.gguf_node_installed(root))
            (root / 'runtime/ComfyUI/custom_nodes/ComfyUI-GGUF').mkdir(parents=True)
            self.assertTrue(model_mgr.gguf_node_installed(root))
            m = {'files': [{'role': 'unet', 'size': 8 * 1024**3}, {'role': 'vae', 'size': 1 * 1024**3}]}
            est = model_mgr.estimate_vram_gb(m)
            self.assertGreater(est, 8.0)

            fake_resp = json.dumps([
                {'id': 'Comfy-Org/Wan_2.2_Repackaged', 'downloads': 12345, 'likes': 99, 'pipeline_tag': 'image-to-video', 'gated': False},
            ]).encode('utf-8')
            class _Resp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self): return fake_resp
            with patch('urllib.request.urlopen', return_value=_Resp()):
                items = model_mgr.search_hf_models('Wan 2.2', limit=5, root=root)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]['repo'], 'Comfy-Org/Wan_2.2_Repackaged')
            self.assertTrue(items[0]['url'].startswith('https://huggingface.co/'))

    async def test_ui_v2_endpoints_and_live_http_smoke(self):
        from aiohttp.test_utils import TestClient, TestServer
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts_dir = root / 'workflows/prompts'
            prompts_dir.mkdir(parents=True)
            (prompts_dir / 'walk.txt').write_text('Walk {view_pose}. {view_camera}. {chroma}', encoding='utf-8')
            (root / 'inputs').mkdir()
            (root / 'outputs').mkdir()
            (root / 'inputs/hero.png').write_bytes(b'png')

            with patch.object(ui, 'ROOT', root), \
                 patch.object(ui, 'OUTPUTS', root / 'outputs'), \
                 patch.object(ui, 'CONFIG_FILE', root / '.ui-config.json'), \
                 patch.object(ui, 'PROJECTS_FILE', root / '.ui-projects.json'), \
                 patch.object(ui, 'REGISTRY_FILE', root / '.ui-runs.json'):
                # Build real aiohttp app
                app = ui.web.Application()
                app.router.add_get('/', ui.handle_index)
                app.router.add_get('/api/models', ui.handle_models_list)
                app.router.add_get('/api/presets', ui.handle_presets)
                app.router.add_post('/api/presets/save', ui.handle_presets_save)
                app.router.add_post('/api/presets/delete', ui.handle_presets_delete)
                app.router.add_get('/api/prompts', ui.handle_prompts_get)
                app.router.add_post('/api/prompts/chat', ui.handle_prompts_chat_save)
                app.router.add_post('/api/prompts/library', ui.handle_prompts_library)
                app.router.add_post('/api/projects', ui.handle_project_create)
                app.router.add_post('/api/project-archive', ui.handle_project_archive)
                app.router.add_get('/api/tree', ui.handle_tree)
                app.router.add_get('/api/readiness', ui.handle_readiness)
                app.router.add_get('/api/server-info', ui.handle_server_info)
                app.on_cleanup.append(ui.on_cleanup)

                async with TestClient(TestServer(app)) as cli:
                    # 1. Index HTML renders with Lucide SVG icons
                    r = await cli.get('/')
                    self.assertEqual(r.status, 200)
                    html = await r.text()
                    self.assertIn('Animator Studio', html)
                    self.assertIn('const ICONS =', html)

                    # 2. Models & server-info & readiness
                    r = await cli.get('/api/models')
                    self.assertEqual(r.status, 200)
                    md = await r.json()
                    self.assertIn('gguf_installed', md)
                    self.assertIn('vram_est_gb', md['models'][0])

                    r = await cli.get('/api/readiness')
                    self.assertEqual(r.status, 200)
                    r = await cli.get('/api/server-info')
                    self.assertEqual(r.status, 200)

                    # 3. Project archive toggle
                    pr = await (await cli.post('/api/projects', json={'name': 'RPG Hero'})).json()
                    pid = pr['id']
                    ar = await cli.post('/api/project-archive', json={'project': pid, 'archived': True})
                    self.assertEqual(ar.status, 200)
                    tree = await (await cli.get('/api/tree')).json()
                    proj = next(p for p in tree['projects'] if p['id'] == pid)
                    self.assertTrue(proj['archived'])

                    # 4. Prompts per-chat & library
                    r = await cli.post('/api/prompts/chat', json={
                        'project': pid, 'chat': 'c1',
                        'prompts': [{'name': 'Spin', 'text': 'spins 360', 'on': True}],
                        'view': 'iso', 'stabilize': True, 'negative': 'blur',
                    })
                    self.assertEqual(r.status, 200)
                    r = await cli.post('/api/prompts/library', json={
                        'action': 'add', 'name': 'Sword Slash', 'text': 'slashes twice', 'view': 'side',
                    })
                    self.assertEqual(r.status, 200)
                    lib = (await r.json())['library']
                    self.assertEqual(len(lib), 1)

                    pr_get = await (await cli.get(f'/api/prompts?project={pid}&chat=c1')).json()
                    self.assertEqual(pr_get['chat_state']['view'], 'iso')
                    self.assertEqual(pr_get['chat_state']['negative'], 'blur')
                    self.assertEqual(len(pr_get['library']), 1)

                    # Delete from library
                    r = await cli.post('/api/prompts/library', json={'action': 'delete', 'id': lib[0]['id']})
                    self.assertEqual(len((await r.json())['library']), 0)

                    # 5. Custom preset save / list / delete
                    r = await cli.post('/api/presets/save', json={
                        'id': 'sword_combo', 'name': 'Комбо мечом', 'desc': 'два удара',
                        'oneshot': True, 'text': 'The character performs a two-hit sword combo {view_pose}. {chroma}',
                    })
                    self.assertEqual(r.status, 200)
                    presets = await (await cli.get('/api/presets')).json()
                    ids = [p['id'] for p in presets]
                    self.assertIn('sword_combo', ids)
                    custom_p = next(p for p in presets if p['id'] == 'sword_combo')
                    self.assertTrue(custom_p['oneshot'])
                    self.assertFalse(custom_p['builtin'])

                    r = await cli.post('/api/presets/delete', json={'id': 'sword_combo'})
                    self.assertEqual(r.status, 200)
                    presets2 = await (await cli.get('/api/presets')).json()
                    self.assertNotIn('sword_combo', [p['id'] for p in presets2])


class UxAndOptimizationV3Tests(unittest.IsolatedAsyncioTestCase):
    async def test_trash_storage_notes_centering_and_queue_eta(self):
        from aiohttp.test_utils import TestClient, TestServer
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'inputs').mkdir()
            (root / 'outputs').mkdir()

            # Off-center transparent PNG (100x60 with a 20x20 sprite at top-left)
            im = Image.new('RGBA', (100, 60), (0, 0, 0, 0))
            for x in range(5, 25):
                for y in range(4, 24):
                    im.putpixel((x, y), (220, 60, 40, 255))
            im.save(root / 'inputs/offcenter.png')

            # Two runs: one favorite, one draft
            fav_run = root / 'outputs/hero-walk-1'
            draft_run = root / 'outputs/hero-run-2'
            for rd in (fav_run, draft_run):
                rd.mkdir()
                (rd / 'frame_00001_.png').write_bytes(b'x' * 2048)

            with patch.object(ui, 'ROOT', root), \
                 patch.object(ui, 'OUTPUTS', root / 'outputs'), \
                 patch.object(ui, 'CONFIG_FILE', root / '.ui-config.json'), \
                 patch.object(ui, 'PROJECTS_FILE', root / '.ui-projects.json'), \
                 patch.object(ui, 'REGISTRY_FILE', root / '.ui-runs.json'):
                ui.RUN_INFO_CACHE.clear()
                ui.registry_add('hero-walk-1', fav_run, 'p1', 'c1', fav=True)
                ui.registry_add('hero-run-2', draft_run, 'p1', 'c1', fav=False)

                app = ui.web.Application()
                app.router.add_post('/api/inputs/center', ui.handle_input_center)
                app.router.add_post('/api/run-meta', ui.handle_run_meta)
                app.router.add_get('/api/runs', ui.handle_runs)
                app.router.add_post('/api/run-delete', ui.handle_run_delete)
                app.router.add_get('/api/trash', ui.handle_trash_list)
                app.router.add_post('/api/trash/restore', ui.handle_trash_restore)
                app.router.add_post('/api/trash/empty', ui.handle_trash_empty)
                app.router.add_get('/api/storage-stats', ui.handle_storage_stats)
                app.router.add_post('/api/cleanup-drafts', ui.handle_cleanup_drafts)
                app.router.add_get('/api/jobs', ui.handle_jobs)
                app.on_cleanup.append(ui.on_cleanup)

                async with TestClient(TestServer(app)) as cli:
                    # 1. Auto-center input image
                    r = await cli.post('/api/inputs/center', json={'image': 'offcenter.png'})
                    self.assertEqual(r.status, 200)
                    centered = await r.json()
                    self.assertTrue(centered['name'].endswith('-centered.png'))
                    self.assertEqual(centered['width'], centered['height'])
                    self.assertTrue((root / 'inputs' / centered['name']).is_file())

                    # 2. Save notes & tags on run and verify returned by /api/runs
                    r = await cli.post('/api/run-meta', json={
                        'run': 'hero-walk-1', 'note': 'Отличная походка', 'tags': ['в игру', 'финал'],
                    })
                    self.assertEqual(r.status, 200)
                    runs = await (await cli.get('/api/runs')).json()
                    fav_item = next(x for x in runs if x['name'] == 'hero-walk-1')
                    self.assertEqual(fav_item['note'], 'Отличная походка')
                    self.assertEqual(fav_item['tags'], ['в игру', 'финал'])

                    # 3. Storage stats & draft cleanup (keeps fav, moves draft to trash)
                    st = await (await cli.get('/api/storage-stats')).json()
                    self.assertEqual(st['fav_count'], 1)
                    self.assertEqual(st['drafts_count'], 1)
                    self.assertGreater(st['drafts_bytes'], 0)

                    cl = await (await cli.post('/api/cleanup-drafts', json={})).json()
                    self.assertEqual(cl['deleted_count'], 1)
                    self.assertTrue(fav_run.is_dir())
                    self.assertFalse(draft_run.exists())

                    # 4. Trash list -> restore -> soft-delete -> empty
                    tr = await (await cli.get('/api/trash')).json()
                    self.assertEqual(tr['count'], 1)
                    tid = tr['items'][0]['id']
                    self.assertEqual(tr['items'][0]['name'], 'hero-run-2')

                    res = await cli.post('/api/trash/restore', json={'id': tid})
                    self.assertEqual(res.status, 200)
                    self.assertTrue(draft_run.is_dir())
                    tr2 = await (await cli.get('/api/trash')).json()
                    self.assertEqual(tr2['count'], 0)

                    # Soft-delete via /api/run-delete and empty trash
                    dres = await (await cli.post('/api/run-delete', json={'run': 'hero-run-2'})).json()
                    self.assertTrue(dres['trash_id'])
                    self.assertFalse(draft_run.exists())
                    eres = await (await cli.post('/api/trash/empty', json={'all': True})).json()
                    self.assertEqual(eres['deleted'], 1)
                    tr3 = await (await cli.get('/api/trash')).json()
                    self.assertEqual(tr3['count'], 0)

                    # 5. Job timing & queue ETA estimation
                    ui.record_job_timing('hunyuan', 97, 60.0)
                    est = ui.estimate_job_secs('hunyuan', 97)
                    self.assertEqual(est, 60)
                    est_draft = ui.estimate_job_secs('hunyuan', 97, draft=True)
                    self.assertLess(est_draft, est)
                    with patch.dict(ui.JOBS, {'j1': {'id': 'j1', 'status': 'running', 'engine': 'hunyuan', 'length': 97, 'draft': True, 'started': 100.0}}, clear=True):
                        jlist = await (await cli.get('/api/jobs')).json()
                        self.assertEqual(jlist[0]['est_secs'], est_draft)


class SpeedupFeaturesTests(unittest.IsolatedAsyncioTestCase):
    def test_draft_workflow_scales_canvas_and_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / 'runtime/ComfyUI/input'
            inp.mkdir(parents=True)
            Image.new('RGBA', (64, 64), (200, 100, 50, 255)).save(inp / 'hero.png')
            with patch.object(generate, 'ROOT', root):
                wf_final = generate.workflow('hero.png', 'walk', 1, 'r', engine='hunyuan', draft=False)
                wf_draft = generate.workflow('hero.png', 'walk', 1, 'r', engine='hunyuan', draft=True)
                wf_wan_draft = generate.workflow('hero.png', 'walk', 1, 'r', engine='wan', draft=True)
        self.assertEqual(wf_final['20']['inputs']['width'], 480)
        self.assertEqual(wf_final['9']['inputs']['width'], 480)
        self.assertEqual(wf_final['11']['inputs']['steps'], 12)
        self.assertEqual(wf_draft['20']['inputs']['width'], 320)
        self.assertEqual(wf_draft['9']['inputs']['width'], 320)
        self.assertEqual(wf_draft['11']['inputs']['steps'], 8)
        self.assertEqual(wf_wan_draft['35']['inputs']['width'], 320)
        self.assertEqual(wf_wan_draft['40']['inputs']['steps'], 13)

    def test_wan_lightx2v_toggle_and_targeted_moe_loras(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / 'runtime/ComfyUI/input'
            inp.mkdir(parents=True)
            Image.new('RGBA', (64, 64), (200, 100, 50, 255)).save(inp / 'hero.png')

            res_on = model_mgr.toggle_wan_lightx2v(True, root=root)
            self.assertTrue(res_on['enabled'])
            self.assertEqual(res_on['model']['params']['steps'], 6)
            self.assertEqual(res_on['model']['params']['cfg'], 1.0)
            self.assertEqual(len(res_on['files_to_download']), 2)

            with patch.object(generate, 'ROOT', root):
                wf = generate.workflow('hero.png', 'walk', 7, 'r', engine='wan', model_spec=res_on['model'])
            # High-noise branch (101) gets high-noise LoRA only; low-noise branch (121) gets low-noise LoRA only
            self.assertIn('high_noise', wf['101']['inputs']['lora_name'])
            self.assertNotIn('102', wf)
            self.assertIn('low_noise', wf['121']['inputs']['lora_name'])
            self.assertNotIn('122', wf)
            self.assertEqual(wf['40']['inputs']['steps'], 6)
            self.assertEqual(wf['40']['inputs']['cfg'], 1.0)

            res_off = model_mgr.toggle_wan_lightx2v(False, root=root)
            self.assertFalse(res_off['enabled'])
            self.assertEqual(res_off['model']['params']['steps'], 20)
            self.assertEqual(res_off['model']['params']['cfg'], 4.0)
            self.assertEqual(res_off['model']['loras'], [])

    def test_fast_boot_metadata_and_size_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'hero-walk-42'
            run.mkdir()
            (run / 'frame_00001_.png').write_bytes(b'x' * 512)
            (run / '.ui-run.json').write_text(json.dumps({
                'preset': 'walk', 'seed': 42, 'image': 'hero.png', 'bg': 'green',
                'engine': 'hunyuan', 'frames': 49, 'mp4_name': 'walk_00001_.mp4',
                'size_bytes': 123456, 'draft': True, 'canvas_size': 320,
            }), encoding='utf-8')
            ui.RUN_INFO_CACHE.clear()
            ui.RUN_SIZE_CACHE.clear()
            scans = []
            orig_glob = Path.glob

            def spy_glob(self_path, pattern):
                if pattern == 'frame_*.png':
                    scans.append(self_path)
                return orig_glob(self_path, pattern)

            with patch.object(ui, 'OUTPUTS', root), patch.object(ui, 'load_registry', return_value=[]), \
                 patch.object(Path, 'glob', spy_glob):
                runs = ui.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(len(scans), 0)  # Fast-boot path avoided frame_*.png glob completely!
            self.assertEqual(runs[0]['frames'], 49)
            self.assertTrue(runs[0]['draft'])
            self.assertEqual(runs[0]['canvas_size'], 320)
            self.assertEqual(ui._dir_size_cached(run, runs[0].get('size_bytes')), 123456)

    async def test_accel_and_wan_fast_endpoints(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / '.ui-config.json'
            with patch.object(ui, 'ROOT', root), patch.object(ui, 'CONFIG_FILE', cfg_file):
                app = web.Application()
                app.router.add_get('/api/accel-status', ui.handle_accel_status)
                app.router.add_post('/api/accel/config', ui.handle_accel_config)
                app.router.add_post('/api/models/accelerate-wan', ui.handle_models_accelerate_wan)
                async with TestClient(TestServer(app)) as cli:
                    st = await (await cli.get('/api/accel-status')).json()
                    self.assertTrue(st['fast_fp16'])
                    self.assertTrue(st['cache_lru'])
                    self.assertTrue(st['sage_enabled'])

                    upd = await (await cli.post('/api/accel/config', json={'fast_fp16': False, 'cache_lru': True, 'sage_enabled': False})).json()
                    self.assertFalse(upd['fast_fp16'])
                    self.assertFalse(upd['sage_enabled'])

                    wan_on = await (await cli.post('/api/models/accelerate-wan', json={'enable': True, 'start_download': False})).json()
                    self.assertTrue(wan_on['ok'])
                    self.assertTrue(wan_on['wan_lightx2v']['enabled'])
                    self.assertEqual(wan_on['model']['params']['steps'], 6)

                    wan_off = await (await cli.post('/api/models/accelerate-wan', json={'enable': False})).json()
                    self.assertFalse(wan_off['wan_lightx2v']['enabled'])
                    self.assertEqual(wan_off['model']['params']['steps'], 20)


if __name__ == '__main__':
    unittest.main()
