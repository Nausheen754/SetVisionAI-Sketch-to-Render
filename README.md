# SetVisionAI: sketch-to-render and planning for film set design

(The code package is called `setd`; SetVisionAI is the name shown in the app.)

Turns set-design sketches into photorealistic previews with **pretrained models** (Stable Diffusion 1.5 +
pretrained ControlNets, no training needed), and adds planning tools around them: layout to 3D, safety and
budget checks, shot planning, walkthrough videos, set dressing, continuity checks, review/approval,
learning from feedback and real-time collaboration.

## 1. What is tested and what is not (read this first)

| Part | Status |
|---|---|
| Layout, 3D geometry, rasteriser (line/depth/shaded views), shots, camera paths, safety, budget, dressing, continuity, learning, export (OBJ/GLB/Blender script), MP4 + parallax, review store | **Tested** (`tests/`, CPU only, all pass) |
| Rendering with ControlNets, multi-view rendering, region editing, depth estimation, app, SketchyCOCO benchmark, training, FID/CLIP, collaboration server, LLM edits | **Written but never executed** (needs GPU, model downloads, extra packages). Expect small version-specific fixes on first run. |

## 2. Setup

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt                              # install a CUDA build of torch first if you have an NVIDIA GPU
python tests/test_core.py && python tests/test_features.py && python tests/test_ui.py   # everything should print PASS
```

Hardware: the planning features run on any laptop. Photoreal rendering wants an NVIDIA GPU with 8 GB+ and
about 10 GB of downloads (Hugging Face, first run only). No GPU? Use a free Google Colab GPU notebook or a
cloud GPU, upload this folder, run the same commands. CPU works but takes minutes per image.

### Google Colab

Open `colab_setd.ipynb` in Colab (File > Upload notebook), pick a T4 GPU, drag `setd_render.zip` (and `Scene.tar` for the dataset benchmark) into the Colab file panel, and run the cells in order. No Google Drive is used; section 7 downloads your results. The app uses `python app.py --share` to give you a public link.

### Mac (Apple Silicon or Intel)

- **Apple Silicon (M1/M2/M3/M4):** works through the GPU backend "mps"; it is picked automatically. Plain
  `pip install torch torchvision` is enough (no CUDA). Use 16 GB RAM or more if you can; on 8 GB use `--n 1`
  and a smaller `max_side`. If you see black images set `SETD_DTYPE=fp32`; if you see "operator not implemented
  for mps", run with `PYTORCH_ENABLE_MPS_FALLBACK=1`. Expect roughly a minute or more per image.
- **Intel Mac:** no GPU acceleration. Planning features run fine; use Google Colab for photoreal rendering.
- Training (`train_controlnet.py`) is not practical on a Mac; use Colab or a cloud GPU.

## 3. Run it

**A. Planning, no GPU, no downloads**
```bash
python scripts/plan_scene.py --layout examples/detective_office.json --out plan_out --suggest 4 --walkthrough
```
Writes: `safety.md`, `budget.md/json`, `dressing.md` + `layout_dressed.json`, `scene.obj/.glb/_blender.py`,
`shots/*_{shaded,lines,depth}.png`, `walkthrough_preview.mp4`, `summary.md`.

**B0. The web app (GPU)** `python app.py` (add `--share` on Colab). It opens on a Home page (navigation bar, hero with a before/after slider, feature cards, example sketches) with a ☀️/🌙 light/dark switch in the top bar (remembered in your browser). Tabs: Render (example sketches, one-click looks, draw-your-own pad,
live prompt preview, review buttons), Edit region (click two corners), History & review, Plan a set (3D viewer, safety, budget,
downloads, layout-to-sketch), Painted room (your render projected onto the room's 3D geometry, rotatable), 3D & Video (rotatable room, walk-through and dollhouse-orbit videos, AI photoreal video, 3D relief + camera-move video from any render), Learn from reviews, How to use. Errors appear under the Render button instead of a blank box.

**B. Photoreal from a sketch (GPU)**
```bash
python app.py                                  # web UI: Render / Edit region / Review / Plan / Learn tabs
python scripts/render_cli.py --sketch room.png --scene "detective office" --style noir_1940s \
       --time night --weather rain --n 4 --controlnet scribble
```
Models: `scribble` (rough sketches, default), `mlsd` (straight-line layouts), `lineart`, `canny`, `depth`.

**C. Photoreal views of a planned 3D set (GPU)**
```bash
python scripts/plan_scene.py --layout my_set.json --render                 # all shots, same seed + prompt
python scripts/plan_scene.py --layout my_set.json --walkthrough --stylize  # every frame through the model (slow, flickers)
python scripts/image_to_video.py --image render.png --out walk.mp4 --mode dolly --mesh relief.obj
```

**D0. Practice dataset, no download**
```bash
python scripts/make_synthetic_rooms.py --n 120 --out data/rooms          # random rooms: hand-style sketch + blockout + caption
python scripts/eval_pairs.py --data data/rooms --n 30 --controlnets scribble canny mlsd --no_fid
```
The reference images are flat-shaded blockouts, so this checks how well a model follows a sketch, not photorealism.

**D. Benchmark the pretrained models on SketchyCOCO (optional, real drawings)**
```bash
python scripts/prepare_sketchycoco.py --root SketchyCOCO/data/Scene --out data/sketchycoco --split val --limit 500 \
       --captions captions_val2017.json captions_train2017.json
python scripts/eval_sketchycoco.py --data data/sketchycoco --n 100 --controlnets scribble canny mlsd
```
Download the scene-level data from the Google Drive link in https://github.com/sysu-imsl/SketchyCOCO (one `.tar` file; the A/B/C parts are only the Baidu mirror). The Colab notebook downloads it for you.
It is everyday COCO scenes, so it measures sketch-following, not set-design quality.

**E. Collaboration server**
```bash
pip install fastapi uvicorn
STORE_DIR=store uvicorn setd.collab_server:app --host 0.0.0.0 --port 8000
```
REST for versions/comments/status plus a WebSocket (`/ws`) that notifies every client within about a second of
any change. It has **no login**; run it only behind your studio VPN or an authenticating proxy.

**F. Optional**: LLM text edits (`pip install anthropic`, set `ANTHROPIC_API_KEY`, optional `SETD_LLM_MODEL`);
click-to-select regions (`pip install segment-anything`, pass `--sam checkpoint.pth` to `app.py`);
fine-tuning (`scripts/make_pairs.py` then `scripts/train_controlnet.py`, only if pretrained quality is not enough).

## 4. Layout file (the "sketch to 3D" input)

A small JSON (see `examples/detective_office.json`): room `width/depth/height` in metres, `openings` (doors/windows
on walls south/east/north/west with `offset`, `width`, `height`, `sill`), `objects` (centre `x,y`, size `w,d,h`,
`z`, `rot`, `kind`, `material`, `acquire` build/buy/rent, optional `cost`), `people`, optional `cameras` and
`walkthrough` waypoints. x runs along the width, y along the depth, z is up; (0,0) is the south-west corner.
Turning a hand sketch into this file is **manual** today (or use `estimate_depth` + `relief_obj` for a quick 2.5D mesh).

## 5. Feature map

| Feature | Where | Notes |
|---|---|---|
| Sketch to render, variations, strictness | `renderer.py`, `app.py` | pretrained ControlNets |
| Region editing | `region_edit.py` | SD inpainting; SAM optional |
| Style/mood/time/weather, script parsing, text edits | `presets.py`, `llm.py` | LLM optional, keyword fallback |
| Sketch to 3D | `layout.py`, `geometry3d.py`, `depth3d.py` | layout JSON route + depth relief route |
| Multi-view consistency | `multiview.py` | shared 3D geometry + seed + IP-Adapter reference; appearance only approximately consistent |
| Camera and shot planning | `camera.py` | lens/FOV, framing distance, wide/medium/close/top shots, actor visibility |
| 3D viewer and video in the app | `ui.py` (3D & Video tab), `camera.py`, `video.py`, `depth3d.py` | room model + walk-through/orbit videos need no GPU; AI-photoreal frames need the GPU; render-to-3D relief downloads a small depth model; videos are re-encoded with ffmpeg when installed (Colab has it; Mac: `brew install ffmpeg`) |
| Video walkthroughs | `camera.py`, `video.py`, `plan_scene.py` | preview always; photoreal per frame (flicker) or 2.5D parallax |
| Character and scale placement | `layout.py`, `camera.py`, `safety.py` | person proxies, sightlines, door head clearance |
| Set-dressing suggestions | `dressing.py` | small catalogue, collision-aware auto placement; extend it |
| Continuity checks | `continuity.py` | palette/brightness, spec diff, prop moved/added/removed |
| Safety checks | `safety.py` | heuristics only, not code compliance |
| Budget estimates | `budget.py` | placeholder prices; supply your own |
| Export | `export.py` | OBJ, GLB, Blender script (Unreal: import GLB/OBJ, use scale 100 for cm; SketchUp: OBJ import, check your version) |
| Painted room | `texturing.py`, `ui.py` | projects a render onto the layout from the camera it was made with; looks right near that view, plain colour where the camera saw nothing |
| Home page and light/dark theme | `home.py`, `ui.py` | plain HTML/CSS with small inline handlers; the theme switch toggles Gradio's own `dark` class; nav links and cards click the matching tab |
| Detailed sketches | `geometry3d.py` (`object_parts`, wall details), `synth.py` | chairs have legs, shelves boards, beds pillows; windows have bars, doors frames, rooms baseboards, pictures, pendant lamps; clean pen-line style (`--messy` for rough ones) |
| Real-time collaboration | `collab_server.py`, `history.py` | file-locked store + WebSocket notifications |
| Learning from feedback | `learning.py` | approval-rate model over settings; needs approvals recorded in the Review tab |

## 6. Known limits

- Layouts are boxes: previews are blockouts, and photoreal results come from the diffusion model, not from modelled assets.
- Multi-view and video outputs are geometrically consistent but can drift in texture and lighting.
- Safety thresholds and all prices are placeholders; do not rely on them for real builds.
- The learning model is simple and needs dozens of approve/reject decisions before it says anything useful.
- SketchyCOCO licensing: photos follow Flickr terms; check all dataset and model licences before commercial use.

## 7. Your to-do list

1. Run the tests, then `plan_scene.py` (no GPU needed) to see the planning outputs.
2. Get a GPU (own machine, Colab or cloud), install requirements, run `python app.py`, and fix any version errors.
3. Download SketchyCOCO, run the two scripts in section 3D, and choose the default ControlNet.
4. Collect real set photos and designer sketches (with permission) and re-run the benchmark on them.
5. Replace placeholder prices (`--prices prices.json`) and review safety thresholds with a safety officer.
6. Extend the dressing catalogue with your own props and styles.
7. Run a user study with set designers or film students (realism, usefulness, approval rate).
8. Only if quality is short: fine-tune with `make_pairs.py` + `train_controlnet.py`.
9. Secure the collaboration server before exposing it to a network.

## 8. Troubleshooting

- *Hugging Face id not found*: edit `CONTROLNETS`/`BASE` in `setd/renderer.py` (repos get renamed).
- *CUDA out of memory*: lower `--size`/`max_side`, set `n` to 1, close other GPU programs.
- *MP4 write fails*: your OpenCV build lacks an MP4 encoder; `pip install opencv-python` (not headless) or convert frames with ffmpeg.
- *`ip_adapter` errors*: upgrade diffusers; or call `render_views(..., reference=False)`.

## 9. Deploying

See `deploy/` and the `Dockerfile`. Quick demo: `python app.py --share`. Hugging Face Space: copy the project into a Space and use
`deploy/spaces_README.md` as its `README.md`, then pick GPU hardware. Your own GPU server: `docker build -t setd .` then
`docker run --gpus all -p 7860:7860 -v setd_models:/models -v setd_store:/app/store -e SETD_AUTH=studio:change-me setd`,
or run `app.py` under `deploy/setd.service` behind `deploy/Caddyfile` (HTTPS). Always set a login (`--auth`) or keep it on a private network.
These deployment files were written but not tested (no Docker or GPU where they were made).


## 5. Walk through a sketch in 3D (new)

`setd/walkable.py` + `setd/viewer.py`, tab **🚶 Walk through**, or `python scripts/walk_cli.py --image sketch.png --sketch --scene "victorian parlor"`.

Sketch → ControlNet render → Depth Anything → SAM cuts out each object (CLIP names it) → a layered scene: the background with
the objects removed and filled in behind them, plus each object as a closed solid (front from depth, guessed back and sides) →
one `.glb` (a named node per element) and a self-contained `.html` viewer (walk with WASD / drag, click an element, Inspect / Fly to / Only this / Hide).

Tested on CPU: element selection, scene building, GLB structure, viewer script syntax (`tests/test_walkable.py`).
**Not tested:** SAM/CLIP/Depth on real images, and the viewer inside a real browser (no GPU, network or browser was available). Expect small fixes on first run.
Limits: one picture only, so backs of objects and the space behind them are guessed; walk a few metres, not across the room.
No fine-tuning is involved: it uses the pretrained models. Hand-drawn scans are now flattened and de-speckled before they reach the ControlNet (`sketch.clean_scan`).

## 6. Director tab (new)

| Feature | Where | Status |
|---|---|---|
| AI Director Assistant (plain-words changes: several at once, "add X" phrases, lighting, angle, mood) | Director tab 1, `setd/director.py` | rules work offline; set `ANTHROPIC_API_KEY` for the LLM to read the note first |
| Sketch intelligence (objects + left/centre/right, foreground/background, size; feeds the prompt) | Director tab 2, `setd/sketch_intel.py` | logic tested; SAM/CLIP/depth on real pictures untested |
| Cinematic lighting (12 setups) | Director tab (dropdown), `presets.LIGHTING` | prompt wording |
| Camera-angle generation | Director tab 3, `setd/angles.py` (real viewpoints from one render, small moves) + wording presets `presets.ANGLES` | warping tested; quality on real renders untested |
| Scene and mood (9 new moods: horror, thriller, melancholic, joyful, ominous, serene, dreamlike, epic, lonely) | `presets.MOODS`, mood board in Director tab 4 | prompt wording |
| Multi-version comparison | History tab > Compare (side by side + settings that differ + colour/brightness shift) | tested |
| Continuity | History tab > continuity of all approved shots (`setd/continuity.py`) | tested |
| Approval management (several reviewers, N approvals needed, audit trail, `in_review` status) | History tab > Director sign-off, `VersionStore.sign_off` | tested |

Not tested: the app in real Gradio and any GPU/model step (tests use a fake Gradio and fake renderer).

## 7. Night and dusk look (new)

Stable Diffusion tends to paint bright daylight in any sketched window. For Time = night or dusk, `setd/nightgrade.py`
(plain OpenCV, no model) repaints large bright colourless areas (window glare) as night sky and gently darkens and cools
the rest, sparing small warm lights (lamps, candles). The prompt also puts the time of day first and adds daylight words
to the negative prompt (`presets.RenderSpec.negative`). Set `SETD_NO_GRADE=1` to switch the repaint off. Tested on CPU with
synthetic images (`tests/test_nightgrade.py`); not yet judged on real renders.

## Matching the 3D room to your sketch

*3D & Video → Build 3D model* first guesses the room from the render, then corrects the guess against **your original
sketch** (`setd/sketch_fit.py`): the room is drawn from the render's camera, compared with your lines, and the room size,
field of view and each prop's position and size are adjusted until the two drawings agree. Props that are not in your drawing
are dropped. The check picture under the model shows your sketch in orange and the model in blue. Needs the sketch to be in
the Render tab; without it the model is the uncorrected guess.
