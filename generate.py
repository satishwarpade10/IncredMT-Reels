"""IncredMT Marathi reel generator — local neural presenter, no paid APIs.
Install SadTalker and its checkpoints in a separate Python environment:
https://github.com/OpenTalker/SadTalker#installation
Set SADTALKER_DIR (repository path) and SADTALKER_PYTHON (its Python executable).
Normal: python generate.py --day 1
Short test (does not need other branding assets or TTS):
  python generate.py --test-audio sample.wav --photo assets/presenter.jpg
CPU is supported by SadTalker but can be very slow; add --avatar-cpu to force it.
--preview is a silent layout check, never a finished talking video.
Existing Indic Parler-TTS dependencies and assets are still required for full reels.
"""
import argparse, json, os, math, re, subprocess, tempfile, shutil, wave, sys, gc
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter, features

ROOT = Path(__file__).resolve().parent; A = ROOT / 'assets'
W, H, FPS = 1080, 1920, 25
BRAND_S, OUTRO_S = 1.6, 2.4
NAVY = (7, 20, 35); TEAL = (39, 224, 185); WHITE = (241, 247, 254); MUTED = (171, 198, 215); GOLD = (255, 220, 111); RED = (244, 107, 115)
FREG = Path(os.getenv('FONT_REG', '/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf'))
FBOLD = Path(os.getenv('FONT_BOLD', '/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf'))
LATIN = Path(os.getenv('LATIN_FONT', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
SPONSOR = os.getenv('SPONSOR_NAME', '').strip()          # optional: set repo variable SPONSOR_NAME
COVER_BAKED_LOGO = os.getenv('COVER_BAKED_LOGO', '0') == '1'  # set 1 only if the logo inside the photo differs from assets/logo.jpg

OFFER = 'पहिले तीस दिवस फक्त नव्याण्णव रुपये. त्यानंतर नियमित सदस्यत्व शुल्क लागू. अधिक माहितीसाठी भेट द्या, इन्क्रेड एम टी डॉट कॉम.'
RISK = 'शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे. गुंतवणुकीपूर्वी स्वतः अभ्यास करा.'


def run(*a): subprocess.run([str(x) for x in a], check=True)
def probe(p): return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)]))
@lru_cache(maxsize=200)
def font(size, b=True, latin=False): return ImageFont.truetype(str(LATIN if latin else FBOLD if b else FREG), size, layout_engine=ImageFont.Layout.RAQM)
def ease(v): v = max(0, min(1, v)); return 1 - (1 - v) ** 3
def runs(s, latin=False):
    if latin or not re.search('[A-Za-z]', s): return [(s, latin)]
    out, pos = [], 0
    for m in re.finditer('[A-Za-z]+', s):
        if m.start() > pos: out.append((s[pos:m.start()], False))
        out.append((m.group(), True)); pos = m.end()
    return out + ([(s[pos:], False)] if pos < len(s) else [])
def tlen(d, s, size, b=True, latin=False): return sum(d.textlength(t, font=font(size, b, l)) for t, l in runs(s, latin))
def dtext(d, x, y, s, size, color, b=True, latin=False, anchor='lm'):
    # x = left edge; y = vertical middle. Devanagari and Latin runs are drawn from one shared baseline.
    mixed = len(runs(s, latin)) > 1
    for t, l in runs(s, latin):
        if mixed: d.text((x, y + size * .33), t, font=font(size, b, l), fill=color, anchor='ls')
        else: d.text((x, y), t, font=font(size, b, l), fill=color, anchor=anchor)
        x += d.textlength(t, font=font(size, b, l))
def text(d, s, x, y, size=48, color=WHITE, latin=False, maxw=None, anchor='mm', b=True):
    while maxw and tlen(d, s, size, b, latin) > maxw and size > 18: size -= 2
    w = tlen(d, s, size, b, latin); dtext(d, x - w / 2 if anchor[0] == 'm' else x - w if anchor[0] == 'r' else x, y, s, size, color, b, latin)
def panel(d, box, fill=(13, 35, 52), outline=(36, 80, 91), r=28, w=3): d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=w)
def circ(img, size):
    a = ImageOps.fit(img.convert('RGB'), (size, size), Image.Resampling.LANCZOS)
    m = Image.new('L', (size, size), 0); ImageDraw.Draw(m).ellipse((0, 0, size - 1, size - 1), fill=255); return a, m

# ---------- local neural avatar (one continuous shot per reel) ----------
def avatar_config():
    repo = Path(os.environ.get('SADTALKER_DIR', str(ROOT / 'SadTalker'))).expanduser().resolve()
    py = os.environ.get('SADTALKER_PYTHON', sys.executable)
    if not (repo / 'inference.py').is_file():
        raise RuntimeError('Free local SadTalker is not installed. Follow https://github.com/OpenTalker/SadTalker#installation and set SADTALKER_DIR and SADTALKER_PYTHON. No paid API is used.')
    if not (repo / 'checkpoints').is_dir():
        raise RuntimeError('SadTalker checkpoints missing. Download them using the official installation instructions.')
    if os.path.sep in py or (os.path.altsep and os.path.altsep in py):
        # Do NOT resolve symlinks: venv/bin/python often links to the base interpreter.
        py = os.path.abspath(os.path.expanduser(py))
    py = shutil.which(py)
    if not py:
        raise RuntimeError('SadTalker Python executable not found; check SADTALKER_PYTHON.')
    return repo, py


def neural_avatar(photo, audio, dest, cpu=False, size=512):
    repo, py = avatar_config()
    photo, audio, dest = map(lambda x: Path(x).resolve(), (photo, audio, dest))
    if not photo.is_file() or not audio.is_file():
        raise RuntimeError('Presenter photo or narration audio is missing.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='avatar_', dir=dest.parent) as tmp:
        tmp = Path(tmp)
        results = tmp / 'results'; results.mkdir()
        # SadTalker expects a regular mono WAV; keep original audio for final mux.
        wav = tmp / 'speech.wav'
        run('ffmpeg', '-y', '-v', 'error', '-i', audio, '-ar', '16000', '-ac', '1', wav)
        cmd = [py, str(repo / 'inference.py'), '--source_image', str(photo),
               '--driven_audio', str(wav), '--result_dir', str(results),
               '--checkpoint_dir', str(repo / 'checkpoints'), '--preprocess', 'full',
               '--still', '--size', str(size), '--batch_size', '1', '--expression_scale', '1.0']
        if cpu: cmd.append('--cpu')
        print(f'Rendering free local neural avatar using {py}', flush=True)
        env = os.environ.copy()
        # Avoid inherited environment settings that can bypass the virtualenv.
        env.pop('PYTHONHOME', None)
        env.pop('PYTHONPATH', None)
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        run_log = dest.parent / 'sadtalker.log'
        with run_log.open('a', encoding='utf-8') as log:
            log.write(f'\nInterpreter: {py}\nRepository: {repo}\n')
            log.flush()
            with subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                  errors='replace', bufsize=1) as proc:
                from collections import deque
                tail = deque(maxlen=35)
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line); log.flush(); tail.append(line)
                status = proc.wait()
            if status:
                raise RuntimeError(f'SadTalker exited with {status}. See {run_log}.\nLast output:\n' + ''.join(tail))
        videos = sorted(results.glob('*.mp4'))
        if len(videos) != 1 or videos[0].stat().st_size == 0:
            raise RuntimeError('SadTalker did not produce a final MP4. Check its output above; no artificial mouth fallback will be used.')
        duration = probe(audio)
        if duration <= 0 or probe(videos[0]) < duration - 0.5:
            raise RuntimeError('Avatar output is shorter than the narration; refusing to export an incomplete video.')
        # Retain the original narration, normalize playback format and frame rate.
        run('ffmpeg', '-y', '-v', 'error', '-i', videos[0], '-i', audio,
            '-map', '0:v:0', '-map', '1:a:0', '-vf',
            f'fps={FPS},tpad=stop_mode=clone:stop_duration=0.5,scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-t', str(duration), '-c:v', 'libx264', '-preset', 'fast', '-crf', '19',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', dest)
    return dest


def short_test(args):
    photo = args.photo or A / 'presenter.jpg'
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / 'test.wav'
        run('ffmpeg', '-y', '-v', 'error', '-i', args.test_audio, '-t', str(args.test_seconds), '-ar', '24000', '-ac', '1', audio)
        dest = args.out / 'IncredMT_Avatar_TEST.mp4'
        neural_avatar(photo, audio, dest, args.avatar_cpu, args.avatar_size)
        print(f'Test MP4: {dest} ({probe(dest):.2f}s). Review lip-sync and face quality before full reels.', flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--day', type=int)
    modes.add_argument('--test-audio', type=Path)
    p.add_argument('--preview', action='store_true')
    p.add_argument('--out', type=Path, default=ROOT / 'out')
    p.add_argument('--photo', type=Path, help='Override presenter image for short test only')
    p.add_argument('--test-seconds', type=float, default=8.0)
    p.add_argument('--avatar-cpu', action='store_true')
    p.add_argument('--avatar-size', type=int, choices=[256,512], default=512)
    a = p.parse_args()
    if a.day is not None and not 1 <= a.day <= 30: p.error('day must be 1-30')
    if not 0 < a.test_seconds <= 15: p.error('test-seconds must be >0 and <=15')
    if a.test_audio and a.preview: p.error('--preview is only for full reel layout')
    if a.day is not None and a.photo: p.error('--photo is for test mode; full reels use assets/presenter.jpg')
    return a


# Dispatch standalone test before loading any full-reel assets.
ARGS = cli() if __name__ == '__main__' else None
if ARGS and ARGS.test_audio:
    short_test(ARGS)
    sys.exit(0)
if ARGS and not ARGS.preview:
    avatar_config()

# ---------- assets ----------
logo = Image.open(A / 'logo.jpg').convert('RGB')
ref = Image.open(A / 'dashboard_reference.png').convert('RGB'); rw, rh = ref.size
dashboard = ref.crop((int(.03 * rw), int(.425 * rh), int(.60 * rw), int(.80 * rh)))
portrait = Image.open(A / 'presenter.jpg').convert('RGB')
sponsor_img = Image.open(A / 'sponsor.png').convert('RGBA') if (A / 'sponsor.png').is_file() else None

Y, X = np.ogrid[:H, :W]
g1 = np.exp(-(((X - 960) / 620) ** 2 + ((Y - 290) / 570) ** 2)); g2 = np.exp(-(((X - 85) / 510) ** 2 + ((Y - 1530) / 520) ** 2))
arr = np.zeros((H, W, 3), dtype=np.uint8)
for i, (b, c, e) in enumerate(zip((5, 13, 28), (5, 26, 40), (0, 25, 22))): arr[:, :, i] = np.clip(b + c * g1 + e * g2, 0, 255).astype('uint8')
hero_bg = Image.fromarray(arr); del arr, g1, g2, X, Y

# ---------- presenter photo layer ----------
# Landmarks are measured on the 936x1024 studio photo (fractions of it are used, so a same-framing photo of any size works).
S = W / portrait.width; FX = portrait.width / 936; FY = portrait.height / 1024
CROP_H = round(800 * FY)                       # keep head + chest; hands are hidden behind the lower-third
PH_Y = 100
base = portrait.crop((0, 0, portrait.width, CROP_H)).resize((W, round(CROP_H * S)), Image.Resampling.LANCZOS)
base = base.filter(ImageFilter.UnsharpMask(radius=1.4, percent=70, threshold=2)); PH_H = base.height
# Keep the original framing; the neural engine supplies face motion, not drawn lips.
def P(x, y): return x * FX * S, y * FY * S

def presenter_frame(frame=None):
    im = base.copy() if frame is None else frame.copy()
    if COVER_BAKED_LOGO:
        cx, cy = P(758, 144); r = int(P(139, 0)[0]); a, m = circ(logo, 2 * r)
        im.paste(a, (int(cx-r), int(cy-r)), m)
    return im


def avatar_frames(video):
    # SadTalker full mode preserves the source composition. Normalize to the same
    # source aspect before cropping the existing head/chest region.
    full_h = round(portrait.height * S)
    vf = f'fps={FPS},scale={W}:{full_h},crop={W}:{PH_H}:0:0,tpad=stop_mode=clone:stop_duration=0.12'
    proc = subprocess.Popen(['ffmpeg','-v','error','-i',str(video),'-an','-vf',vf,
                             '-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE)
    nbytes = W * PH_H * 3
    try:
        while True:
            b = proc.stdout.read(nbytes)
            if not b: break
            if len(b) != nbytes: raise RuntimeError('Incomplete decoded avatar frame')
            yield Image.frombytes('RGB',(W,PH_H),b)
        if proc.wait(): raise RuntimeError('Avatar video decoding failed')
    finally:
        proc.stdout.close()
        if proc.poll() is None: proc.terminate(); proc.wait()

# ---------- audio levels for approximate phrase caption timing ----------
def audio_levels(wav, frames):
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(wav),'-f','s16le','-ac','1','-ar','16000','-'])
    x = np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768
    rms = np.zeros(frames)
    for j in range(frames):
        c = int((j+.5)/FPS*16000); seg=x[max(0,c-320):c+320]
        if len(seg): rms[j] = math.sqrt(float(np.mean(seg**2)))
    return rms

def word_edges(words, rms):
    act = np.where(rms > .08 * max(rms.max(), 1e-6))[0]
    a, b = (act[0], act[-1] + 1) if len(act) else (0, len(rms))
    cum = np.cumsum(rms[a:b] + 1e-4); cum = np.concatenate([[0], cum / cum[-1]]); times = np.arange(a, b + 1) / FPS
    wl = np.array([len(w) + 1 for w in words], float); frac = np.concatenate([[0], np.cumsum(wl) / wl.sum()])
    return np.interp(frac, cum, times)

CAP = {}
def prep_caption(scene, s):
    words = s.split(); d = ImageDraw.Draw(Image.new('RGB', (1, 1))); lines, line = [], []
    for i in range(len(words)):
        if line and tlen(d, ' '.join(words[j] for j in line + [i]), 54) > 900: lines.append(line); line = [i]
        else: line.append(i)
    if line: lines.append(line)
    CAP[scene] = (words, [lines[k:k + 2] for k in range(0, len(lines), 2)])
@lru_cache(maxsize=64)
def caption_img(scene, ci, active):
    words, chunks = CAP[scene]; im = Image.new('RGBA', (W, 170), (0, 0, 0, 0)); d = ImageDraw.Draw(im); lines = chunks[ci]; sp = tlen(d, ' ', 54)
    for li, line in enumerate(lines):
        y = (46 + li * 80) if len(lines) == 2 else 85
        x = (W - (sum(tlen(d, words[i], 54) for i in line) + sp * (len(line) - 1))) / 2
        for i in line:
            col = WHITE if active == -1 else TEAL if i == active else WHITE if i < active else (176, 196, 211)
            dtext(d, x + 2, y + 3, words[i], 54, (0, 0, 0, 190)); dtext(d, x, y, words[i], 54, col); x += tlen(d, words[i], 54) + sp
    return im

# ---------- static layers ----------
CARD = (70, 1235, 1010, 1500); CAP_Y = 1045
def build_static():
    im = hero_bg.copy(); d = ImageDraw.Draw(im)
    for x in range(0, W, 108): d.line((x, 1030, x, H), fill=(14, 34, 47), width=1)
    for y in range(1080, H, 108): d.line((0, y, W, y), fill=(14, 34, 47), width=1)
    panel(d, (110, 1522, 970, 1607), fill=(10, 47, 48), outline=(40, 178, 157), r=42); text(d, 'www.incredmt.com', W // 2, 1565, 50, TEAL, True)
    text(d, 'शैक्षणिक माहिती. गुंतवणूक सल्ला नाही. शेअर बाजार जोखमीच्या अधीन.', W // 2, 1668, 27, (120, 150, 168), maxw=900, b=False)
    return im
STATIC = build_static()

def build_overlay():
    oh = 260; y0 = PH_Y + PH_H - oh; strip = hero_bg.crop((0, y0, W, y0 + oh)).convert('RGBA')
    strip.putalpha(Image.fromarray((np.clip((np.arange(oh) - 40) / (oh - 70), 0, 1) ** 1.3 * 255).astype('uint8')[:, None].repeat(W, 1)))
    d = ImageDraw.Draw(strip); by = oh - 118
    d.rounded_rectangle((50, by, 745, by + 92), radius=20, fill=(8, 38, 50, 235), outline=(40, 178, 157, 255), width=2); d.rounded_rectangle((50, by, 62, by + 92), radius=6, fill=TEAL)
    text(d, 'IncredMT AI Presenter', 86, by + 30, 36, WHITE, True, anchor='lm')
    text(d, 'AI-generated | शैक्षणिक माहिती, गुंतवणूक सल्ला नाही', 86, by + 67, 24, MUTED, maxw=640, anchor='lm', b=False)
    if sponsor_img or SPONSOR:
        d.rounded_rectangle((765, by, 1030, by + 92), radius=20, fill=(8, 38, 50, 235), outline=(60, 100, 112, 255), width=2)
        text(d, 'In association with', 897, by + 20, 21, MUTED, True, maxw=235)
        if sponsor_img: s_ = ImageOps.contain(sponsor_img, (225, 52), Image.Resampling.LANCZOS); strip.paste(s_, (897 - s_.width // 2, by + 32 + (52 - s_.height) // 2), s_)
        else: text(d, SPONSOR, 897, by + 61, 32, WHITE, True, maxw=235)
    return strip, y0
OVER, OVER_Y = build_overlay()
# ---------- cards ----------
def chart(d, t, mode, b=CARD):
    x0, y0, x1, y1 = b; panel(d, b, fill=(7, 25, 40), r=25); left, right, top, bot = x0 + 30, x1 - 30, y0 + 25, y1 - 28
    for i in range(1, 4): yy = top + (bot - top) * i / 4; d.line((left, yy, right, yy), fill=(24, 54, 66), width=2)
    n = 18; xs = [left + 20 + (right - left - 40) * i / (n - 1) for i in range(n)]
    ys = [bot - (bot - top) * (.5 + .13 * math.sin(i * .82) + .08 * math.cos(i * 1.79) + .05 * math.sin(i * .27)) for i in range(n)]; cnt = min(n, max(2, int(2 + t * 6)))
    if mode == 'rsi':
        for fr in (.3, .7): yy = bot - (bot - top) * fr; d.line((left, yy, right, yy), fill=(124, 119, 66), width=2)
        d.line(list(zip(xs[:cnt], ys[:cnt])), fill=TEAL, width=6); return
    if mode == 'support':
        for yy in (top + 35, bot - 35): d.line((left, yy, right, yy), fill=GOLD, width=3)
    if mode == 'ma': d.line(list(zip(xs[:cnt], [sum(ys[max(0, i - 3):i + 1]) / len(ys[max(0, i - 3):i + 1]) for i in range(cnt)])), fill=GOLD, width=6)
    for i in range(cnt):
        x, y = xs[i], ys[i]; h = 10 + (i * 17) % 25; col = TEAL if i % 4 in (0, 2, 3) else RED
        d.line((x, y - h * .8, x, y + h * .8), fill=col, width=3); d.rounded_rectangle((x - 10, y - h / 2, x + 10, y + h / 2), radius=3, fill=col)
        if mode == 'volume': hh = 10 + (i * 19) % 40; d.rectangle((x - 9, bot - hh, x + 9, bot), fill=col)
DIAG = {3: ('नफा', 'कर्ज', 'किंमत'), 4: ('शेअरची किंमत', '÷', 'प्रति शेअर नफा'), 7: ('डेटा', 'सुविधा', 'शुल्क'), 11: ('योजना', 'शिस्त', 'जोखीम'), 12: ('शेअरची किंमत', '×', 'एकूण शेअर्स'), 13: ('जोखीम', 'भांडवल', 'नियोजन'),
        15: ('लाभांश', '÷', 'शेअरची किंमत × 100'), 17: ('किंमत', '≠', 'मूल्य'), 18: ('माहिती', 'पडताळणी', 'अभ्यास'), 20: ('एकूण कर्ज', '÷', 'भागधारकांचे भांडवल'), 21: ('क्षेत्र A', 'क्षेत्र B', 'क्षेत्र C'),
        22: ('माहिती पहा', 'निकष लावा', 'पुनर्तपासणी'), 23: ('अभ्यास', 'निरीक्षण', 'शिस्त'), 24: ('निव्वळ नफा', '÷', 'एकूण शेअर्स'), 28: ('प्रश्न', 'अभ्यास', 'पडताळणी'), 29: ('माहिती', 'विश्लेषण', 'पुनरावलोकन')}
def diagram(d, parts, t):
    x0, y0, x1, y1 = CARD; ops = parts[1] in ('÷', '×', '≠')
    spots = [(70, 400), (680, 1010)] if ops else [(70, 350), (400, 680), (730, 1010)]
    for j, (a, b) in enumerate(spots):
        v = ease((t - j * .26) / .6)
        if v > 0: yy = int((1 - v) * 40); panel(d, (a, y0 + 25 + yy, b, y1 - 25 + yy), fill=(12, 41, 54), outline=TEAL if j == 1 else (38, 76, 90), r=26); text(d, parts[2 if ops and j else j], (a + b) // 2, (y0 + y1) // 2 + yy, 46, WHITE, maxw=b - a - 30)
    if ops and ease((t - .3) / .5) > 0: d.ellipse((540 - 52, (y0 + y1) // 2 - 52, 540 + 52, (y0 + y1) // 2 + 52), fill=(16, 70, 65), outline=TEAL, width=3); text(d, parts[1], 540, (y0 + y1) // 2 - 4, 66, GOLD, True)
def dash_card(im, d, t):
    x0, y0, x1, y1 = CARD; panel(d, CARD); a = ImageOps.contain(dashboard, (360, y1 - y0 - 30), Image.Resampling.LANCZOS); im.paste(a, (x0 + 22, y0 + (y1 - y0 - a.height) // 2)); d = ImageDraw.Draw(im)
    for i, (s_, m_) in enumerate((('FILTER', 'निकष निवडा'), ('SCREEN', 'स्टॉक्स तपासा'), ('SHORTLIST', 'यादी बनवा'))):
        v = ease((t - i * .3) / .5)
        if v > 0:
            yy = y0 + 22 + i * 74; xa = x0 + 410; d.rounded_rectangle((xa, yy, x1 - 22, yy + 64), radius=20, fill=(16, 70, 65) if i == 2 else (18, 42, 58), outline=TEAL if i == 2 else (45, 92, 102), width=2)
            text(d, f'{i + 1}', xa + 34, yy + 32, 30, TEAL, True); text(d, s_, xa + 70, yy + 32, 28, WHITE, True, anchor='lm'); text(d, m_, x1 - 40, yy + 32, 26, MUTED, anchor='rm', b=False, maxw=200)
def offer_card(d, t):
    x0, y0, x1, y1 = CARD; gold = (255, int(202 + 30 * (.5 + .5 * math.sin(t * 2.4))), 110); panel(d, CARD, fill=(9, 54, 48), outline=gold, r=40)
    text(d, '₹99', 275, (y0 + y1) // 2 - 6 + int(8 * (1 - ease(t / .6))), 150, GOLD, True)
    text(d, 'नवीन सदस्यांसाठी विशेष ऑफर', 740, y0 + 52, 32, TEAL, maxw=430); d.rounded_rectangle((545, y0 + 85, 935, y0 + 150), radius=24, fill=(37, 224, 179)); text(d, 'पहिले 30 दिवस', 740, y0 + 118, 44, (5, 32, 32))
    text(d, 'त्यानंतर नियमित शुल्क लागू. अटी वेबसाइटवर.', 740, y0 + 190, 26, WHITE, maxw=430, b=False)
def risk_card(d, t):
    x0, y0, x1, y1 = CARD; panel(d, CARD, fill=(14, 29, 43), outline=(120, 100, 57)); cy = (y0 + y1) // 2
    d.polygon([(190, cy - 62), (130, cy + 42), (250, cy + 42)], fill=GOLD); d.text((190, cy + 8), '!', font=font(56, True, True), fill=NAVY, anchor='mm')
    text(d, 'MARKET RISK WARNING', 625, cy - 40, 42, GOLD, True, maxw=640); text(d, 'गुंतवणुकीपूर्वी स्वतः अभ्यास करा.', 625, cy + 28, 38, WHITE, maxw=640)

def compose(row, i, t, dur, frame, st):
    im = STATIC.copy(); im.paste(presenter_frame(frame), (0, PH_Y)); im.paste(OVER, (0, OVER_Y), OVER)
    words, chunks = CAP[i]; edges = st['edges']; wi = int(np.clip(np.searchsorted(edges, t, side='right') - 1, 0, len(words) - 1))
    ci = next(k for k, ch in enumerate(chunks) if any(wi in ln for ln in ch)); im.paste(caption_img(i, ci, -1), (0, CAP_Y), caption_img(i, ci, -1))
    d = ImageDraw.Draw(im); day = row['day']
    if i == 0: chart(d, t, 'candles'); text(d, 'प्रातिनिधिक चार्ट', 940, CARD[1] + 24, 22, MUTED, maxw=200, b=False)
    elif i == 1:
        if day in (1, 2, 8, 14, 26, 30): dash_card(im, d, t)
        elif day in (5, 6, 9, 10, 16, 19, 25, 27): chart(d, t, {5: 'rsi', 6: 'support', 9: 'volume', 10: 'ma'}.get(day, 'candles'))
        else: diagram(d, DIAG.get(day, ('माहिती', 'अभ्यास', 'पडताळणी')), t)
    elif i == 2: offer_card(d, t)
    else: risk_card(d, t)
    return im

def brand_frame(t):
    im = hero_bg.copy(); d = ImageDraw.Draw(im); k = ease(t / .8); size = int(620 + 100 * k); cx, cy = W // 2, 850
    for j in range(9, 0, -1): r = size // 2 + 18 + j * 9; d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(9 + j, 34 + int((10 - j) * 5), 47 + int((10 - j) * 6)), width=3)
    a, m = circ(logo, size); im.paste(a, (cx - size // 2, cy - size // 2), m); text(ImageDraw.Draw(im), 'www.incredmt.com', W // 2, 1420, 49, TEAL, True); return im
def outro_frame(t):
    im = hero_bg.copy(); d = ImageDraw.Draw(im); a, m = circ(logo, int(440 + 40 * ease(t / .8))); im.paste(a, ((W - a.width) // 2, 520 - a.height // 2 + 100), m); d = ImageDraw.Draw(im)
    text(d, 'www.incredmt.com', W // 2, 1010, 60, TEAL, True); text(d, 'अशाच माहितीसाठी फॉलो करा', W // 2, 1110, 44, WHITE); text(d, 'शैक्षणिक माहिती. गुंतवणूक सल्ला नाही.', W // 2, 1190, 30, MUTED, b=False)
    if sponsor_img or SPONSOR:
        text(d, 'In association with', W // 2, 1330, 28, MUTED, True)
        if sponsor_img: s_ = ImageOps.contain(sponsor_img, (460, 130), Image.Resampling.LANCZOS); im.paste(s_, ((W - s_.width) // 2, 1380), s_)
        else: text(d, SPONSOR, W // 2, 1420, 54, WHITE, True, maxw=800)
    return im

# ---------- voice ----------
def synth_setup():
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    torch.set_num_threads(min(4, os.cpu_count() or 2)); torch.manual_seed(42)
    mid = 'ai4bharat/indic-parler-tts'; tok_ = os.getenv('HF_TOKEN') or None; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ParlerTTSForConditionalGeneration.from_pretrained(mid, token=tok_).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(mid, token=tok_); desc = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path, token=tok_)
    style = desc("Sunita speaks in natural, friendly conversational Marathi, like a confident teacher talking to one viewer. Warm, expressive tone with natural rhythm and small pauses, moderate speed, very clear studio audio, very close recording, no background noise.", return_tensors='pt').to(dev)
    sr = model.config.sampling_rate
    def one(t):
        x = tok(t, return_tensors='pt').to(dev); torch.manual_seed(42)
        with torch.inference_mode(): a = model.generate(input_ids=style.input_ids, attention_mask=style.attention_mask, prompt_input_ids=x.input_ids, prompt_attention_mask=x.attention_mask)
        w = a.cpu().float().numpy().squeeze(); idx = np.where(np.abs(w) > .015 * max(np.abs(w).max(), 1e-6))[0]
        w = w[max(0, idx[0] - int(.03 * sr)):idx[-1] + int(.06 * sr)] if len(idx) else w
        return w / max(np.abs(w).max(), 1e-6) * .85
    def voice(s, p):
        import soundfile as sf
        parts = [q for q in re.split(r'(?<=[.?!।])\s+', s.strip()) if q]; out = [np.zeros(int(.15 * sr), dtype=np.float32)]
        for q in parts:
            sub = re.split(r'(?<=,)\s+', q) if len(q) > 110 else [q]
            for k, t in enumerate(sub): out += [one(t), np.zeros(int((.16 if k < len(sub) - 1 else .30 if not q.endswith('?') else .38) * sr), dtype=np.float32)]
        sf.write(p, np.concatenate(out), sr)
    return voice
def polish(src, dst):   # gentle EQ, compression, tiny room reflection -> less 'synthetic' voice
    run('ffmpeg', '-y', '-v', 'error', '-i', src, '-af', 'highpass=f=80,equalizer=f=190:t=q:w=1:g=1.5,equalizer=f=3200:t=q:w=1.2:g=2,equalizer=f=7500:t=q:w=2:g=-2,acompressor=threshold=-21dB:ratio=3:attack=8:release=140:makeup=3,alimiter=limit=0.9', '-ar', '24000', '-ac', '1', dst)
def encode(frames_iter, n, audio, secs, dest, preset='veryfast'):
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-'] + (['-i', str(audio), '-af', 'apad'] if audio else ['-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono'])
    p = subprocess.Popen(cmd + ['-t', str(secs), '-c:v', 'libx264', '-preset', preset, '-crf', '22', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ar', '44100', '-ac', '1', str(dest)], stdin=subprocess.PIPE)
    try:
        for fr in frames_iter: p.stdin.write(fr.tobytes())
    finally: p.stdin.close()
    if p.wait(): raise RuntimeError(f'encode failed: {dest}')

def render(row, preview, out, cpu=False, size=512):
    if not features.check_feature('raqm'): raise RuntimeError('Pillow RAQM required for Marathi shaping')
    out = out.resolve(); out.mkdir(parents=True, exist_ok=True)
    if not preview: avatar_config()
    scripts = [row['hook'], row['body'], OFFER, RISK]
    speak = synth_setup() if not preview else None
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); segs = []; scenes = []
        # Produce all speech first and render one continuous AI presenter shot.
        for i, script in enumerate(scripts):
            raw = td / f'raw{i}.wav'; wav = td / f'v{i}.wav'
            if preview:
                run('ffmpeg','-y','-v','error','-f','lavfi','-i','anullsrc=r=24000:cl=mono','-t',str([3,4,3,3][i]),raw)
            else:
                speak(script, str(raw))
            polish(raw, wav)
            secs = max(probe(wav) + .45, 5.5 if i == 3 else 1)
            n = math.ceil(secs * FPS); secs = n/FPS
            padded = td / f'padded{i}.wav'
            run('ffmpeg','-y','-v','error','-i',wav,'-af','apad','-t',str(secs),'-ar','24000','-ac','1','-c:a','pcm_s16le',padded)
            rms = audio_levels(padded,n)
            if not preview and rms.max() < .003: raise RuntimeError(f'Scene {i} narration is silent')
            prep_caption(i, script)
            scenes.append((i,padded,n,secs,{'edges':word_edges(CAP[i][0],rms)}))
        del speak; gc.collect()
        if not preview:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            combined = td / 'speech.wav'
            with wave.open(str(combined),'wb') as dest:
                dest.setnchannels(1); dest.setsampwidth(2); dest.setframerate(24000)
                for _,wav,_,_,_ in scenes:
                    with wave.open(str(wav),'rb') as src: dest.writeframes(src.readframes(src.getnframes()))
            avatar = neural_avatar(A / 'presenter.jpg',combined,td / 'avatar.mp4',cpu,size)
            frames = avatar_frames(avatar)
        else:
            frames = None
        bv = td / 'brand.mp4'; encode((brand_frame(j/FPS) for j in range(round(BRAND_S*FPS))),0,None,BRAND_S,bv); segs.append(bv)
        try:
            for i,wav,n,secs,st in scenes:
                def scene_frames():
                    for j in range(n):
                        if frames is None: frame = None
                        else:
                            try: frame = next(frames)
                            except StopIteration: raise RuntimeError('Neural avatar ended before the scene finished') from None
                        yield compose(row,i,j/FPS,secs,frame,st)
                vid = td / f's{i}.mp4'; encode(scene_frames(),n,wav,secs,vid); segs.append(vid)
                print(f'Scene {i+1}/4: {secs:.1f}s encoded',flush=True)
        finally:
            if frames is not None: frames.close()
        ov = td / 'outro.mp4'; encode((outro_frame(j / FPS) for j in range(round(OUTRO_S * FPS))), 0, None, OUTRO_S, ov); segs.append(ov)
        lst = td / 'c.txt'; lst.write_text('\n'.join(f"file '{v.name}'" for v in segs)); joined = td / 'j.mp4'; run('ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', joined)
        dest = out / f"IncredMT_Day{row['day']:02d}{'_PREVIEW' if preview else ''}.mp4"
        dur = probe(joined); mus = None if preview else next(iter(sorted(A.glob('music.*'))), None)   # optional royalty-free track: assets/music.mp3
        if mus:
            fc = f'[0:a]asplit=2[v][sc];[1:a]volume=0.55,afade=t=in:d=1,afade=t=out:st={dur - 1.2:.2f}:d=1.2[m];[m][sc]sidechaincompress=threshold=0.03:ratio=10:attack=15:release=500[dk];[v][dk]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=9[a]'
            run('ffmpeg', '-y', '-v', 'error', '-i', joined, '-stream_loop', '-1', '-i', mus, '-filter_complex', fc, '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', dest)
        else: run('ffmpeg', '-y', '-v', 'error', '-i', joined, '-af', 'loudnorm=I=-15:TP=-1.5:LRA=9', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', dest)
        sp = f"\nSponsored by {SPONSOR}. #ad" if SPONSOR else ''
        (out / 'caption.txt').write_text(f"{row['hook']}\n\n{row['body']}\n\nपहिले 30 दिवस ₹99. त्यानंतर नियमित सदस्यत्व शुल्क लागू. शुल्क व अटी वेबसाइटवर पहा.\nhttps://www.incredmt.com\n\nAI-generated presenter. शैक्षणिक माहिती, गुंतवणूक सल्ला नाही. शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.{sp}\n{row['hashtags']}", encoding='utf-8')
        print(dest, probe(dest))

if __name__ == '__main__':
    a = ARGS
    render(json.loads((ROOT / 'reels_mr.json').read_text(encoding='utf-8'))[a.day - 1], a.preview, a.out, a.avatar_cpu, a.avatar_size)
