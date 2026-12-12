"""IncredMT Marathi reel generator - AI presenter speaks through the WHOLE video. No paid APIs.
Voice: Indic Parler-TTS. Lip movement: driven by the real audio loudness (jaw, blinks, head sway).
--preview uses a synthetic placeholder voice (no HF token needed) to check layout and animation only."""
import argparse, json, os, math, subprocess, tempfile, shutil, wave
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, features

ROOT = Path(__file__).resolve().parent; A = ROOT / 'assets'
W, H, FPS = 1080, 1920, 25
BRAND_S, OUTRO_S = 1.6, 2.4
NAVY = (7, 20, 35); TEAL = (39, 224, 185); WHITE = (241, 247, 254); MUTED = (171, 198, 215); GOLD = (255, 220, 111); RED = (244, 107, 115)
FREG = Path(os.getenv('FONT_REG', '/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf'))
FBOLD = Path(os.getenv('FONT_BOLD', '/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf'))
LATIN = Path(os.getenv('LATIN_FONT', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
SPONSOR = os.getenv('SPONSOR_NAME', '').strip()          # optional: set repo variable SPONSOR_NAME
COVER_BAKED_LOGO = os.getenv('COVER_BAKED_LOGO', '1') == '1'  # re-draw official logo over the one inside the photo

OFFER = 'पहिले तीस दिवस फक्त नव्याण्णव रुपये. त्यानंतर नियमित सदस्यत्व शुल्क लागू. अधिक माहितीसाठी भेट द्या, इन्क्रेड एम टी डॉट कॉम.'
RISK = 'शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे. गुंतवणुकीपूर्वी स्वतः अभ्यास करा.'


def run(*a): subprocess.run([str(x) for x in a], check=True)
def probe(p): return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)]))
@lru_cache(maxsize=200)
def font(size, b=True, latin=False): return ImageFont.truetype(str(LATIN if latin else FBOLD if b else FREG), size, layout_engine=ImageFont.Layout.RAQM)
def ease(v): v = max(0, min(1, v)); return 1 - (1 - v) ** 3
def text(d, s, x, y, size=48, color=WHITE, latin=False, maxw=None, anchor='mm', b=True):
    f = font(size, b, latin)
    while maxw and d.textlength(s, font=f) > maxw and size > 18: size -= 2; f = font(size, b, latin)
    d.text((x, y), s, font=f, fill=color, anchor=anchor)
def panel(d, box, fill=(13, 35, 52), outline=(36, 80, 91), r=28, w=3): d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=w)
def circ(img, size):
    a = ImageOps.fit(img.convert('RGB'), (size, size), Image.Resampling.LANCZOS)
    m = Image.new('L', (size, size), 0); ImageDraw.Draw(m).ellipse((0, 0, size - 1, size - 1), fill=255); return a, m

# ---------- assets ----------
logo = Image.open(A / 'logo.jpg').convert('RGB')
ref = Image.open(A / 'dashboard_reference.png').convert('RGB'); rw, rh = ref.size
dashboard = ref.crop((int(.025 * rw), int(.43 * rh), int(.63 * rw), int(.805 * rh)))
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
PH_H = base.height
def P(x, y): return x * FX * S, y * FY * S
if COVER_BAKED_LOGO:                           # official logo replaces the tagline baked into the photo
    cx, cy = P(758, 144); r = int(P(139, 0)[0]); a, m = circ(logo, 2 * r); base.paste(a, (int(cx - r), int(cy - r)), m)
MOUTH_X, MOUTH_Y = P(367, 349); MOUTH_RX = P(19, 0)[0]; JAW_MAX = P(0, 12)[1]
JX0, JX1, JY1 = int(P(333, 0)[0]), int(P(401, 0)[0]), int(P(0, 470)[1])
EYES = [P(306, 265), P(400, 252)]; EYE_RX = P(29, 0)[0]; EYE_RY = P(0, 15)[1]
def px(x, y):
    x, y = int(x), int(y); c = np.asarray(base.crop((x - 3, y - 3, x + 3, y + 3))).reshape(-1, 3).mean(0); return tuple(int(v) for v in c)
SKIN = [px(*P(306, 283)), px(*P(400, 271))]
PIVOT = (W / 2, PH_H * .8)

def photo_frame(t, prog, o, bl):
    im = base.copy(); d = ImageDraw.Draw(im)
    if bl > .04:
        for (ex, ey), sk in zip(EYES, SKIN):
            d.ellipse((ex - EYE_RX, ey - EYE_RY * bl, ex + EYE_RX, ey + EYE_RY * bl), fill=sk)
            d.arc((ex - EYE_RX + 3, ey - EYE_RY * bl * .6, ex + EYE_RX - 3, ey + EYE_RY * bl * .9), 15, 165, fill=(40, 22, 22), width=4)
    dj = int(round(JAW_MAX * o))
    if dj >= 1:
        d.ellipse((MOUTH_X - MOUTH_RX, MOUTH_Y, MOUTH_X + MOUTH_RX, MOUTH_Y + dj + 2), fill=(58, 16, 24))
        if dj > 6: d.ellipse((MOUTH_X - MOUTH_RX * .5, MOUTH_Y + dj * .55, MOUTH_X + MOUTH_RX * .5, MOUTH_Y + dj + 3), fill=(152, 62, 74))
        sy = int(MOUTH_Y); reg = base.crop((JX0, sy, JX1, JY1)); w, h = reg.size
        patch = reg.resize((w, h - dj), Image.Resampling.BILINEAR)
        xs = np.minimum(np.arange(w), np.arange(w)[::-1]) / (.34 * w); ys = np.minimum(np.arange(h - dj) / 3.0, 1)
        mask = Image.fromarray((np.clip(np.outer(ys, np.clip(xs, 0, 1)), 0, 1) * 255).astype('uint8'))
        im.paste(patch, (JX0, sy + dj), mask)
    th = math.radians(.45 * math.sin(t * .7) + .2 * math.sin(t * 1.9) + .5 * math.sin(t * 2.3) * o)
    z = 1.02 + .03 * prog + .003 * math.sin(t * 1.3); tx = 2.5 * math.sin(t * .55); ty = 1.5 * math.sin(t * .9) + 2 * o
    c, s = math.cos(th), math.sin(th); cx, cy = PIVOT
    co = (c / z, s / z, cx - (c * (cx + tx) + s * (cy + ty)) / z, -s / z, c / z, cy - (-s * (cx + tx) + c * (cy + ty)) / z)
    return im.transform((W, PH_H), Image.AFFINE, co, resample=Image.BILINEAR)

# ---------- audio -> mouth ----------
def mouth_track(wav, frames):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(wav), '-f', 's16le', '-ac', '1', '-ar', '16000', '-'])
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    rms = np.zeros(frames); zc = np.zeros(frames)
    for j in range(frames):
        c = int((j + .5) / FPS * 16000); seg = x[max(0, c - 320):c + 320]
        if len(seg) > 64: rms[j] = math.sqrt(float(np.mean(seg ** 2))); zc[j] = float(np.mean(np.abs(np.diff(np.sign(seg))) > 0))
    v = rms[rms > .003]; ref_ = np.percentile(v, 90) if len(v) else 1.0
    tgt = np.clip(rms / ref_, 0, 1.15) ** .75 * (1 - .45 * np.clip((zc - .22) / .2, 0, 1))   # hissy sounds open less
    out = np.zeros(frames); cur = 0.0
    for j, tv in enumerate(tgt): cur += (tv - cur) * (.7 if tv > cur else .35); out[j] = cur
    return np.clip(out, 0, 1), rms

def word_edges(words, rms):
    act = np.where(rms > .08 * max(rms.max(), 1e-6))[0]
    a, b = (act[0], act[-1] + 1) if len(act) else (0, len(rms))
    cum = np.cumsum(rms[a:b] + 1e-4); cum = np.concatenate([[0], cum / cum[-1]]); times = np.arange(a, b + 1) / FPS
    wl = np.array([len(w) + 1 for w in words], float); frac = np.concatenate([[0], np.cumsum(wl) / wl.sum()])
    return np.interp(frac, cum, times)

CAP = {}
def prep_caption(scene, s):
    words = s.split(); f = font(54); d = ImageDraw.Draw(Image.new('RGB', (1, 1))); lines, line = [], []
    for i in range(len(words)):
        if line and d.textlength(' '.join(words[j] for j in line + [i]), font=f) > 900: lines.append(line); line = [i]
        else: line.append(i)
    if line: lines.append(line)
    CAP[scene] = (words, [lines[k:k + 2] for k in range(0, len(lines), 2)])
@lru_cache(maxsize=1024)
def caption_img(scene, ci, active):
    words, chunks = CAP[scene]; f = font(54); im = Image.new('RGBA', (W, 170), (0, 0, 0, 0)); d = ImageDraw.Draw(im); lines = chunks[ci]; sp = d.textlength(' ', font=f)
    for li, line in enumerate(lines):
        y = (46 + li * 80) if len(lines) == 2 else 85
        x = (W - (sum(d.textlength(words[i], font=f) for i in line) + sp * (len(line) - 1))) / 2
        for i in line:
            col = TEAL if i == active else WHITE if i < active else (176, 196, 211)
            d.text((x + 2, y + 3), words[i], font=f, fill=(0, 0, 0, 190), anchor='lm'); d.text((x, y), words[i], font=f, fill=col, anchor='lm'); x += d.textlength(words[i], font=f) + sp
    return im

# ---------- static layers ----------
CARD = (70, 1235, 1010, 1475); CAP_Y = 1045
def build_static():
    im = hero_bg.copy(); d = ImageDraw.Draw(im)
    for x in range(0, W, 108): d.line((x, 1030, x, H), fill=(14, 34, 47), width=1)
    for y in range(1080, H, 108): d.line((0, y, W, y), fill=(14, 34, 47), width=1)
    panel(d, (110, 1495, 970, 1580), fill=(10, 47, 48), outline=(40, 178, 157), r=42); text(d, 'www.incredmt.com', W // 2, 1538, 50, TEAL, True)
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
def day_chip(day):
    im = Image.new('RGBA', (250, 62), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, 249, 61), radius=31, fill=(8, 38, 50, 225), outline=(40, 178, 157, 255), width=2); text(d, f'DAY {day:02d} / 30', 125, 31, 30, TEAL, True); return im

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
    x0, y0, x1, y1 = CARD; panel(d, CARD); a = ImageOps.contain(dashboard, (560, 195), Image.Resampling.LANCZOS); im.paste(a, (x0 + 25 + (560 - a.width) // 2, y0 + 22 + (195 - a.height) // 2)); d = ImageDraw.Draw(im)
    for i, s in enumerate(('FILTER', 'SCREEN', 'SHORTLIST')):
        v = ease((t - i * .3) / .5)
        if v > 0: yy = y0 + 22 + i * 68; d.rounded_rectangle((x0 + 620, yy, x1 - 25, yy + 58), radius=20, fill=(16, 70, 65) if i == 2 else (18, 42, 58), outline=TEAL if i == 2 else (45, 92, 102), width=2); text(d, s, x0 + 620 + (x1 - 25 - x0 - 620) // 2, yy + 29, 26, WHITE, True)
def offer_card(d, t):
    x0, y0, x1, y1 = CARD; gold = (255, int(202 + 30 * (.5 + .5 * math.sin(t * 2.4))), 110); panel(d, CARD, fill=(9, 54, 48), outline=gold, r=40)
    text(d, '₹99', 275, (y0 + y1) // 2 - 6 + int(8 * (1 - ease(t / .6))), 150, GOLD, True)
    text(d, 'नवीन सदस्यांसाठी विशेष ऑफर', 740, y0 + 52, 32, TEAL, maxw=430); d.rounded_rectangle((545, y0 + 85, 935, y0 + 150), radius=24, fill=(37, 224, 179)); text(d, 'पहिले 30 दिवस', 740, y0 + 118, 44, (5, 32, 32))
    text(d, 'त्यानंतर नियमित शुल्क लागू. अटी वेबसाइटवर.', 740, y0 + 190, 26, WHITE, maxw=430, b=False)
def risk_card(d, t):
    x0, y0, x1, y1 = CARD; panel(d, CARD, fill=(14, 29, 43), outline=(120, 100, 57)); cy = (y0 + y1) // 2
    d.polygon([(190, cy - 62), (130, cy + 42), (250, cy + 42)], fill=GOLD); d.text((190, cy + 8), '!', font=font(56, True, True), fill=NAVY, anchor='mm')
    text(d, 'MARKET RISK WARNING', 625, cy - 40, 42, GOLD, True, maxw=640); text(d, 'गुंतवणुकीपूर्वी स्वतः अभ्यास करा.', 625, cy + 28, 38, WHITE, maxw=640)

def compose(row, i, t, dur, o, bl, st):
    im = STATIC.copy(); im.paste(photo_frame(t, t / dur, o, bl), (0, PH_Y)); im.paste(OVER, (0, OVER_Y), OVER); im.paste(st['chip'], (40, PH_Y + 34), st['chip'])
    words, chunks = CAP[i]; edges = st['edges']; wi = int(np.clip(np.searchsorted(edges, t, side='right') - 1, 0, len(words) - 1))
    ci = next(k for k, ch in enumerate(chunks) if any(wi in ln for ln in ch)); im.paste(caption_img(i, ci, wi), (0, CAP_Y), caption_img(i, ci, wi))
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
    style = desc("Sunita speaks in clear Marathi, a warm, confident female voice, moderate speed, slightly expressive, very clear audio, close recording, no background noise.", return_tensors='pt').to(dev)
    def voice(s, p):
        import soundfile as sf
        x = tok(s, return_tensors='pt').to(dev)
        with torch.inference_mode(): a = model.generate(input_ids=style.input_ids, attention_mask=style.attention_mask, prompt_input_ids=x.input_ids, prompt_attention_mask=x.attention_mask)
        sf.write(p, a.cpu().float().numpy().squeeze(), model.config.sampling_rate)
    return voice
def fake_voice(p, sec, sr=24000):
    t = np.arange(int(sec * sr)) / sr; rng = np.random.default_rng(int(sec * 100)); env = np.zeros_like(t); pos = .15
    while pos < sec - .3:
        ln = rng.uniform(.14, .26); m = (t >= pos) & (t < pos + ln); env[m] = np.sin(np.pi * (t[m] - pos) / ln) ** .7 * rng.uniform(.4, 1); pos += ln + rng.uniform(0, .07) + (rng.uniform(.2, .4) if rng.random() < .12 else 0)
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((150, 300, 450, 600), 1)) * env * .18
    with wave.open(str(p), 'wb') as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes((x * 32767).astype('<i2').tobytes())

def encode(frames_iter, n, audio, secs, dest, preset='ultrafast'):
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-'] + (['-i', str(audio), '-af', 'apad'] if audio else ['-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono'])
    p = subprocess.Popen(cmd + ['-t', str(secs), '-c:v', 'libx264', '-preset', preset, '-crf', '19', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ar', '44100', '-ac', '1', str(dest)], stdin=subprocess.PIPE)
    try:
        for fr in frames_iter: p.stdin.write(fr.tobytes())
    finally: p.stdin.close()
    if p.wait(): raise RuntimeError(f'encode failed: {dest}')

def render(row, preview, out):
    if not features.check_feature('raqm'): raise RuntimeError('Pillow RAQM required for Marathi shaping')
    out.mkdir(parents=True, exist_ok=True)
    if not preview and not os.getenv('HF_TOKEN'): raise RuntimeError('Add HF_TOKEN after accepting model terms on Hugging Face.')
    speak = synth_setup() if not preview else None; scripts = [row['hook'], row['body'], OFFER, RISK]; rng = np.random.default_rng(row['day']); opens = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); segs = []; bv = td / 'brand.mp4'; encode((brand_frame(j / FPS) for j in range(round(BRAND_S * FPS))), 0, None, BRAND_S, bv); segs.append(bv)
        for i, s in enumerate(scripts):
            wav = td / f'v{i}.wav'
            fake_voice(wav, [3, 4, 3, 3][i]) if preview else speak(s, str(wav))
            secs = max(probe(wav) + .45, 5.5 if i == 3 else 1); n = math.ceil(secs * FPS); secs = n / FPS
            env, rms = mouth_track(wav, n); opens.append(env); prep_caption(i, s)
            starts = list(np.cumsum(rng.uniform(2.2, 4.5, 8)) - 1.0)
            def bl(t): return next((min(1, (t - b) / .07) if t - b < .07 else 1 - (t - b - .07) / .13 for b in starts if 0 <= t - b < .2), 0.0)
            st = {'edges': word_edges(CAP[i][0], rms), 'chip': day_chip(row['day'])}
            vid = td / f's{i}.mp4'; encode((compose(row, i, j / FPS, secs, float(env[j]), bl(j / FPS), st) for j in range(n)), n, wav, secs, vid); segs.append(vid)
            print(f'scene {i}: {secs:.1f}s, mouth active {np.mean(env > .2) * 100:.0f}% of frames', flush=True)
        if not preview:
            allo = np.concatenate(opens); assert np.mean(allo > .2) > .2 and allo.max() > .5, 'Lip movement check failed: voice track looks silent'
        ov = td / 'outro.mp4'; encode((outro_frame(j / FPS) for j in range(round(OUTRO_S * FPS))), 0, None, OUTRO_S, ov); segs.append(ov)
        lst = td / 'c.txt'; lst.write_text('\n'.join(f"file '{v.name}'" for v in segs)); joined = td / 'j.mp4'; run('ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', joined)
        dest = out / f"IncredMT_Day{row['day']:02d}{'_PREVIEW' if preview else ''}.mp4"
        dur = probe(joined); sr = 44100; t = np.arange(int(dur * sr)) / sr; env_ = np.minimum(1, t / .8) * np.minimum(1, (dur - t) / .8); mus = np.zeros_like(t)
        chords = ((130.81, 164.81, 196., 246.94), (110., 130.81, 164.81, 220.), (87.31, 130.81, 174.61, 220.), (98., 146.83, 196., 246.94))
        for a0 in np.arange(0, dur, 4):
            m = (t >= a0) & (t < a0 + 4); u = t[m] - a0; e = np.minimum(1, u / .35) * np.minimum(1, (4 - u) / .45); mus[m] = sum(np.sin(2 * np.pi * f * u + .12 * np.sin(2 * np.pi * .35 * u)) for f in chords[int(a0 / 4) % 4]) * .008 * e
        mp = td / 'm.wav'
        with wave.open(str(mp), 'wb') as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes((mus * env_ * 32767).astype('<i2').tobytes())
        run('ffmpeg', '-y', '-v', 'error', '-i', joined, '-i', mp, '-filter_complex', '[0:a][1:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]', '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', dest)
        sp = f"\nSponsored by {SPONSOR}. #ad" if SPONSOR else ''
        (out / 'caption.txt').write_text(f"{row['hook']}\n\n{row['body']}\n\nपहिले 30 दिवस ₹99. त्यानंतर नियमित सदस्यत्व शुल्क लागू. शुल्क व अटी वेबसाइटवर पहा.\nhttps://www.incredmt.com\n\nAI-generated presenter. शैक्षणिक माहिती, गुंतवणूक सल्ला नाही. शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.{sp}\n{row['hashtags']}", encoding='utf-8')
        print(dest, probe(dest))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--day', type=int, required=True); p.add_argument('--preview', action='store_true'); p.add_argument('--out', type=Path, default=ROOT / 'out'); a = p.parse_args()
    if not 1 <= a.day <= 30: p.error('day must be 1-30')
    render(json.loads((ROOT / 'reels_mr.json').read_text(encoding='utf-8'))[a.day - 1], a.preview, a.out)
