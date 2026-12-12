"""Generate a branded Marathi reel; no paid APIs. --preview is silent QA only."""
import argparse, json, os, math, subprocess, tempfile, shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps, features
import numpy as np
import wave
ROOT=Path(__file__).resolve().parent
W,H=1080,1920; FPS=25
BRAND_SECONDS=1.6
NAVY=(7,20,35); TEAL=(39,224,185); WHITE=(241,247,254); MUTED=(171,198,215); GOLD=(255,220,111)
FONT=Path('/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf'); BOLD=FONT.with_name('NotoSansDevanagari-Bold.ttf')
LATIN=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
def run(*args):subprocess.run([str(x) for x in args],check=True)
def probe(p):return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(p)]))
def font(size,b=True,latin=False):return ImageFont.truetype(str(LATIN if latin else BOLD if b else FONT),size,layout_engine=ImageFont.Layout.RAQM)
def text(d,s,y,size=64,color=WHITE,b=True,latin=False,maxw=800):
 f=font(size,b,latin)
 while d.textlength(s,font=f)>maxw and size>20:
  size-=2;f=font(size,b,latin)
 d.text((W//2,y),s,font=f,fill=color,anchor='mm')
def block(d,s,y,size=54,maxw=800,color=WHITE):
 f=font(size); lines=[]; line=''
 for word in s.split():
  nxt=(line+' '+word).strip()
  if line and d.textlength(nxt,font=f)>maxw:lines.append(line);line=word
  else:line=nxt
 if line:lines.append(line)
 for i,l in enumerate(lines):text(d,l,y+i*(size+25),size,color)
def paste(im,asset,x,y,w,h):
 a=ImageOps.contain(asset,(int(w),int(h)),Image.Resampling.LANCZOS);im.paste(a,(int(x+(w-a.width)/2),int(y+(h-a.height)/2)))
logo=Image.open(ROOT/'assets/logo.jpg').convert('RGB'); ref=Image.open(ROOT/'assets/dashboard_reference.png').convert('RGB'); rw,rh=ref.size; dashboard=ref.crop((int(.025*rw),int(.43*rh),int(.63*rw),int(.805*rh)))
bg=Image.new('RGB',(W,H)); bd=ImageDraw.Draw(bg)
for y in range(H):
 k=y/H;bd.line((0,y,W,y),fill=(int(7+7*k),int(20+15*k),int(35+25*k)))
for x in range(0,W,108):bd.line((x,0,x,H),fill=(17,40,53),width=1)
for y in range(0,H,108):bd.line((0,y,W,y),fill=(17,40,53),width=1)
# Visual-only redesign. Keep the existing narration and export API unchanged.
from functools import lru_cache
font=lru_cache(maxsize=150)(font)
@lru_cache(maxsize=8)
def scaled(asset_name,w,h):
 asset=logo if asset_name=='logo' else dashboard
 return ImageOps.contain(asset,(w,h),Image.Resampling.LANCZOS)
def fit_asset(im,name,x,y,w,h):
 a=scaled(name,w,h)
 pos=(x+(w-a.width)//2,y+(h-a.height)//2)
 if name=='logo':
  mask=Image.new('L',a.size,0);ImageDraw.Draw(mask).ellipse((0,0,a.width-1,a.height-1),fill=255);im.paste(a,pos,mask)
 else:im.paste(a,pos)
def ease(v):
 v=max(0,min(1,v));return 1-(1-v)**3
def center(d,s,y,size=48,color=WHITE,latin=False,maxw=850):
 # Use Latin font for mixed English-only labels; Devanagari font otherwise.
 text(d,s,y,size,color,latin=latin,maxw=maxw)
def label_at(d,s,x,y,size=28,color=MUTED,latin=True):
 d.text((x,y),s,font=font(size,True,latin),fill=color,anchor='lm')
def panel(d,box,fill=(13,35,52),outline=(36,80,91),radius=32):
 d.rounded_rectangle(box,radius=radius,fill=fill,outline=outline,width=3)
# Static gradient and soft lighting, cached once.
Y,X=np.ogrid[:H,:W]
g1=np.exp(-(((X-960)/620)**2+((Y-290)/570)**2));g2=np.exp(-(((X-85)/510)**2+((Y-1530)/520)**2))
a=np.zeros((H,W,3),dtype=np.uint8)
for i,(b,c,e) in enumerate(zip((5,13,28),(5,26,40),(0,25,22))):a[:,:,i]=np.clip(b+c*g1+e*g2,0,255).astype('uint8')
hero_bg=Image.fromarray(a);del a,g1,g2,X,Y

def chart(d,t,mode='candles',bounds=(112,835,968,1260)):
 x0,y0,x1,y1=bounds;panel(d,bounds,fill=(7,25,40),radius=25)
 left=x0+32;right=x1-32;top=y0+30;bottom=y1-35
 for i in range(1,5):
  yy=top+(bottom-top)*i/5;d.line((left,yy,right,yy),fill=(24,54,66),width=2)
 n=18;xs=[left+20+(right-left-40)*i/(n-1) for i in range(n)]
 vals=[.47+.12*math.sin(i*.82)+.07*math.cos(i*1.79)+.045*math.sin(i*.27) for i in range(n)]
 ys=[bottom-(bottom-top)*v for v in vals];count=min(n,max(1,int(2+t*8)))
 if mode=='rsi':
  for frac in (.3,.7):
   yy=bottom-(bottom-top)*frac;d.line((left,yy,right,yy),fill=(124,119,66),width=2)
   d.text((right-5,yy-6),str(int(frac*100)),font=font(22,True,True),fill=GOLD,anchor='rb')
  d.line(list(zip(xs[:count],ys[:count])) if count>1 else [(xs[0],ys[0]),(xs[0]+1,ys[0])],fill=TEAL,width=6)
 else:
  if mode=='support':
   for yy in (top+55,bottom-55):d.line((left,yy,right,yy),fill=GOLD,width=3)
  if mode=='ma' and count>1:
   ma=[sum(ys[max(0,i-3):i+1])/len(ys[max(0,i-3):i+1]) for i in range(count)]
   d.line(list(zip(xs[:count],ma)),fill=GOLD,width=6)
  for i in range(count):
   x=xs[i];y=ys[i];h=18+(i*17)%41;col=TEAL if i%4 in (0,2,3) else (244,107,115)
   d.line((x,y-h*.75,x,y+h*.75),fill=col,width=3);d.rounded_rectangle((x-10,y-h/2,x+10,y+h/2),radius=3,fill=col)
   if mode=='volume':
    hh=15+(i*19)%60;d.rectangle((x-9,bottom-hh,x+9,bottom),fill=col)

def presenter_frame(t=0, with_photo=True):
 im=hero_bg.copy();d=ImageDraw.Draw(im)
 d.line((95,183,985,183),fill=(35,166,148),width=3)
 panel(d,(70,320,1010,1395),fill=(9,26,42),outline=(45,143,139),radius=32)
 if with_photo:
  portrait=Image.open(ROOT/'assets/presenter.jpg').convert('RGB')
  a=ImageOps.contain(portrait,(920,1050),Image.Resampling.LANCZOS)
  im.paste(a,((W-a.width)//2,330+(1050-a.height)//2))
 d=ImageDraw.Draw(im)
 center(d,'AI Presenter',1455,27,MUTED,True)
 panel(d,(110,1500,970,1625),fill=(10,47,48),outline=(40,178,157),radius=36)
 center(d,'www.incredmt.com',1562,52,TEAL,True)
 return im

@lru_cache(maxsize=1)
def presenter_still():return presenter_frame()

def visual(row,scene,t):
 if scene==0 and (ROOT/'assets/presenter.jpg').is_file():return presenter_still().copy()
 im=hero_bg.copy();d=ImageDraw.Draw(im)
 # Safe margins, restrained lighting, and an animated progress indicator.
 d.line((95,182,985,182),fill=(31,85,95),width=2)
 for i in range(4):
  x=95+i*226;d.rounded_rectangle((x,163,x+213,170),radius=3,fill=(34,64,75))
  if i<scene:d.rounded_rectangle((x,163,x+213,170),radius=3,fill=TEAL)
  if i==scene:d.rounded_rectangle((x,163,x+max(4,int(213*ease(t/3))),170),radius=3,fill=TEAL)
 fit_asset(im,'logo',365,205,350,350)
 d=ImageDraw.Draw(im)
 # The supplied circular logo already contains the exact tagline.
 # Module heading and distinct scene visual language.
 if scene==0:
  # No on-screen topic or hook title. Narration introduces the subject.
  chart(d,t,bounds=(115,690,965,1340))
  center(d,'प्रातिनिधिक चार्ट',1388,31,MUTED)
 elif scene==1:
  # Excel topic is internal metadata only. Visuals carry the explanation.
  if row['day'] in (1,2,8,14,26,30):
   panel(d,(100,752,980,1318));fit_asset(im,'dashboard',125,780,830,430)
   d=ImageDraw.Draw(im)
   for i,s in enumerate(('FILTER','SCREEN','SHORTLIST')):
    x=132+i*275;y=1220;v=ease((t-i*.30)/.5)
    if v>0:
     d.rounded_rectangle((x,y,x+250,y+64),radius=22,fill=(16,70,65) if i==2 else (18,42,58),outline=TEAL if i==2 else (45,92,102),width=2)
     d.text((x+125,y+32),s,font=font(25,True,True),fill=WHITE,anchor='mm')
   center(d,'डॅशबोर्डचे प्रातिनिधिक दृश्य',1375,32,MUTED)
  elif row['day'] in (5,6,9,10,16,19,25,27):
   chart(d,t,{5:'rsi',6:'support',9:'volume',10:'ma'}.get(row['day'],'candles'))
   center(d,'प्रातिनिधिक उदाहरण',1340,34,MUTED)
  else:
   # Each non-chart topic gets a useful visual, not its Excel heading.
   diagrams={3:('नफा','कर्ज','किंमत'),4:('शेअरची किंमत','÷','प्रति शेअर नफा'),7:('डेटा','सुविधा','शुल्क'),11:('योजना','शिस्त','जोखीम'),12:('शेअरची किंमत','×','एकूण शेअर्स'),13:('जोखीम','भांडवल','नियोजन'),15:('लाभांश','÷','शेअरची किंमत × 100'),17:('किंमत','≠','मूल्य'),18:('माहिती','पडताळणी','अभ्यास'),20:('एकूण कर्ज','÷','भागधारकांचे भांडवल'),21:('क्षेत्र A','क्षेत्र B','क्षेत्र C'),22:('माहिती पहा','निकष लावा','पुनर्तपासणी'),23:('अभ्यास','निरीक्षण','शिस्त'),24:('निव्वळ नफा','÷','एकूण शेअर्स'),28:('प्रश्न','अभ्यास','पडताळणी'),29:('माहिती','विश्लेषण','पुनरावलोकन')}
   parts=diagrams.get(row['day'],('माहिती','अभ्यास','पडताळणी'))
   for j,s in enumerate(parts):
    v=ease((t-j*.26)/.60);yy=680+j*205;xx=120+int((1-v)*50)
    if v>0:
     panel(d,(xx,yy,960,yy+160),fill=(12,41,54),outline=TEAL if j==1 else (38,76,90),radius=28)
     center(d,s,yy+80,61 if len(s)<8 else 48,WHITE,maxw=720)
   center(d,'प्रातिनिधिक उदाहरण',1355,34,MUTED)
 elif scene==2:
  center(d,'नवीन सदस्यांसाठी विशेष ऑफर',615,51,TEAL)
  # Animated gold outline with large offer, price terms kept readable.
  pulse=0.5+0.5*math.sin(t*2.4);gold=(255,int(202+30*pulse),110)
  panel(d,(120,745,960,1190),fill=(9,54,48),outline=gold,radius=48)
  d.rounded_rectangle((148,774,932,1162),radius=38,outline=(29,126,98),width=2)
  center(d,'सदस्यत्व',835,58,WHITE)
  center(d,'₹99',975,int(182+12*ease(t/.6)),GOLD,True)
  d.rounded_rectangle((274,1080,806,1150),radius=25,fill=(37,224,179))
  center(d,'पहिले 30 दिवस',1115,48,(5,32,32))
  center(d,'त्यानंतर नियमित सदस्यत्व शुल्क लागू.',1280,40,WHITE)
  center(d,'शुल्क व अटी वेबसाइटवर पहा.',1350,36,MUTED)
 else:
  panel(d,(104,670,976,1335),fill=(14,29,43),outline=(120,100,57),radius=34)
  d.polygon([(540,735),(484,834),(596,834)],fill=GOLD);d.text((540,806),'!',font=font(49,True,True),fill=NAVY,anchor='mm')
  center(d,'MARKET RISK WARNING',914,43,GOLD,True)
  block(d,'शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.',1005,53,maxw=760)
  center(d,'गुंतवणुकीपूर्वी स्वतः अभ्यास करा.',1195,42,WHITE)
 # CTA remains in the social-safe area and does not imply a trade recommendation.
 panel(d,(110,1480,970,1605),fill=(10,47,48),outline=(40,178,157),radius=36)
 center(d,'www.incredmt.com',1542,53,TEAL,True)

 return im

def brand_frame(t):
 im=hero_bg.copy();d=ImageDraw.Draw(im)
 # Animated concentric glow and smooth logo reveal. Original logo pixels are preserved.
 k=ease(t/.8);size=int(620+100*k);cx,cy=W//2,850
 for j in range(9,0,-1):
  r=size//2+18+j*9; col=(9+j,34+int((10-j)*5),47+int((10-j)*6))
  d.ellipse((cx-r,cy-r,cx+r,cy+r),outline=col,width=3)
 a=ImageOps.contain(logo,(size,size),Image.Resampling.LANCZOS)
 mask=Image.new('L',a.size,0);ImageDraw.Draw(mask).ellipse((0,0,a.width-1,a.height-1),fill=255)
 im.paste(a,(cx-a.width//2,cy-a.height//2),mask)
 d=ImageDraw.Draw(im);center(d,'www.incredmt.com',1420,49,TEAL,True)
 return im

def synth_setup():
 import torch
 from parler_tts import ParlerTTSForConditionalGeneration
 from transformers import AutoTokenizer
 torch.set_num_threads(min(4,os.cpu_count() or 2));torch.manual_seed(42)
 model_id='ai4bharat/indic-parler-tts'; token=os.getenv('HF_TOKEN') or None
 device='cuda' if torch.cuda.is_available() else 'cpu'
 model=ParlerTTSForConditionalGeneration.from_pretrained(model_id,token=token).to(device).eval()
 tok=AutoTokenizer.from_pretrained(model_id,token=token);desc=AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path,token=token)
 style=desc("Sunita speaks in clear Marathi, a warm, confident female voice, moderate speed, slightly expressive, very clear audio, close recording, no background noise.",return_tensors='pt').to(device)
 def voice(s,p):
  import soundfile as sf
  x=tok(s,return_tensors='pt').to(device)
  with torch.inference_mode(): a=model.generate(input_ids=style.input_ids,attention_mask=style.attention_mask,prompt_input_ids=x.input_ids,prompt_attention_mask=x.attention_mask)
  sf.write(p,a.cpu().float().numpy().squeeze(),model.config.sampling_rate)
 return voice
def render(row,preview,out):
 if not features.check_feature('raqm'):raise RuntimeError('Pillow RAQM required for Marathi shaping')
 out.mkdir(parents=True,exist_ok=True)
 if not preview and not os.getenv('HF_TOKEN'):raise RuntimeError('Add HF_TOKEN after accepting model terms on Hugging Face.')
 speak=synth_setup() if not preview else None
 scripts=[row['hook'],row['body'],'पहिले तीस दिवस फक्त नव्याण्णव रुपये. त्यानंतर नियमित सदस्यत्व शुल्क लागू. अधिक माहितीसाठी भेट द्या, इन्क्रेड एम टी डॉट कॉम.','शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे. गुंतवणुकीपूर्वी स्वतः अभ्यास करा.']
 with tempfile.TemporaryDirectory() as td:
  td=Path(td);segments=[]
  brand=td/'brand.mp4'
  bp=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-f','lavfi','-i','anullsrc=r=44100:cl=mono','-t',str(BRAND_SECONDS),'-c:v','libx264','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-ar','44100','-ac','1',str(brand)],stdin=subprocess.PIPE)
  try:
   for j in range(round(BRAND_SECONDS*FPS)):bp.stdin.write(brand_frame(j/FPS).tobytes())
  finally:bp.stdin.close()
  if bp.wait():raise RuntimeError('brand reveal render failed')
  segments.append(brand)
  (out/'brand_duration.txt').write_text(str(BRAND_SECONDS))
  if (ROOT/'assets/presenter.jpg').is_file():presenter_frame(with_photo=False).save(out/'presenter_backdrop.png')
  for i,s in enumerate(scripts):
   wav=td/f'voice{i}.wav'
   if preview:run('ffmpeg','-y','-v','error','-f','lavfi','-i','anullsrc=r=24000:cl=mono','-t',str([2,3,3,3][i]),wav)
   else:speak(s,str(wav))
   seconds=max(probe(wav)+.35,5.5 if i==3 else 1); frames=math.ceil(seconds*FPS); seconds=frames/FPS
   if i==0 and not preview:
    shutil.copyfile(wav,out/'intro_voice.wav')
    (out/'intro_duration.txt').write_text(str(seconds))
   vid=td/f'scene{i}.mp4'
   p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',str(wav),'-af','apad','-t',str(seconds),'-c:v','libx264','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-ar','44100','-ac','1',str(vid)],stdin=subprocess.PIPE)
   try:
    # Render every second frame and reuse frames; graphics reveal in motion.
    last=None
    for j in range(frames):
     if j%2==0:last=visual(row,i,j/FPS).tobytes()
     p.stdin.write(last)
   finally:p.stdin.close()
   if p.wait():raise RuntimeError('scene render failed')
   segments.append(vid)
  lst=td/'concat.txt';lst.write_text('\n'.join(f"file '{v.name}'" for v in segments))
  joined=td/'joined.mp4';run('ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',lst,'-c','copy',joined)
  dest=out/f"IncredMT_Day{row['day']:02d}{'_SILENT_PREVIEW' if preview else ''}.mp4"
  if preview:shutil.copyfile(joined,dest)
  else:
   dur=probe(joined);sr=44100;t=np.arange(int(dur*sr))/sr; envelope=np.minimum(1,t/.8)*np.minimum(1,(dur-t)/.8);music=np.zeros_like(t)
   chords=((130.81,164.81,196.,246.94),(110.,130.81,164.81,220.),(87.31,130.81,174.61,220.),(98.,146.83,196.,246.94))
   for start in np.arange(0,dur,4):
    mask=(t>=start)&(t<start+4);u=t[mask]-start;ch=chords[int(start/4)%4];e=np.minimum(1,u/.35)*np.minimum(1,(4-u)/.45)
    music[mask]=sum(np.sin(2*np.pi*f*u+0.12*np.sin(2*np.pi*.35*u)) for f in ch)*.008*e
   music*=envelope
   m=td/'music.wav'
   with wave.open(str(m),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes((music*32767).astype('<i2').tobytes())
   run('ffmpeg','-y','-v','error','-i',joined,'-i',m,'-filter_complex','[0:a][1:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]','-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-movflags','+faststart',dest)
  (out/'caption.txt').write_text(f"{row['hook']}\n\n{row['body']}\n\nपहिले 30 दिवस ₹99. त्यानंतर नियमित सदस्यत्व शुल्क लागू. शुल्क व अटी वेबसाइटवर पहा.\nhttps://www.incredmt.com\n\nशेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.\n{row['hashtags']}",encoding='utf-8')
  print(dest,probe(dest))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--day',type=int,required=True);p.add_argument('--preview',action='store_true');p.add_argument('--out',type=Path,default=ROOT/'out');a=p.parse_args()
 if not 1<=a.day<=30:p.error('day must be 1–30')
 row=json.loads((ROOT/'reels_mr.json').read_text(encoding='utf-8'))[a.day-1];render(row,a.preview,a.out)
