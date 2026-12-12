"""Generate a branded Marathi reel; no paid APIs. --preview is silent QA only."""
import argparse, json, os, math, subprocess, tempfile, shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps, features
import numpy as np
import wave
ROOT=Path(__file__).resolve().parent
W,H=1080,1920; FPS=25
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
def visual(row,scene,t):
 im=bg.copy();d=ImageDraw.Draw(im)
 paste(im,logo,440,240,200,200)
 text(d,'MARKET DATA & ANALYTICS',480,35,TEAL,latin=True)
 if scene==0:
  block(d,row['hook'],630,76)
  # Animated screening chart; not actual market data.
  for i in range(12):
   x=170+i*65; y=1050+math.sin(i*1.8)*100-i*10; h=70+(i*29)%95
   if t*9<i:continue
   c=TEAL if i%3 else (235,106,115);d.line((x,y-30,x,y+h+35),fill=c,width=5);d.rounded_rectangle((x-15,y,x+15,y+h),radius=4,fill=c)
  text(d,'प्रातिनिधिक चार्ट',1370,35,MUTED)
 elif scene==1:
  text(d,row['topic'].upper(),600,52,WHITE,latin=True)
  text(d,row['label'],705,54,TEAL)
  if row['day'] in (1,2,8,14,26,30):
   s=1+.025*min(t,4);paste(im,dashboard,100,800,880*s,530*s)
   text(d,'डॅशबोर्डचे प्रातिनिधिक दृश्य',1400,32,MUTED)
  else:
   # Illustrative data workflow, no real data or promises.
   for i in range(3):
    p=max(0,min(1,(t-i*.3)/.5)); x=160+int(65*(1-p)); y=850+i*145
    if p<=0:continue
    d.rounded_rectangle((x,y,920,y+100),radius=18,fill=(20,47,64),outline=(44,95,102),width=2)
    d.rounded_rectangle((x+25,y+26,x+25+int((120+i*160)*p),y+73),radius=8,fill=TEAL)
    d.line((x+25,y+82,880,y+82),fill=(53,77,91),width=3)
   text(d,'प्रातिनिधिक उदाहरण',1370,35,MUTED)
 elif scene==2:
  text(d,'नवीन सदस्यांसाठी विशेष ऑफर',630,55,TEAL)
  d.rounded_rectangle((160,740,920,1100),radius=38,fill=(12,63,55),outline=GOLD,width=4)
  text(d,'₹99',895,int(190+10*min(t,1)),GOLD)
  text(d,'पहिले 30 दिवस',1040,62)
  text(d,'त्यानंतर नियमित सदस्यत्व शुल्क लागू.',1220,42,MUTED)
  text(d,'शुल्क व अटी वेबसाइटवर पहा.',1290,40,MUTED)
 else:
  text(d,'MARKET RISK WARNING',680,48,GOLD,latin=True)
  block(d,'शेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.',835,57)
  block(d,'गुंतवणुकीपूर्वी स्वतः अभ्यास करा.',1110,49)
 text(d,'www.incredmt.com',1515,48,TEAL,latin=True)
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
  for i,s in enumerate(scripts):
   wav=td/f'voice{i}.wav'
   if preview:run('ffmpeg','-y','-v','error','-f','lavfi','-i','anullsrc=r=24000:cl=mono','-t',str([2,3,3,3][i]),wav)
   else:speak(s,str(wav))
   seconds=max(probe(wav)+.35,5.5 if i==3 and not preview else 1); frames=math.ceil(seconds*FPS); seconds=frames/FPS
   vid=td/f'scene{i}.mp4'
   p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',str(wav),'-af','apad','-t',str(seconds),'-c:v','libx264','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-ar','44100','-ac','1',str(vid)],stdin=subprocess.PIPE)
   try:
    # Render in 5 fps steps and reuse frames; graphics reveal in motion.
    last=None
    for j in range(frames):
     if j%5==0:last=visual(row,i,j/FPS).tobytes()
     p.stdin.write(last)
   finally:p.stdin.close()
   if p.wait():raise RuntimeError('scene render failed')
   segments.append(vid)
  lst=td/'concat.txt';lst.write_text('\n'.join(f"file '{v.name}'" for v in segments))
  joined=td/'joined.mp4';run('ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',lst,'-c','copy',joined)
  dest=out/f"IncredMT_Day{row['day']:02d}{'_SILENT_PREVIEW' if preview else ''}.mp4"
  if preview:shutil.copyfile(joined,dest)
  else:
   dur=probe(joined);sr=44100;t=np.arange(int(dur*sr))/sr; envelope=np.minimum(1,t/.8)*np.minimum(1,(dur-t)/.8);music=sum(np.sin(2*np.pi*f*t) for f in (130.81,164.81,196,246.94))*.008*envelope
   m=td/'music.wav'
   with wave.open(str(m),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes((music*32767).astype('<i2').tobytes())
   run('ffmpeg','-y','-v','error','-i',joined,'-i',m,'-filter_complex','[0:a][1:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]','-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-movflags','+faststart',dest)
  (out/'caption.txt').write_text(f"{row['hook']}\n\n{row['body']}\n\nपहिले 30 दिवस ₹99. त्यानंतर नियमित सदस्यत्व शुल्क लागू. शुल्क व अटी वेबसाइटवर पहा.\nhttps://www.incredmt.com\n\nशेअर बाजारातील गुंतवणूक बाजारातील जोखमीच्या अधीन आहे.\n{row['hashtags']}",encoding='utf-8')
  print(dest,probe(dest))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--day',type=int,required=True);p.add_argument('--preview',action='store_true');p.add_argument('--out',type=Path,default=ROOT/'out');a=p.parse_args()
 if not 1<=a.day<=30:p.error('day must be 1–30')
 row=json.loads((ROOT/'reels_mr.json').read_text(encoding='utf-8'))[a.day-1];render(row,a.preview,a.out)
