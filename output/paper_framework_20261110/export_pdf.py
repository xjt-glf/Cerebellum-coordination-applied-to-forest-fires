import json, math
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(__file__).parent
for name,path in [('Heiti','/System/Library/Fonts/STHeiti Light.ttc'),('HeitiBold','/System/Library/Fonts/STHeiti Medium.ttc')]:
 pdfmetrics.registerFont(TTFont(name,path,subfontIndex=0))
W,H=2000,1360
c=canvas.Canvas(str(root/'brain_cerebellum_framework_cn_updated.pdf'),pagesize=(W*.72,H*.72),pageCompression=1)
c.setTitle('可变延迟下的大小脑协同框架：三动作门控与指令校验器')
c.scale(.72,.72)
issues=[]
for e in json.loads((root/'scene.json').read_text()):
 p=e.get('position',{});x=p.get('left',0);y=p.get('top',0);w=p.get('width',0);h=p.get('height',0)
 c.saveState()
 if e.get('kind')=='image':
  c.drawImage(e['path'],x,H-y-h,width=w,height=h,mask='auto')
 elif e.get('geometry')=='connector':
  ln=e.get('line',{});c.setStrokeColor(HexColor(ln.get('fill','#677887')));c.setFillColor(HexColor(ln.get('fill','#677887')));c.setLineWidth(ln.get('width',1.9))
  r=math.radians(p.get('rotation',0));dx=w/2*math.cos(r);dy=w/2*math.sin(r);cx=x+w/2;cy=y
  ax,ay=cx-dx,H-(cy-dy);bx,by=cx+dx,H-(cy+dy)
  if ln.get('style')=='dashed':c.setDash(7,5)
  c.line(ax,ay,bx,by)
  if e.get('tail',{}).get('type')=='triangle':
   vx,vy=math.cos(r),-math.sin(r);length=7;half=3.2
   q=c.beginPath();q.moveTo(bx,by);q.lineTo(bx-vx*length-vy*half,by-vy*length+vx*half);q.lineTo(bx-vx*length+vy*half,by-vy*length-vx*half);q.close();c.drawPath(q,fill=1,stroke=0)
 elif e.get('geometry')=='roundRect':
  fill=e.get('fill','#ffffff');fill='#'+''.join(ch*2 for ch in fill[1:]) if len(fill)==4 else fill;ln=e.get('line',{});c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(ln.get('fill','#233747')));c.setLineWidth(ln.get('width',1.8))
  if ln.get('style')=='dashed':c.setDash(8,6)
  c.roundRect(x,H-y-h,w,h,e.get('borderRadius',8),fill=1,stroke=1)
 elif e.get('text'):
  st=e['style'];fs=24 if e['text']=='公共观测与执行反馈' else 18 if e['text']=='火势 · 通信 · 能量 · 灭火' else st.get('fontSize',21);font='HeitiBold' if st.get('bold') else 'Heiti';c.setFont(font,fs);c.setFillColor(HexColor(st.get('color','#233747')))
  lines=e['text'].split('\n');leading=fs*1.2;block=leading*len(lines)
  for j,t in enumerate(lines):
   width=pdfmetrics.stringWidth(t,font,fs)
   if width>w+2: issues.append((e.get('name'),t,round(width-w,2)))
   yy=H-y-h/2+block/2-leading*j-fs*.9
   a=st.get('alignment','left');xx=x if a=='left' else x+(w-width)/2 if a=='center' else x+w-width
   c.drawString(xx,yy,t)
 c.restoreState()
c.showPage();c.save()
print('Text overflow checks:',issues)
print(root/'brain_cerebellum_framework_cn_updated.pdf')
