import sys, re, os, zipfile
sys.path.insert(0,'/home/user/btp/scripts')
import make_docx as M
import pypandoc
src=open('/home/user/btp/paper/main_diff.tex',encoding='utf-8').read()
def expand(s):
    out=[];i=0
    pat=re.compile(r'\\DIF(add|del)(FL)?\{')
    while True:
        m=pat.search(s,i)
        if not m: out.append(s[i:]); break
        out.append(s[i:m.start()])
        j=m.end();depth=1
        while depth:
            c=s[j]
            if c=='\\': j+=2; continue
            if c=='{': depth+=1
            elif c=='}': depth-=1
            j+=1
        arg=s[m.end():j-1]
        if m.group(1)=='add': out.append('\\textcolor{red}{'+expand(arg)+'}')
        i=j
    return ''.join(out)
src=expand(src)
import re as _re
labs=dict(_re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}',open('/home/user/btp/paper/main_diff.aux').read()))
src=_re.sub(r'\\ref\{([^}]*)\}',lambda m: labs.get(m.group(1),'??').replace('\\mbox  {','').replace('}',''),src)
src=re.sub(r'\\DIF(add|del|mod)(begin|end)(FL)?\b ?','',src)
src=src.replace('\\color{red}\\begin{tabular}','\\begin{tabular}')
# drop the deleted-comment lines latexdiff leaves
src='\n'.join(l for l in src.split('\n') if not l.startswith('%DIF'))
src=src.replace('{figure*}','{figure}').replace('{table*}','{table}')
open('/tmp/hl/expanded.tex','w').write(src) # DUMP
M.OUT='/mnt/project-files/paper/IITCEE_1870_revised_highlighted.docx'
# monkeypatch convert to add lua filter
orig=pypandoc.convert_file
def conv(*a,**k):
    k['extra_args']=[x for x in k['extra_args'] if not x.startswith('--number-sections')]+['--lua-filter=/tmp/hl/red.lua']
    return orig(*a,**k)
pypandoc.convert_file=conv
real_open=open
import builtins
def fake_open(p,*a,**k):
    if str(p).endswith('paper/main.tex') and 'w' not in ''.join(a)+k.get('mode',''):
        import io; return io.StringIO(src)
    return real_open(p,*a,**k)
M.open=fake_open
M.main()
# style + table + new refs
f=M.OUT
z=zipfile.ZipFile(f); files={n:z.read(n) for n in z.namelist()}; z.close()
st=files['word/styles.xml'].decode()
if 'w:styleId="RedText"' in st:
    import re as _r
    st=_r.sub(r'(<w:style [^>]*w:styleId="RedText">(?:(?!</w:style>).)*?)(</w:style>)',r'\1<w:rPr><w:color w:val="FF0000"/></w:rPr>\2',st,count=1,flags=_r.S)
    assert 'FF0000' in st
else:
    st=st.replace('</w:styles>','<w:style w:type="character" w:customStyle="1" w:styleId="RedText"><w:name w:val="RedText"/><w:rPr><w:color w:val="FF0000"/></w:rPr></w:style></w:styles>')
files['word/styles.xml']=st.encode()
with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in files.items(): z.writestr(n,b)
from docx import Document
from docx.shared import RGBColor
d=Document(f)
def red_par(p):
    for r in p.runs: r.font.color.rgb=RGBColor(0xFF,0,0)
for t in d.tables:
    if 'Task-MoE' in ''.join(c.text for row in t.rows for c in row.cells):
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs: red_par(p)
keys=['Beyond Distillation','Mixture of LoRA Experts','LLaVA-MoLE','MoE-LLaVA','SmolVLM','Activation-aware','MQuant','SPEED-Q','Rethinking Small','Unified Adaptive Distillation']
n=0
refs=False
for p in d.paragraphs:
    if p.text.strip().lower().endswith('references'): refs=True; continue
    if refs and any(k.lower() in p.text.lower() for k in keys): red_par(p); n+=1
# caption of table I
for p in d.paragraphs:
    if 'Comparison with related approaches' in p.text: red_par(p)
d.save(f)
print('red refs',n)
