"""Inline SVG pictures and refresher boxes shared by the docs pages (scout theme).
Every figure uses CSS classes defined in STYLE, so it follows the page palette."""
import json

STYLE = '''<style>
.vz{display:block;width:100%;height:auto;margin:.2rem 0;font-family:var(--f-mono)}
.vz text{font-size:11px;fill:var(--ink)}.vz .tl{font-family:var(--f-head);font-weight:700;font-size:13px}
.vz .mut{fill:var(--muted)}.vz .wht{fill:#fff}.vz .sm{font-size:9.5px}.vz .big{font-size:15px;font-weight:700}
.vz .ca{fill:#dfe8f2;stroke:var(--blue);stroke-width:1.6}.vz .cb{fill:#d8efeb;stroke:var(--teal);stroke-width:1.6}
.vz .ok{fill:#dcf0d5;stroke:var(--green);stroke-width:1.8}.vz .gap{fill:#f9ddd5;stroke:var(--red);stroke-width:1.8}
.vz .part{fill:#fbe5c8;stroke:var(--amber);stroke-width:1.8}.vz .nb{fill:var(--card);stroke:var(--ink);stroke-width:1.6}
.vz .dk{fill:var(--panel);stroke:var(--ink)}.vz .hl{fill:var(--amber);stroke:var(--ink);stroke-width:1.4}
.vz .ln{stroke:var(--ink);stroke-width:1.5;fill:none}.vz .lnm{stroke:var(--muted-dim);stroke-width:1.2;fill:none}
.vz .lok{stroke:var(--green);stroke-width:2.4;fill:none}.vz .lgap{stroke:var(--red);stroke-width:2.6;fill:none}
.vz .lpart{stroke:var(--amber);stroke-width:2.4;fill:none;stroke-dasharray:6 4}.vz .lb{stroke:var(--blue);stroke-width:1.8;fill:none}
.vz .cell{fill:var(--card);stroke:var(--line-card)}.vz .on{fill:var(--ink)}.vz .onh{fill:var(--amber)}
.pic{background:#fbf6ea;border:2px solid var(--ink);padding:.6rem .7rem .4rem;margin:.6rem 0 .8rem}
.pic figcaption{font-size:.9rem;line-height:1.4;color:var(--body);margin-top:.3rem}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr));gap:.6rem;margin:.6rem 0}
.steps figure{margin:0;background:var(--card);border:2px solid var(--ink);padding:.5rem .6rem}
.steps figcaption{font-size:.86rem;line-height:1.35;margin-top:.25rem}.steps b.n{font-family:var(--f-mono);color:var(--teal)}
.refresh{background:var(--card);border:2px solid var(--ink);border-left:8px solid var(--blue);padding:.55rem .8rem;margin:.7rem 0;font-size:.95rem}
.refresh summary{cursor:pointer;font-family:var(--f-mono);font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--blue)}
.refresh p{margin:.35rem 0}.idea{font-size:1.06rem;line-height:1.5;margin:.4rem 0 .6rem}
.try{background:#fbf6ea;border:2px dashed var(--ink);padding:.7rem .8rem;margin:.8rem 0}
.try table{border-collapse:collapse;font-size:.85rem;margin:.4rem 0}.try td,.try th{border:1px solid var(--line-card);padding:.25rem .4rem;text-align:center}
.try td.t{cursor:pointer;min-width:2.2rem;font-family:var(--f-mono)}.try td.t.on{background:var(--ink);color:var(--cream)}
.try td.c{cursor:pointer;font-weight:700}.try td.c.y{background:#dcf0d5}.try td.c.n{background:#f9ddd5}
.try .out{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr));gap:.5rem;margin-top:.4rem}
.try .out div{background:var(--card);border:2px solid var(--ink);padding:.4rem .55rem;font-size:.9rem}
.try .out b{font-family:var(--f-mono);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);display:block}
.try button{font:inherit;font-size:.85rem;border:2px solid var(--ink);background:var(--amber);padding:.2rem .6rem;cursor:pointer}
.legendrow{display:flex;flex-wrap:wrap;gap:.8rem;font-size:.82rem;margin:.2rem 0}.legendrow i{display:inline-block;width:.9rem;height:.9rem;border:1.5px solid var(--ink);vertical-align:-2px;margin-right:.3rem}
</style>'''

def svg(w, h, body, label):
    return (f'<svg class="vz" viewBox="0 0 {w} {h}" role="img" aria-label="{label}">'
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink)"/></marker></defs>' + body + '</svg>')

def box(x, y, w, h, cls='nb', rx=3):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"/>'

def tx(x, y, s, cls='', anchor='start'):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{s}</text>'

def ln(x1, y1, x2, y2, cls='ln', arrow=False):
    return f'<path d="M{x1},{y1} L{x2},{y2}" class="{cls}"{" marker-end=&quot;url(#ah)&quot;" if arrow else ""}/>'.replace('&quot;', '"')

def chips(x, y, tags, hl=(), cls='nb', hcls='hl'):
    out, cx = [], x
    for t in tags:
        w = 7 * len(t) + 12
        out.append(box(cx, y, w, 18, hcls if t in hl else cls, 9) + tx(cx + w / 2, y + 13, t, 'sm', 'middle'))
        cx += w + 5
    return ''.join(out), cx

def fig(svg_html, cap):
    return f'<figure class="pic">{svg_html}<figcaption>{cap}</figcaption></figure>'

def steps(items):
    return '<div class="steps">' + ''.join(
        f'<figure>{s}<figcaption><b class="n">{i}.</b> {c}</figcaption></figure>' for i, (s, c) in enumerate(items, 1)) + '</div>'

def refresher(title, body):
    return f'<details class="refresh"><summary>Refresher: {title}</summary>{body}</details>'

def legend(items):
    return '<div class="legendrow">' + ''.join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + '</div>'

LEG = legend([('#dfe8f2', 'corpus A item (e.g. a regulation requirement)'), ('#d8efeb', 'corpus B item (e.g. a policy clause)'),
              ('#dcf0d5', 'covered'), ('#fbe5c8', 'partly covered'), ('#f9ddd5', 'gap or wrong')])

# ---------------------------------------------------------------- the problem picture
def problem():
    A = ['A1 report trades daily', 'A2 margin for funds', 'A3 cross-border fund report', 'A4 keep records 5 years']
    B = ['B1 daily trade reporting', 'B2 fund margin policy', 'B3 record retention 7 yrs']
    b = tx(10, 18, 'Corpus A: regulation', 'tl') + tx(410, 18, 'Corpus B: policies or code', 'tl')
    ya = [32, 82, 132, 182]; yb = [32, 82, 182]
    cl = ['ok', 'part', 'gap', 'ok']
    for i, s in enumerate(A): b += box(10, ya[i], 220, 34, cl[i] if i != 3 else 'ca') + tx(20, ya[i] + 21, s)
    for i, s in enumerate(B): b += box(410, yb[i], 220, 34, 'cb') + tx(420, yb[i] + 21, s)
    b += ln(230, 49, 410, 49, 'lok') + ln(230, 99, 410, 99, 'lpart') + ln(230, 199, 410, 99, 'lgap') + ln(230, 199, 410, 199, 'lok')
    b += tx(320, 42, '1 covered?', 'sm', 'middle') + tx(320, 92, '2 only partly?', 'sm', 'middle')
    b += tx(420, 142, '3 gap: nothing covers A3,', 'sm') + tx(420, 158, 'though its pieces are covered', 'sm mut')
    b += tx(300, 230, '4 wrong link? A4 → B2', 'sm', 'middle')
    return fig(svg(640, 240, b, 'two corpora with an existing mapping and four questions'),
               'Two corpora and a mapping that mostly exists already. The four questions on this page: is each item really covered (1), fully or only in part (2), what is not covered at all, including combinations (3), and which existing links are wrong (4).') + LEG

# ---------------------------------------------------------------- FCA
POL = {'B1': ['fund', 'must', 'report'], 'B2': ['cross-border', 'dealer', 'must', 'report'], 'B3': ['cross-border', 'fund', 'must']}
TAGS = ['cross-border', 'dealer', 'fund', 'must', 'report']
E1 = ['cross-border', 'fund', 'must', 'report']

def cross_table(rows, cols, hl_cols=(), hl_rows=(), x0=110, y0=40, cw=72, rh=24, title=''):
    b = tx(10, 18, title, 'tl') if title else ''
    for j, c in enumerate(cols):
        b += tx(x0 + j * cw + cw / 2, y0 - 10, c, 'sm', 'middle') + (box(x0 + j * cw + 2, y0 - 6, cw - 4, 4, 'hl', 1) if c in hl_cols else '')
    for i, (name, tags, cls) in enumerate(rows):
        y = y0 + i * rh
        b += box(10, y + 2, 90, rh - 4, cls) + tx(55, y + rh / 2 + 4, name, 'sm', 'middle')
        for j, c in enumerate(cols):
            on = c in tags
            b += box(x0 + j * cw + 2, y + 2, cw - 4, rh - 4, ('onh' if (on and (c in hl_cols or name in hl_rows)) else 'on') if on else 'cell', 2)
    return b

def fca_steps():
    rows = [(k, v, 'cb') for k, v in POL.items()]
    s1 = svg(480, 130, cross_table(rows, TAGS, title='Policy clauses × tags'), 'cross table of policy clauses and tags')
    rows2 = rows + [('A3 (req.)', E1, 'gap')]
    b2 = cross_table(rows2, TAGS, hl_rows=('A3 (req.)',), title='Lay the requirement under them')
    b2 += tx(10, 152, 'each clause has 3 of the 4 tags; none has all 4', 'sm mut')
    s2 = svg(480, 160, b2, 'requirement row compared with policy rows')
    # lattice
    N = {'{must}': (240, 30, 'B1 B2 B3'), '{must,report}': (90, 85, 'B1 B2'), '{fund,must}': (240, 85, 'B1 B3'),
         '{cross-border,must}': (390, 85, 'B2 B3'), 'B1': (90, 145, 'fund must report'), 'B2': (240, 145, 'xb dealer must report'),
         'B3': (390, 145, 'xb fund must'), 'nothing': (240, 205, 'all tags together')}
    E = [('{must}', '{must,report}'), ('{must}', '{fund,must}'), ('{must}', '{cross-border,must}'),
         ('{must,report}', 'B1'), ('{must,report}', 'B2'), ('{fund,must}', 'B1'), ('{fund,must}', 'B3'),
         ('{cross-border,must}', 'B2'), ('{cross-border,must}', 'B3'), ('B1', 'nothing'), ('B2', 'nothing'), ('B3', 'nothing')]
    b3 = ''.join(ln(N[a][0], N[a][1] + 12, N[c][0], N[c][1] - 12, 'lnm') for a, c in E)
    for k, (x, y, sub) in N.items():
        cls = 'gap' if k == 'nothing' else 'cb'
        b3 += box(x - 70, y - 12, 140, 26, cls) + tx(x, y + 1, k, 'sm', 'middle') + tx(x, y + 11, sub, 'sm mut', 'middle')
    b3 += box(400, 192, 72, 24, 'hl') + tx(436, 208, 'A3 lands', 'sm', 'middle') + ln(400, 204, 312, 206, 'ln', True)
    s3 = svg(480, 225, b3, 'concept lattice of the policy clauses')
    return steps([(s1, 'Write the policy side as a table: which clause carries which tag.'),
                  (s2, 'Put the requirement under it. Each policy clause shares 3 of its 4 tags, so nearest-neighbour scores look fine.'),
                  (s3, 'The lattice lists every tag combination some group of clauses shares. A3’s full combination only appears at the bottom, “no clause”. That is the gap, and the missing tag for each near miss is the reason.')])

REF_LATTICE = refresher('partial orders and lattices',
 '<p>A <b>partial order</b> is “is contained in” between sets: {must} sits above {must, report} because every clause with both tags also has must. A <b>lattice</b> is a partial order where any two items have a lowest common item above them and a highest one below them.</p>'
 '<p>In formal concept analysis each node is a <b>concept</b>: a group of clauses and exactly the tags they all share. Going down adds tags and drops clauses. A requirement is fully covered only if its whole tag set is the shared set of some non-empty group of clauses.</p>')

REF_JACCARD = refresher('Jaccard similarity',
 '<p>Jaccard = shared tags ÷ all tags of the two items. A3 and B2 share 3 tags out of 5 in total, so Jaccard is 0.6. It is a single number, so it cannot tell “almost covered by one clause” from “covered piece by piece by three clauses, never together”.</p>')

# ---------------------------------------------------------------- toy requirements (family A)
REQ = [('R1', ['report', 'dealer'], 1), ('R2', ['report', 'dealer', 'deadline'], 1), ('R3', ['report', 'fund'], 1),
       ('R4', ['report', 'fund', 'cross-border'], 0), ('R5', ['fund', 'cross-border', 'deadline'], 0),
       ('R6', ['dealer', 'cross-border'], 1), ('R7', ['report', 'dealer'], 0), ('R8', ['report', 'fund', 'cross-border', 'deadline'], 0)]
RT = ['report', 'fund', 'dealer', 'cross-border', 'deadline']

def jsm_pic():
    b = tx(10, 18, 'Not covered (positive examples)', 'tl') + tx(340, 18, 'Covered (negative examples)', 'tl')
    hl = ('cross-border', 'fund')
    pos = [r for r in REQ if r[2] == 0 and r[0] != 'R7']; neg = [r for r in REQ if r[2] == 1 and r[0] != 'R1']
    for i, (n, t, _) in enumerate(pos):
        y = 30 + i * 30; b += box(10, y, 36, 20, 'gap') + tx(28, y + 14, n, 'sm', 'middle') + chips(52, y + 1, t, hl)[0]
    for i, (n, t, _) in enumerate(neg):
        y = 30 + i * 30; b += box(340, y, 36, 20, 'ok') + tx(358, y + 14, n, 'sm', 'middle')
        c, w = chips(382, y + 1, t, ()); b += c
        has = [h for h in hl if h in t]
        b += tx(w + 4, y + 14, 'has ' + ', '.join(has) if has else 'has neither', 'sm mut')
    b += box(10, 130, 310, 46, 'hl') + tx(20, 148, 'Reason: {cross-border, fund}', 'big') + tx(20, 166, 'shared by every gap, held by no covered item', 'sm')
    b += box(340, 130, 290, 46, 'nb') + tx(350, 148, 'Reads as a reason:', 'sm') + tx(350, 166, '“no policy on cross-border fund reporting”', 'sm')
    return fig(svg(690, 186, b, 'JSM hypothesis from uncovered and covered requirements'),
               'JSM looks for what the uncovered items have in common (the similarity step), then throws out any candidate that also appears in a covered item (the counterexample check). What survives is a reason for the gaps, not just a list of them.')

def rough_pic():
    b = ''
    buckets = [(10, 'Definitely covered', 'ok', ['R2', 'R3', 'R6']), (220, 'Boundary: tags cannot decide', 'part', ['R1', 'R7']),
               (430, 'Definitely not covered', 'gap', ['R4', 'R5', 'R8'])]
    for x, t, c, items in buckets:
        b += box(x, 26, 200, 120, c) + tx(x + 100, 18, t, 'tl', 'middle')
        for i, r in enumerate(items):
            b += box(x + 14 + i * 62, 50, 52, 26, 'nb') + tx(x + 40 + i * 62, 67, r, '', 'middle')
    b += tx(320, 100, 'R1 and R7: both {report, dealer}', 'sm', 'middle') + tx(320, 116, 'mapping covers R1, not R7', 'sm', 'middle')
    b += tx(320, 136, '→ a wrong link or a missing tag', 'sm', 'middle')
    b += tx(110, 100, 'every look-alike', 'sm mut', 'middle') + tx(110, 116, 'is covered', 'sm mut', 'middle')
    b += tx(530, 100, 'no look-alike', 'sm mut', 'middle') + tx(530, 116, 'is covered', 'sm mut', 'middle')
    return fig(svg(640, 156, b, 'rough set buckets'),
               'Group requirements that look the same on their tags. If the whole group gets the same coverage call, it is decided. If not, it sits on the boundary, and that is exactly where to look for a mapping error. Here 3 of 5 “covered” items are definite, so accuracy is 0.6.')

def deadend_pic():
    rows = [(n, t, 'ok' if y else 'gap') for n, t, y in REQ if n not in ('R1', 'R7')]
    rows.sort(key=lambda r: r[2] != 'ok')
    b = cross_table(rows, RT, hl_cols=('cross-border', 'fund'), x0=110, cw=78, title='Keep only two columns: cross-border and fund')
    b += tx(10, 200, 'covered rows: (–,–) (–,fund) (xb,–)   gap rows: (xb,fund) every time', 'sm')
    return fig(svg(520, 210, b, 'dead-end test columns highlighted'),
               'A test is a set of columns that still tells every covered row from every gap row. A dead-end test is one you cannot shrink. {cross-border, fund} is one: two tags already decide coverage on this mapping. Cross-border is in all three dead-end tests, so that is the axis the gaps line up on.')

REF_TEST = refresher('tests and dead-end tests',
 '<p>Yablonsky’s school was checking electric circuits: which few measurements tell a good circuit from each kind of faulty one? A <b>test</b> is a set of features on which no two items of different classes look the same. A <b>dead-end test</b> (also called an irredundant test, or a typical testor) is a test where dropping any feature breaks it.</p>'
 '<p>Listing all dead-end tests is listing every minimal explanation of the split. Features in all of them are indispensable.</p>')

REF_ROUGH = refresher('rough sets',
 '<p>Pawlak’s idea: if you can only see items through some attributes, some sets can only be described roughly. The <b>lower approximation</b> holds items surely in the set (all look-alikes are in it). The <b>upper approximation</b> holds items possibly in it (some look-alike is in it). The difference is the <b>boundary</b>. Accuracy = size of lower ÷ size of upper.</p>')

def try_it():
    data = json.dumps([[n, t, y] for n, t, y in REQ]); tags = json.dumps(RT)
    return ('<div class="try" id="try-a"><b>Try it.</b> Click a tag cell to add or remove that tag, or the last column to flip the existing mapping’s call. The three results recompute.'
            '<div class="table-wrap"><table id="tt"></table></div><button type="button" id="treset">Reset</button>'
            '<div class="out"><div><b>Rough sets</b><span id="o-rough"></span></div><div><b>JSM hypotheses for the gaps</b><span id="o-jsm"></span></div><div><b>Dead-end tests</b><span id="o-dead"></span></div></div></div>'
            '<script>{const T=' + tags + ',D0=' + data + ';let D=JSON.parse(JSON.stringify(D0));'
            'const tb=document.getElementById("tt");'
            'const key=r=>T.filter(t=>r[1].includes(t)).join("|");'
            'function sub(a,b){return a.every(x=>b.includes(x))}'
            'function combos(n){const o=[];for(let m=1;m<(1<<n);m++)o.push(T.filter((_,i)=>m>>i&1));return o.sort((a,b)=>a.length-b.length)}'
            'function draw(){tb.innerHTML="<tr><th></th>"+T.map(t=>"<th>"+t+"</th>").join("")+"<th>mapping</th></tr>"+D.map((r,i)=>"<tr><th>"+r[0]+"</th>"+T.map(t=>"<td class=\\"t"+(r[1].includes(t)?" on":"")+"\\" data-r=\\""+i+"\\" data-t=\\""+t+"\\">"+(r[1].includes(t)?"■":"")+"</td>").join("")+"<td class=\\"c "+(r[2]?"y":"n")+"\\" data-r=\\""+i+"\\">"+(r[2]?"covered":"gap")+"</td></tr>").join("");calc()}'
            'tb.addEventListener("click",e=>{const c=e.target.closest("td");if(!c)return;const r=D[+c.dataset.r];if(c.dataset.t){const t=c.dataset.t;r[1]=r[1].includes(t)?r[1].filter(x=>x!==t):r[1].concat([t])}else r[2]=1-r[2];draw()});'
            'document.getElementById("treset").addEventListener("click",()=>{D=JSON.parse(JSON.stringify(D0));draw()});'
            'function calc(){const g={};D.forEach(r=>(g[key(r)]=g[key(r)]||[]).push(r));const lo=[],up=[];Object.values(g).forEach(c=>{const all=c.every(r=>r[2]),any=c.some(r=>r[2]);c.forEach(r=>{if(all)lo.push(r[0]);if(any)up.push(r[0])})});'
            'const bd=up.filter(x=>!lo.includes(x));document.getElementById("o-rough").textContent=" definitely covered: "+(lo.join(", ")||"none")+"; boundary: "+(bd.join(", ")||"none")+"; accuracy "+(up.length?(lo.length/up.length).toFixed(2):"n/a");'
            'const C=D.filter(r=>!bd.includes(r[0])),P=C.filter(r=>!r[2]).map(r=>r[1]),N=C.filter(r=>r[2]).map(r=>r[1]);let H=[];'
            'for(let m=3;m<(1<<P.length);m++){const s=P.filter((_,i)=>m>>i&1);if(s.length<2)continue;const h=T.filter(t=>s.every(p=>p.includes(t)));if(h.length&&!N.some(n=>sub(h,n))&&!H.some(x=>x.join()===h.join()))H.push(h)}'
            'H=H.filter(h=>!H.some(g=>g.length<h.length&&sub(g,h)));document.getElementById("o-jsm").textContent=" "+(H.map(h=>"{"+h.join(", ")+"}").join("; ")||"none found");'
            'const sep=S=>C.every(a=>C.every(b=>a[2]===b[2]||S.some(t=>a[1].includes(t)!==b[1].includes(t))));const ts=combos(T.length).filter(sep);const dd=ts.filter(s=>!ts.some(u=>u.length<s.length&&sub(u,s)));'
            'document.getElementById("o-dead").textContent=" "+(dd.map(h=>"{"+h.join(", ")+"}").join("; ")||"none: covered and gap rows look identical")}'
            'draw()}</script>')

# ---------------------------------------------------------------- natural logic
def rel_icon(x, y, kind, label):
    b = ''
    if kind == 'eq': b += f'<circle cx="{x}" cy="{y}" r="16" class="ca"/><circle cx="{x}" cy="{y}" r="16" class="cb" style="fill-opacity:.5"/>'
    if kind == 'fwd': b += f'<circle cx="{x}" cy="{y}" r="18" class="cb"/><circle cx="{x}" cy="{y+4}" r="9" class="ca"/>'
    if kind == 'rev': b += f'<circle cx="{x}" cy="{y}" r="18" class="ca"/><circle cx="{x}" cy="{y+4}" r="9" class="cb"/>'
    if kind == 'neg': b += f'<rect x="{x-20}" y="{y-16}" width="40" height="32" class="cb"/><path d="M{x-20},{y-16} h20 v32 h-20z" class="ca"/>'
    if kind == 'alt': b += f'<circle cx="{x-9}" cy="{y}" r="9" class="ca"/><circle cx="{x+9}" cy="{y}" r="9" class="cb"/><rect x="{x-20}" y="{y-16}" width="40" height="32" class="lnm"/>'
    if kind == 'cov': b += f'<rect x="{x-20}" y="{y-16}" width="40" height="32" class="lnm"/><circle cx="{x-6}" cy="{y}" r="15" class="ca" style="fill-opacity:.7"/><circle cx="{x+6}" cy="{y}" r="15" class="cb" style="fill-opacity:.7"/>'
    if kind == 'ind': b += f'<circle cx="{x-6}" cy="{y}" r="12" class="ca" style="fill-opacity:.7"/><circle cx="{x+6}" cy="{y}" r="12" class="cb" style="fill-opacity:.7"/>'
    return b + tx(x, y + 32, label, 'sm', 'middle')

def natlog_seven():
    items = [('eq', '≡ same'), ('fwd', '⊏ narrower'), ('rev', '⊐ broader'), ('neg', '^ negation'), ('alt', '| excludes'), ('cov', '‿ cover'), ('ind', '# independent')]
    b = ''.join(rel_icon(45 + i * 88, 36, k, l) for i, (k, l) in enumerate(items))
    return svg(640, 82, b, 'the seven natural logic relations as Venn pictures')

def natlog_pic():
    b = tx(10, 18, 'Requirement', 'tl') + tx(470, 18, 'Policy clause', 'tl')
    b += box(10, 28, 200, 50, 'ca') + tx(20, 48, 'all uncleared swaps:', 'sm') + tx(20, 64, 'dealer reports in 1 day', 'sm')
    b += box(470, 28, 160, 50, 'cb') + tx(480, 48, 'uncleared swaps with', 'sm') + tx(480, 64, 'financial end users …', 'sm')
    ed = [('scope', 'all → with fin. end users', '⊐'), ('actor', 'dealer → dealer', '≡'), ('deadline', '1 day → 1 day', '≡')]
    for i, (k, d, r) in enumerate(ed):
        x = 222 + i * 82; b += box(x, 34, 74, 40, 'part' if r != '≡' else 'nb') + tx(x + 37, 50, k, 'sm', 'middle') + tx(x + 37, 66, r, 'big', 'middle')
        b += ln(x - 8 if i else 212, 54, x, 54, 'ln', True)
    b += ln(468 - 8 + 8, 54, 468, 54, 'ln')
    b += box(170, 96, 300, 34, 'part') + tx(320, 117, 'join: ⊐ then ≡ then ≡ = ⊐ → covered only in part', 'sm', 'middle')
    b += tx(320, 148, 'and the scope edit says which part is missing', 'sm mut', 'middle')
    return fig(svg(640, 156, b, 'natural logic edit chain'),
               'Turn the requirement into the policy clause by small edits. Each edit has one of seven relations; a fixed table composes them. The answer is a direction with a proof: here the policy covers only the financial-end-user slice.')

REF_SETS = refresher('the seven set relations', natlog_seven() +
 '<p>Think of each clause as the set of situations where it applies. Two sets can be equal, one inside the other (either way), exact complements, disjoint but not covering everything, covering everything but overlapping, or none of these. MacCartney and Manning showed how to compose them along a chain of edits with a fixed join table, much like multiplying signs.</p>')

# ---------------------------------------------------------------- Hohfeld
def hohfeld_pic():
    b = ''
    pos = {'duty': (70, 40), 'right': (250, 40), 'privilege': (70, 120), 'no-right': (250, 120)}
    pos2 = {'power': (450, 40), 'liability': (630, 40), 'immunity': (450, 120), 'disability': (630, 120)}
    for d in (pos, pos2):
        for k, (x, y) in d.items(): b += box(x - 55, y - 14, 110, 28, 'nb') + tx(x, y + 4, k, '', 'middle')
    for a, c in (('duty', 'right'), ('privilege', 'no-right')): b += ln(pos[a][0] + 55, pos[a][1], pos[c][0] - 55, pos[c][1], 'lok', True)
    for a, c in (('power', 'liability'), ('immunity', 'disability')): b += ln(pos2[a][0] + 55, pos2[a][1], pos2[c][0] - 55, pos2[c][1], 'lok', True)
    b += tx(160, 20, 'correlative', 'sm mut', 'middle') + tx(540, 20, 'correlative', 'sm mut', 'middle')
    b += tx(10, 80, 'Party X has …', 'sm mut') + tx(195, 80, '… exactly when Party Y has', 'sm mut')
    b += box(10, 156, 300, 50, 'ca') + tx(20, 176, 'A: “The dealer must give the', 'sm') + tx(20, 192, 'client its margin figures.”  duty(dealer→client)', 'sm')
    b += box(390, 156, 300, 50, 'cb') + tx(400, 176, 'B: “A client may request its', 'sm') + tx(400, 192, 'margin figures.”  right(client←dealer)', 'sm')
    b += ln(310, 181, 390, 181, 'lok')
    b += tx(350, 222, 'a plain text match misses this; the correlative join pairs duty with right', 'sm', 'middle')
    return fig(svg(700, 230, b, 'Hohfeld correlatives'),
               'Hohfeld’s eight legal relations come in correlative pairs: one party’s duty is the other party’s right. Regulation is often written as a duty on the firm; policies and client terms often as a right of the client. Typing each clause lets the graph join the two sides of the same relation.')

REF_HOH = refresher('Hohfeld in one minute',
 '<p>Hohfeld (1913) split vague “rights” into eight precise relations between two parties. Correlatives always come together: <b>duty ↔ right</b>, <b>privilege ↔ no-right</b>, <b>power ↔ liability</b>, <b>immunity ↔ disability</b>. If X has a duty toward Y, Y has a right against X, and the two sentences describe one fact. LegalRuleML encodes these types in a standard schema.</p>')

# ---------------------------------------------------------------- solver
def solver_pic(first):
    us = lambda d, a, e, c: d and a and not c
    eu = lambda d, a, e, c: a and not c and e
    b = tx(10, 18, 'All 16 combinations of four yes/no facts', 'tl')
    cols = [(0, 0), (0, 1), (1, 0), (1, 1)]
    b += tx(222, 40, 'dealer / above threshold:', 'sm mut', 'end')
    for j, (d, a) in enumerate(cols): b += tx(260 + j * 70, 40, f'{"yes" if d else "no"} / {"yes" if a else "no"}', 'sm', 'middle')
    n = 0
    for i, (e, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        b += tx(220, 68 + i * 34, f'EU party {"yes" if e else "no"}, cleared {"yes" if c else "no"}', 'sm', 'end')
        for j, (d, a) in enumerate(cols):
            u, v = bool(us(d, a, e, c)), bool(eu(d, a, e, c))
            cls = 'ok' if u == v else 'gap'; n += u != v
            b += box(230 + j * 70, 50 + i * 34, 60, 28, cls)
            b += tx(260 + j * 70, 68 + i * 34, ('both' if u else 'neither') if u == v else ('US only' if u else 'EU only'), 'sm', 'middle')
    b += tx(520, 80, f'{n} of 16 disagree', 'big') + tx(520, 98, f'= {100*n/16:.1f}% of cases', 'sm') + tx(520, 130, 'each red cell is', 'sm mut') + tx(520, 146, 'a concrete example', 'sm mut') + tx(520, 162, 'a lawyer can check', 'sm mut')
    return svg(690, 190, b, 'grid of fact patterns with disagreements')

def solver_fig(sol):
    f = sol['first']
    return fig(solver_pic(f), f'Write both rules as small programs over the same facts. A solver finds a red cell, such as dealer {f["dealer"]}, above threshold {f["above_threshold"]}, EU counterparty {f["eu_counterparty"]}, cleared {f["cleared"]}: the US rule says no obligation, the EU rule says yes. Model counting colours the whole grid, so “partly covered” gets a size: one red cell is an obligation only the EU rule imposes, the other one only the US rule imposes.')

REF_SAT = refresher('solvers and model counting',
 '<p>A <b>SAT or SMT solver</b> answers “is there any assignment of the facts that makes this formula true?” and, if yes, gives one. Ask it for facts where rule A and rule B disagree, and it hands back a counterexample. <b>Model counting</b> asks “how many assignments?”; ApproxMC estimates that with a guaranteed error bound, so you get the share of situations where the rules differ.</p>')

# ---------------------------------------------------------------- permutation sync
def sync_pic(interactive=True):
    C = [('Regulation', 120, 50), ('Policy', 520, 50), ('Procedure', 520, 230), ('Code', 120, 230)]
    edges = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)]
    b = ''
    for k, (i, j) in enumerate(edges):
        x1, y1 = C[i][1], C[i][2]; x2, y2 = C[j][1], C[j][2]
        b += f'<path d="M{x1},{y1} L{x2},{y2}" class="{"lgap" if (i, j) == (0, 3) else "lok"} se" data-e="{k}" style="cursor:pointer;stroke-width:5"/>'
    for n, x, y in C:
        b += box(x - 62, y - 26, 124, 52, 'nb') + tx(x, y - 8, n, 'tl', 'middle')
        for d in range(3): b += f'<circle cx="{x - 24 + d * 24}" cy="{y + 12}" r="8" class="{["ca","cb","part"][d]}"/>' + tx(x - 24 + d * 24, y + 16, str(d + 1), 'sm', 'middle')
    b += box(180, 130, 280, 38, 'nb') + tx(320, 145, 'Regulation → Code swaps clauses 2 and 3', 'sm', 'middle') + tx(320, 160, 'both triangles through that edge fail', 'sm mut', 'middle')
    s = svg(640, 280, b, 'four mapped corpora as a graph; one wrong edge')
    if not interactive:
        return s
    return ('<div class="try" id="try-sync"><b>Try it.</b> Click an edge to mark that existing map as wrong (red) or right (green). Each triangle of corpora is a cycle: going round it should bring every clause home. The method trusts what most cycles agree on.' + s +
            '<p id="sync-out" style="margin:.3rem 0"></p></div>'
            '<script>{const ed=[[0,1],[1,2],[2,3],[0,3],[0,2],[1,3]],N=["Regulation","Policy","Procedure","Code"],tri=[[0,1,2],[0,1,3],[0,2,3],[1,2,3]];'
            'const box=document.getElementById("try-sync"),out=document.getElementById("sync-out");let bad=new Set([3]);'
            'function e(a,b){return ed.findIndex(x=>(x[0]===a&&x[1]===b)||(x[0]===b&&x[1]===a))}'
            'function run(){box.querySelectorAll(".se").forEach(p=>{p.setAttribute("class",(bad.has(+p.dataset.e)?"lgap":"lok")+" se")});'
            'const fail=tri.filter(t=>[e(t[0],t[1]),e(t[1],t[2]),e(t[0],t[2])].some(x=>bad.has(x)));'
            'const score=ed.map((_,k)=>tri.filter(t=>[e(t[0],t[1]),e(t[1],t[2]),e(t[0],t[2])].includes(k)).filter(t=>fail.includes(t)).length);'
            'const flag=ed.map((_,k)=>k).filter(k=>score[k]===2);'
            'out.textContent=fail.length+" of 4 cycles fail. Edges in 2 failing cycles (flagged): "+(flag.map(k=>N[ed[k][0]]+"→"+N[ed[k][1]]).join(", ")||"none")+". "+(bad.size>2?"Too many wrong maps for 4 corpora: the cycles can no longer outvote them.":(bad.size===0?"All cycles close.":"With one wrong map, it is the only edge in two failing cycles, so the majority finds it."))}'
            'box.addEventListener("click",ev=>{const p=ev.target.closest(".se");if(!p)return;const k=+p.dataset.e;bad.has(k)?bad.delete(k):bad.add(k);run()});run()}</script>')

def sync_steps():
    # step 1: one map as permutation matrix
    def pmx(x0, y0, p, title, cls='on'):
        b = tx(x0, y0 - 8, title, 'sm')
        for a in range(3):
            for r in range(3): b += box(x0 + a * 22, y0 + r * 22, 20, 20, (cls if p[a] == r else 'cell'), 2)
        return b
    s1 = svg(300, 110, pmx(20, 30, [0, 1, 2], 'Reg → Policy') + pmx(110, 30, [0, 1, 2], 'Policy → Code') + pmx(200, 30, [0, 2, 1], 'Reg → Code', 'onh'), 'maps as permutation matrices')
    s2 = svg(300, 110, pmx(20, 30, [0, 1, 2], 'via Policy: Reg→Code') + tx(110, 64, 'vs', 'big') + pmx(150, 30, [0, 2, 1], 'direct Reg→Code', 'onh') + tx(240, 64, '≠', 'big'), 'cycle comparison')
    b3 = ''.join(box(20 + i * 22, 30, 20, 60, 'nb') for i in range(4)) + tx(60, 22, 'stack all maps', 'sm') + ln(115, 60, 160, 60, 'ln', True) + tx(204, 104, 'top 3 eigenvectors', 'sm', 'middle')
    b3 += ''.join(box(170 + i * 24, 30, 20, 60, ['ca', 'cb', 'part'][i]) for i in range(3)) + tx(246, 64, '→ fixed', 'sm')
    s3 = svg(300, 110, b3, 'spectral step')
    return steps([(s1, 'Write each existing map as a 0/1 matrix: a dark cell means “clause in column maps to clause in row”.'),
                  (s2, 'Going Reg → Policy → Code should equal going Reg → Code directly. Here it does not.'),
                  (s3, 'Stack every map into one big matrix. Its top eigenvectors give one consistent labelling of all clauses; reading the maps back from it repairs the bad one and flags it.')])

REF_EIG = refresher('eigenvectors, the 30-second version',
 '<p>A matrix of “who maps to whom” across all corpora has a few dominant directions (top <b>eigenvectors</b>). If every map is consistent, those directions are exactly the shared clause identities. A few wrong maps are noise that barely moves them, so projecting onto them outvotes the errors. It is the same trick as PageRank or PCA: trust the dominant pattern.</p>')

def sync_chart_spec():
    import altair as alt, polars as pl
    df = pl.DataFrame({'wrong links before': ['10%', '10%', '20%', '20%', '30%', '30%'],
                       'stage': ['existing mapping', 'after sync'] * 3, 'error': [8.2, 1.0, 18.0, 9.1, 28.4, 25.0]})
    c = (alt.Chart(df.to_pandas() if False else alt.Data(values=df.to_dicts())).mark_bar()
         .encode(x=alt.X('stage:N', title=None, axis=alt.Axis(labels=False, ticks=False)), y=alt.Y('error:Q', title='pairwise error (%)'),
                 color=alt.Color('stage:N', scale=alt.Scale(range=['#df5236', '#54b441']), legend=alt.Legend(orient='bottom', title=None)),
                 column=alt.Column('wrong links before:N', title='share of wrong links put in (4 corpora, 60 clauses, 20 runs)'),
                 tooltip=['stage:N', 'error:Q'])
         .properties(width=110, height=160))
    return c.to_json()

# ---------------------------------------------------------------- audit-the-mapping pictures (watch items)
def logmap_pic():
    b = tx(10, 18, 'A’s hierarchy', 'tl') + tx(400, 18, 'B’s hierarchy', 'tl')
    b += box(60, 30, 120, 26, 'ca') + tx(120, 47, 'Reporting', 'sm', 'middle') + box(10, 90, 110, 26, 'ca') + tx(65, 107, 'Position report', 'sm', 'middle') + box(130, 90, 110, 26, 'ca') + tx(185, 107, 'Trade report', 'sm', 'middle')
    b += ln(120, 56, 65, 90, 'lnm') + ln(120, 56, 185, 90, 'lnm')
    b += box(450, 30, 120, 26, 'cb') + tx(510, 47, 'Controls', 'sm', 'middle') + box(400, 90, 110, 26, 'cb') + tx(455, 107, 'Trade reporting', 'sm', 'middle') + box(520, 90, 110, 26, 'cb') + tx(575, 107, 'Margin calls', 'sm', 'middle')
    b += ln(510, 56, 455, 90, 'lnm') + ln(510, 56, 575, 90, 'lnm') + tx(515, 84, 'disjoint', 'sm mut', 'middle')
    b += ln(240, 103, 400, 103, 'lok') + '<path d="M185,116 C300,172 480,172 575,116" class="lgap"/>' + tx(320, 188, 'Trade report → Margin calls makes it sit under two disjoint parents: LogMap drops this link', 'sm', 'middle')
    return fig(svg(640, 198, b, 'logmap repair'), 'Repair removes the fewest links needed to stop the mapping from implying a contradiction between the two hierarchies.')

def flood_pic():
    b = ''
    A = [(60, 40, 'Art. 9'), (60, 120, 'Def. 2(1)')]; B = [(580, 40, '§23.152'), (580, 120, '§23.151')]
    for x, y, t in A: b += box(x - 45, y - 14, 90, 28, 'ca') + tx(x, y + 4, t, 'sm', 'middle')
    for x, y, t in B: b += box(x - 45, y - 14, 90, 28, 'cb') + tx(x, y + 4, t, 'sm', 'middle')
    b += ln(60, 54, 60, 106, 'lnm', True) + tx(70, 84, 'cites', 'sm mut') + ln(580, 54, 580, 106, 'lnm', True) + tx(590, 84, 'cites', 'sm mut')
    b += ln(105, 120, 535, 120, 'lok') + tx(320, 112, 'definitions match well (0.9)', 'sm', 'middle')
    b += ln(105, 40, 535, 40, 'lpart') + tx(320, 32, 'articles match weakly (0.4) …', 'sm', 'middle') + tx(320, 64, '… and get a lift because what they cite matches', 'sm mut', 'middle')
    b += ln(320, 104, 320, 70, 'ln', True)
    return fig(svg(640, 140, b, 'similarity flooding'), 'Similarity flows along matching edges: two clauses that cite matching definitions look more alike. Useful mostly when building new links.')

def sheaf_pic():
    b = ''
    P = [(110, 60, 'A'), (320, 160, 'B'), (530, 60, 'C')]
    for x, y, t in P: b += f'<circle cx="{x}" cy="{y}" r="26" class="nb"/>' + tx(x, y + 5, t, 'tl', 'middle') + ''.join(box(x - 18 + k * 13, y - 52, 10, 18, ['ca', 'cb', 'part'][k], 1) for k in range(3))
    b += ln(136, 60, 504, 60, 'lok') + ln(130, 78, 298, 145, 'lok') + ln(342, 145, 510, 78, 'lpart')
    b += tx(320, 52, 'restriction maps', 'sm mut', 'middle') + tx(460, 125, 'disagreement', 'sm', 'middle') + tx(460, 140, 'measured, not just yes/no', 'sm mut', 'middle')
    return fig(svg(640, 195, b, 'sheaf consistency'), 'Each corpus holds structured data (the little bars); maps along edges say how one side’s data should look from the other. The sheaf Laplacian measures how far the whole system is from agreeing, which also works for partial and many-to-one maps.')

# ---------------------------------------------------------------- numbers
def venn_spec(points, ivs):
    import altair as alt
    band = alt.Chart(alt.Data(values=ivs)).mark_area(opacity=.35, color='#1f9e8e').encode(
        x=alt.X('score:Q', title='link score from the judge'), y=alt.Y('p0:Q', title='probability the link is right', scale=alt.Scale(domain=[0, 1])), y2='p1:Q')
    dots = alt.Chart(alt.Data(values=points)).mark_tick(thickness=2, size=10, color='#1c150d', opacity=.6).encode(
        x='score:Q', y='y:Q', tooltip=['score:Q', 'y:Q'])
    mid = alt.Chart(alt.Data(values=ivs)).mark_line(color='#1f9e8e').encode(x='score:Q', y='mid:Q')
    return (band + mid + dots).properties(width='container', height=220).to_json()

def venn_pic():
    b = tx(10, 18, 'Venn-Abers in two moves', 'tl')
    b += box(10, 30, 290, 60, 'nb') + tx(20, 50, 'Pretend the new link is WRONG,', 'sm') + tx(20, 66, 'refit isotonic regression → p0', 'sm') + tx(20, 82, '(a monotone staircase fit)', 'sm mut')
    b += box(340, 30, 290, 60, 'nb') + tx(350, 50, 'Pretend the new link is RIGHT,', 'sm') + tx(350, 66, 'refit isotonic regression → p1', 'sm') + tx(350, 82, '(same data plus one point)', 'sm mut')
    b += box(170, 108, 300, 34, 'hl') + tx(320, 130, 'report [p0, p1]: a wide gap = thin evidence', 'sm', 'middle')
    b += ln(155, 90, 260, 108, 'ln', True) + ln(485, 90, 380, 108, 'ln', True)
    return svg(640, 150, b, 'Venn-Abers procedure')

REF_CAL = refresher('calibration and isotonic regression',
 '<p>A score is <b>calibrated</b> if, among links scored 0.7, about 70% are right. Judges usually are not. <b>Isotonic regression</b> fits the best staircase that only goes up as the score goes up, mapping scores to observed hit rates. Venn-Abers fits it twice, once with each possible label for the new link, and reports both: under exchangeability one of the two is guaranteed calibrated.</p>')

def knock_spec():
    import altair as alt
    rows = []
    for f, real, fake in [('cross-border', 2.6, .4), ('fund', 1.9, .5), ('deadline', .7, .6), ('dealer', .3, .5), ('report', .2, .3)]:
        rows += [{'tag': f, 'kind': 'real tag', 'importance': real}, {'tag': f, 'kind': 'its knockoff (fake twin)', 'importance': fake}]
    return (alt.Chart(alt.Data(values=rows)).mark_bar().encode(
        y=alt.Y('tag:N', sort=['cross-border', 'fund', 'deadline', 'dealer', 'report'], title=None), x=alt.X('importance:Q', title='how much the tag helps predict a gap (illustrative)'),
        yOffset='kind:N', color=alt.Color('kind:N', scale=alt.Scale(range=['#9b8a6f', '#df5236']), legend=alt.Legend(orient='bottom', title=None)))
        .properties(width='container', height=200).to_json())

REF_FDR = refresher('false discovery rate',
 '<p>If you list 20 “reasons for gaps” and promise a <b>false discovery rate</b> of 10%, you expect about 2 of the 20 to be wrong. Knockoffs get this by giving each feature a fake twin that looks the same statistically but cannot matter. A real feature is kept only when it clearly beats its twin, and the count of twins that beat their real feature estimates how many false picks you made.</p>')

def lupi_pic():
    b = box(10, 20, 290, 120, 'nb') + tx(155, 40, 'Training (old mappings)', 'tl', 'middle')
    b += box(25, 52, 120, 30, 'ca') + tx(85, 71, 'clause pair', 'sm', 'middle') + box(160, 52, 125, 30, 'hl') + tx(222, 71, 'reviewer notes', 'sm', 'middle')
    b += box(25, 96, 260, 30, 'cb') + tx(155, 115, 'scorer learns with both', 'sm', 'middle')
    b += box(340, 20, 290, 120, 'nb') + tx(485, 40, 'Use (new clauses)', 'tl', 'middle')
    b += box(355, 52, 120, 30, 'ca') + tx(415, 71, 'clause pair', 'sm', 'middle') + box(490, 52, 125, 30, 'cell') + tx(552, 71, 'no notes yet', 'sm mut', 'middle')
    b += box(355, 96, 260, 30, 'cb') + tx(485, 115, 'same scorer, pair only', 'sm', 'middle') + ln(300, 111, 355, 111, 'ln', True)
    return fig(svg(640, 150, b, 'learning using privileged information'),
               'Vapnik’s “teacher” idea: rich information that exists only for past cases (reviewer notes, regulator preambles, audit findings) shapes training, and the model runs without it.')

def zhur_pic():
    b = tx(10, 18, 'Compare on many small tag subsets, then vote', 'tl')
    subs = [['report', 'fund'], ['fund', 'cross-border'], ['dealer', 'deadline'], ['cross-border', 'report']]
    for i, s in enumerate(subs):
        y = 30 + i * 28; c, w = chips(10, y, s); b += c
        v = 'gap' if 'cross-border' in s or s == ['report', 'fund'] else 'ok'
        b += box(260, y, 90, 20, v) + tx(305, y + 14, 'votes ' + ('gap' if v == 'gap' else 'covered'), 'sm', 'middle')
    b += box(400, 60, 220, 40, 'gap') + tx(510, 85, '3 of 4 support sets: gap', 'sm', 'middle') + ln(350, 80, 400, 80, 'ln', True)
    return fig(svg(640, 150, b, 'estimate calculation voting'), 'Zhuravlev’s estimate calculation: closeness to known cases is measured on many “support sets” of features and the votes are added up.')

# ---------------------------------------------------------------- explaining
def abd_pic():
    b = ''
    N = [(320, 30, 'cross-border?'), (180, 95, 'fund?'), (460, 95, 'dealer?'), (100, 160, 'covered'), (260, 160, 'GAP'), (400, 160, 'covered'), (540, 160, 'covered')]
    E = [(0, 1, 'yes'), (0, 2, 'no'), (1, 3, 'no'), (1, 4, 'yes'), (2, 5, 'yes'), (2, 6, 'no')]
    for a, c, l in E:
        hot = (a, c) in ((0, 1), (1, 4))
        b += ln(N[a][0], N[a][1] + 13, N[c][0], N[c][1] - 13, 'lgap' if hot else 'lnm') + tx((N[a][0] + N[c][0]) / 2 + (8 if l == 'yes' else -24), (N[a][1] + N[c][1]) / 2 + 4, l, 'sm mut')
    for i, (x, y, t) in enumerate(N):
        cls = 'gap' if t == 'GAP' else ('ok' if t == 'covered' else ('hl' if i in (0, 1) else 'nb'))
        b += box(x - 55, y - 13, 110, 26, cls) + tx(x, y + 4, t, 'sm', 'middle')
    b += box(10, 196, 620, 44, 'nb') + tx(320, 214, 'Why “gap” for R4? Smallest sufficient reason: {cross-border = yes, fund = yes}.', 'sm', 'middle') + tx(320, 231, 'Report, deadline and dealer provably do not matter.', 'sm mut', 'middle')
    return fig(svg(640, 248, b, 'abductive explanation on a small tree'),
               'An abductive explanation is the smallest set of facts that forces the decision, whatever the other facts are, checked by a solver. SHAP instead spreads credit over all features and can give weight to ones that provably do not matter.')

def banzhaf_spec():
    import altair as alt
    from math import comb
    n = 6; rows = []
    for k in range(n):
        shap = 1 / (n * comb(n - 1, k)) * comb(n - 1, k)  # total weight on all coalitions of size k
        banz = comb(n - 1, k) / 2 ** (n - 1)
        rows += [{'size': k, 'rule': 'Shapley', 'weight': round(shap, 3)}, {'size': k, 'rule': 'Banzhaf', 'weight': round(banz, 3)}]
    return (alt.Chart(alt.Data(values=rows)).mark_bar().encode(
        x=alt.X('size:O', title='size of the clause group a clause is added to (6 clauses)'), y=alt.Y('weight:Q', title='share of total weight'),
        xOffset='rule:N', color=alt.Color('rule:N', scale=alt.Scale(range=['#1f9e8e', '#e8902e']), legend=alt.Legend(orient='bottom', title=None)))
        .properties(width='container', height=190).to_json())

REF_SHAP = refresher('Shapley and Banzhaf values',
 '<p>Both ask: on average, how much does adding this clause change the judge’s score? <b>Shapley</b> gives each group size the same total weight, so the rare very small and very large groups count a lot each. <b>Banzhaf</b> counts every group equally, so most weight sits on middle-sized groups where noise averages out. Wang and Jia proved Banzhaf is the most robust of this family to a noisy score.</p>')

def dung_pic():
    b = ''
    A = {'a': (120, 50, 'Agent 1: covered by B1 (daily)'), 'b': (320, 140, 'Agent 2: B1 excludes funds'),
         'c': (520, 50, 'Agent 3: exclusion repealed in v2.3'), 'd': (120, 200, 'Agent 4: partly covered')}
    for k, (x, y, t) in A.items():
        cls = 'ok' if k in ('a', 'c', 'd') else 'gap'
        b += box(x - 110, y - 18, 220, 36, cls) + tx(x, y - 2, k, 'tl', 'middle') + tx(x, y + 12, t, 'sm', 'middle')
    b += ln(250, 125, 200, 70, 'ln', True) + tx(205, 105, 'attacks', 'sm mut') + ln(470, 70, 400, 122, 'ln', True) + tx(450, 105, 'attacks', 'sm mut')
    b += tx(320, 230, 'grounded set: c is unattacked → c defeats b → a and d survive', 'sm', 'middle')
    return fig(svg(640, 240, b, 'argument graph'), 'Agents’ claims become arguments and their rebuttals become attacks. The grounded extension is what survives when you only accept arguments defended by already-accepted ones: a sceptical verdict with its reason chain.')

def ncd_pic():
    b = tx(10, 18, 'Compressed size (bytes, illustrative)', 'tl')
    for i, (lab, v, c) in enumerate([('A alone', 210, 'ca'), ('B alone', 190, 'cb'), ('A + B together', 260, 'part'), ('A + unrelated text', 395, 'gap')]):
        y = 32 + i * 30; b += tx(10, y + 15, lab, 'sm') + box(150, y, v, 22, c, 1) + tx(155 + v, y + 15, str(v), 'sm')
    b += tx(10, 160, 'NCD(A,B) = (260 − 190) / 210 ≈ 0.33: B already “explains” most of A', 'sm')
    return fig(svg(640, 170, b, 'normalized compression distance'), 'If compressing two texts together costs little more than compressing the larger one alone, they share a lot. No model, so its mistakes differ from an embedding’s.')

def amr_pic():
    b = ''
    N = [(320, 30, 'report-01'), (160, 110, 'dealer'), (320, 110, 'trade'), (480, 110, 'daily')]
    for x, y, t in N: b += box(x - 50, y - 14, 100, 28, 'nb') + tx(x, y + 4, t, 'sm', 'middle')
    for (x, y, _), l, (dx, dy, an) in zip(N[1:], [':ARG0 who', ':ARG1 what', ':frequency'], [(-6, -6, 'end'), (6, 4, 'start'), (14, -6, 'start')]): b += ln(320, 44, x, y - 14, 'ln', True) + tx((320 + x) / 2 + dx, (44 + y) / 2 + dy, l, 'sm mut', an)
    return fig(svg(640, 135, b, 'meaning graph'), '“The dealer must report each trade daily” as a meaning graph. Smatch scores how many such triples two clauses share, so swapping who and what is caught.')

def wl_pic():
    b = ''
    N = {'Obligation': (320, 25), 'Reporting': (180, 80), 'Margin': (460, 80), 'Trade report': (110, 140), 'Position report': (250, 140)}
    for k, (x, y) in N.items(): b += box(x - 60, y - 13, 120, 26, 'hl' if k == 'Reporting' else 'nb') + tx(x, y + 4, k, 'sm', 'middle')
    for a, c in (('Obligation', 'Reporting'), ('Obligation', 'Margin'), ('Reporting', 'Trade report'), ('Reporting', 'Position report')):
        b += ln(N[a][0], N[a][1] + 13, N[c][0], N[c][1] - 13, 'lnm')
    b += tx(380, 140, 'Lin: two tags are close when their', 'sm') + tx(380, 155, 'shared parent is specific (rare)', 'sm')
    return fig(svg(640, 165, b, 'taxonomy for Lin similarity'), 'Trade report and Position report share “Reporting”, a specific parent, so Lin similarity is high; Trade report and Margin share only “Obligation”, so it is low.')

def problem_strip():
    return problem()
