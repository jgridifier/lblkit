# Redline benchmark: CFPB regulation histories

Public data only: the CFPB's machine-readable history of its regulations
(https://github.com/cfpb/regulations-xml), with every published version of each rule and,
for each final rule, the list of paragraphs it added, changed or removed.

```bash
git clone --depth 1 https://github.com/cfpb/regulations-xml
export CFPB_REGML=$PWD/regulations-xml

# real amendments: each version against the next, rendered to text / HTML / Word / PDF
python cfpb_eval.py --reg 1002,1003,1005,1024 --formats txt          # about 90 s
python cfpb_eval.py --reg 1002 --formats docx,pdf                     # PDF needs LibreOffice

# planted edits with exact truth (shall/may, numbers, dates, scope, moves, editorial)
python synthetic_eval.py --xml $CFPB_REGML/regulation/1005/2018-01305.xml --per-type 15
```

- `cfpb_render.py` turns a RegML version into paragraphs (and .txt/.html/.docx/.pdf).
- `cfpb_eval.py` truth: a paragraph is changed when its text has no identical twin on the
  other side. A tool clause is mapped back to the paragraphs it covers; precision and
  recall are over changed paragraphs. "Changed pairs matched" checks that an edited
  paragraph was paired with the same label on the other side (labels reused for different
  content are skipped). "Notice" checks the paragraphs the Federal Register notice lists.
- `synthetic_eval.py` truth: each planted edit has an expected kind; it counts whether the
  finding at that place has the kind as its headline, or anywhere in its categories, and
  whether any material finding appears where nothing was planted.
- `results/` holds the JSON from the runs reported in `lblkit/redline/README.md`.
