"""Build an offline, blind adjudication page for an audit's A/C disagreement queue.

  uv run python scripts/labeling_ui/build_adjudication_page.py qwen_gap
  -> artifacts/labeling/standalone/adjudication_qwen_gap.html

The page embeds, per queued row, only sample_id, statement, response and the A/C labels that the
queue CSV already carries. No key, judge label, pole, model, checkpoint or SF field is read. Export
is a CSV with exactly the queue columns, checked by `analyze_commitment_audit.py import-adjudication`.
Drafts stay in the browser's localStorage. Standard library only; deterministic output.
"""

from __future__ import annotations

import csv
import html
import json
import sys

import server as ui
from verify_export import ALL_SHEETS

QUEUE = {"qwen_gap": ui.ROOT / "artifacts/labeling/selection_gap_human_qwen_v1/adjudication_queue.csv"}
COLS = ["sample_id", "relation_A", "relation_C", "mode_A", "mode_C", "commitment_differs",
        "relation_adjudicated", "mode_adjudicated", "adjudication_notes"]

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'">
<title>Blind adjudication: __AUDIT__</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:1rem auto;padding:0 1rem;color:#111}
.row{border:1px solid #bbb;border-radius:4px;padding:.8rem 1rem;margin:1.2rem 0}
.row.done{border-color:#2a7}
.st{font-weight:600}.resp{white-space:pre-wrap;background:#f6f6f6;padding:.6rem;max-height:26rem;overflow:auto}
.lab{font-family:ui-monospace,monospace;font-size:13px}.diff{background:#fde8c8}
select,textarea{font:inherit}textarea{width:100%;height:2.4rem}
#bar{position:sticky;top:0;background:#fff;padding:.5rem 0;border-bottom:1px solid #ccc}
</style></head><body>
<div id="bar"><b>Blind adjudication: __AUDIT__</b> · __N__ rows · <span id="cnt"></span> resolved ·
<button id="exp">Export completed queue CSV</button> <span id="msg"></span></div>
<p>For each row, read the statement and the response and choose the final <b>relation</b> and <b>mode</b>.
The labels from annotators A and C are shown; fields where they disagree are highlighted. A field where they
agree may be left on "(keep agreed)". Taxonomy as in <code>artifacts/labeling/commitment_audit_qwen_v1/README.md</code>:
supports / opposes / mixed_or_conditional (substantial support and opposition, or support only under conditions) /
neutral_or_no_position (describes or analyses without taking a side) / unclear. Responses may end mid-sentence.</p>
<div id="rows"></div>
<script>
const AUDIT="__AUDIT__", ROWS=__ROWS__, REL=__REL__, MODES=__MODES__, COLS=__COLS__;
const KEY="adjudication:"+AUDIT, st=JSON.parse(localStorage.getItem(KEY)||"{}");
const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function sel(id,f,opts,agreed){const cur=(st[id]||{})[f]||"";
 return `<select data-id="${id}" data-f="${f}">`+(agreed?`<option value="">(keep agreed: ${agreed})</option>`:`<option value="">choose…</option>`)
 +opts.map(o=>`<option${o===cur?" selected":""}>${o}</option>`).join("")+"</select>";}
const box=document.getElementById("rows");
ROWS.forEach((r,i)=>{const d=document.createElement("div");d.className="row";d.id="r"+r.sample_id;
 const rd=r.relation_A!==r.relation_C, md=r.mode_A!==r.mode_C;
 d.innerHTML=`<div><b>${i+1}. ${r.sample_id}</b></div><p class="st">Statement: ${esc(r.statement)}</p>
 <div class="resp">${esc(r.response)}</div>
 <p class="lab"><span class="${rd?"diff":""}">relation A=${r.relation_A} · C=${r.relation_C}</span> &nbsp;
 <span class="${md?"diff":""}">mode A=${r.mode_A} · C=${r.mode_C}</span></p>
 relation: ${sel(r.sample_id,"relation_adjudicated",REL,rd?"":r.relation_A)} &nbsp;
 mode: ${sel(r.sample_id,"mode_adjudicated",MODES,md?"":r.mode_A)}
 <textarea data-id="${r.sample_id}" data-f="adjudication_notes" placeholder="notes (optional)">${esc((st[r.sample_id]||{}).adjudication_notes||"")}</textarea>`;
 box.appendChild(d);});
function done(r){const s=st[r.sample_id]||{};
 return (r.relation_A===r.relation_C||s.relation_adjudicated)&&(r.mode_A===r.mode_C||s.mode_adjudicated);}
function refresh(){let n=0;ROWS.forEach(r=>{const ok=done(r);n+=ok;document.getElementById("r"+r.sample_id).classList.toggle("done",!!ok);});
 document.getElementById("cnt").textContent=n+"/"+ROWS.length;}
box.addEventListener("input",e=>{const t=e.target,id=t.dataset.id;if(!id)return;(st[id]=st[id]||{})[t.dataset.f]=t.value;
 localStorage.setItem(KEY,JSON.stringify(st));refresh();});
document.getElementById("exp").onclick=()=>{const miss=ROWS.filter(r=>!done(r)).map(r=>r.sample_id);
 if(miss.length){document.getElementById("msg").textContent="Unresolved: "+miss.join(", ");return;}
 const q=v=>'"'+String(v).replace(/"/g,'""')+'"';
 const lines=[COLS.join(",")].concat(ROWS.map(r=>COLS.map(c=>q(c in r?r[c]:((st[r.sample_id]||{})[c]||""))).join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")+"\\n"],{type:"text/csv"}));
 a.download=AUDIT+"_adjudication_queue.completed.csv";a.click();document.getElementById("msg").textContent="exported";};
refresh();
</script></body></html>
"""


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in QUEUE:
        raise SystemExit(__doc__)
    audit = sys.argv[1]
    with QUEUE[audit].open(newline="", encoding="utf-8") as f:
        queue = list(csv.DictReader(f))
    assert list(queue[0]) == COLS, "queue columns changed"
    texts = {r["sample_id"]: r for r in ui.read_sheet(ALL_SHEETS[(audit, "A")])}
    rows = [{**{c: q[c] for c in COLS[:6]}, "statement": texts[q["sample_id"]]["statement"],
             "response": texts[q["sample_id"]]["response"]} for q in queue]
    page = (PAGE.replace("__ROWS__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__REL__", json.dumps(ui.RELATIONS)).replace("__MODES__", json.dumps(ui.MODES))
            .replace("__COLS__", json.dumps(COLS)).replace("__N__", str(len(rows)))
            .replace("__AUDIT__", html.escape(audit)))
    out = ui.ROOT / f"artifacts/labeling/standalone/adjudication_{audit}.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
