# Python 3.10+ | TraceBug local standalone
from dataclasses import asdict, dataclass
import argparse
import json
from pathlib import Path
import re
import sys

OUTCOMES = {
    "save_request": {"started"},
    "persistence": {"committed", "rejected"},
    "ui_feedback": {"reported_saved", "reported_error"},
    "reopen": {"opened"},
    "readback": {"present", "absent"},
}
OP = re.compile(r"[A-Za-z0-9_-]{1,64}")
TEXT = re.compile(r"(?P<kind>[a-z_]+) (?P<outcome>[a-z_]+)(?: op=(?P<operation_id>[A-Za-z0-9_-]{1,64}))?")
class DuplicateField(ValueError): pass

def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise DuplicateField(key)
        result[key] = value
    return result

def text_fields(raw):
    m = TEXT.fullmatch(raw)
    if m: return m.groupdict()
    # Distinguish an unfamiliar text line from a broken known line.
    token = raw.split(maxsplit=1)[0] if raw.split(maxsplit=1) else ""
    return "malformed" if token in OUTCOMES else "unknown"

def jsonl_fields(raw):
    try:
        value = json.loads(raw, object_pairs_hook=unique_fields,
                           parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (ValueError, RecursionError):
        return "malformed"
    if type(value) is not dict: return "malformed"
    return value

@dataclass(frozen=True)
class Event:
    source: str
    line_number: int
    sequence: int
    kind: str | None
    operation_id: str | None
    outcome: str | None
    raw_line: str
    status: str

    @property
    def evidence_eligible(self):
        return self.status == "recognized"

def normalize(raw, source, pos, adapter):
    fields = adapter(raw)
    record = Event(source, pos, pos, None, None, None, raw, "malformed")
    if isinstance(fields, str):
        return Event(source, pos, pos, None, None, None, raw, fields)
    kind, outcome, op = (fields.get(k) for k in ("kind", "outcome", "operation_id"))
    if not isinstance(kind, str) or not kind: return record
    if kind not in OUTCOMES: return Event(source, pos, pos, kind, None, None, raw, "unknown")
    if not isinstance(outcome, str) or outcome not in OUTCOMES[kind]: return record
    if op is not None and (not isinstance(op, str) or not OP.fullmatch(op)): return record
    return Event(source, pos, pos, kind, op, outcome, raw, "recognized")

def parse(lines, source, fmt):
    adapter = {"text": text_fields, "jsonl": jsonl_fields}[fmt]
    for pos, line in enumerate(lines, 1):
        yield normalize(line.removesuffix("\n").removesuffix("\r"), source, pos, adapter)


"""TraceBug Gate 2: offline deterministic comparison of normalized events.

Inputs are Gate 1 Event sequences, not interpreted free-form text.
An operation ID is a shared scenario key, not a timestamp or generated ID mapping.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable
import argparse
import json
from pathlib import Path
import sys



REQUIRED = frozenset(OUTCOMES)


@dataclass(frozen=True)
class Pair:
    left: Event
    right: Event


@dataclass
class Alignment:
    pairs: list[Pair]
    unmatched_left: list[Event]
    unmatched_right: list[Event]
    ignored_left: list[Event]
    ignored_right: list[Event]
    reasons: list[str]
    ambiguous: bool
    complete: bool
    mode: str


def align(left: Iterable[Event], right: Iterable[Event]) -> Alignment:
    """Match unique event kinds within the same operation, in input order.

    With no IDs on either run, only one clearly started operation per run
    may be compared by sequence. Mixed IDs or repeated stages are not guessed.
    """
    a = sorted(left, key=lambda x: x.sequence)
    b = sorted(right, key=lambda x: x.sequence)
    ae, be = ([x for x in run if x.evidence_eligible] for run in (a, b))
    ai, bi = ([x for x in run if not x.evidence_eligible] for run in (a, b))
    reasons = []
    if ai or bi:
        reasons.append("Unrecognized/malformed lines excluded from evidence.")
    mode = "operation_id"

    def stop(reason, ambiguous=False):
        return Alignment([], ae, be, ai, bi, reasons + [reason],
                         ambiguous, False, mode)

    if not ae or not be:
        return stop("At least one run has no eligible events.")
    # Parser assigns unique physical sequence positions; validate that invariant.
    if any(len({e.sequence for e in run}) != len(run) for run in (a, b)):
        return stop("Duplicate sequence positions; ordering is ambiguous.", True)
    ids = [e.operation_id for e in ae + be]
    if all(x is None for x in ids):
        mode = "single_untagged_operation"
        if any(sum(e.kind == "save_request" for e in run) > 1 for run in (ae, be)):
            return stop("Multiple untagged save requests; operation mapping is ambiguous.", True)
        if any(run[0].kind != "save_request" for run in (ae, be)):
            return stop("An untagged run must begin with a recognized save request.")
        reasons.append("Sequence-only match assumes both inputs describe one save scenario.")
    elif any(x is None for x in ids):
        return stop("Mixed or missing operation IDs; operation mapping is ambiguous.", True)

    def index(events):
        groups = defaultdict(dict)
        for event in events:
            group = groups[event.operation_id]
            if event.kind in group:
                return None
            group[event.kind] = event
        return dict(groups)

    ag, bg = index(ae), index(be)
    if ag is None or bg is None:
        return stop("Repeated event kind within an operation; occurrence mapping is ambiguous.", True)
    left_only, right_only = ag.keys() - bg.keys(), bg.keys() - ag.keys()
    if left_only and right_only:
        return stop("Both runs have different operation IDs; no ID remapping is inferred.", True)
    if not ag.keys() & bg.keys():
        return stop("No shared operation can be matched.", True)

    pairs, unmatched_a, unmatched_b = [], [], []
    for event in ae:
        match = bg.get(event.operation_id, {}).get(event.kind)
        if match is None:
            unmatched_a.append(event)
        else:
            pairs.append(Pair(event, match))
    for event in be:
        if event.kind not in ag.get(event.operation_id, {}):
            unmatched_b.append(event)
    if unmatched_a or unmatched_b:
        reasons.append("Unmatched events are retained; absence alone is not proof of a difference.")

    full = all(REQUIRED <= group.keys() for runs in (ag, bg) for group in runs.values())
    if not full:
        reasons.append("At least one operation lacks a required NoteLite stage.")
    complete = full and not (unmatched_a or unmatched_b or ai or bi)
    return Alignment(pairs, unmatched_a, unmatched_b, ai, bi, reasons, False, complete, mode)


def find_differences(pairs: list[Pair]) -> list[dict]:
    """Verified outcome and relative order differences among uniquely paired events.

    'First' refers to baseline physical order; cross-operation interleaving is
    not a behavioral assertion. Relative order requires two observed pairs.
    """
    differences = []
    for pair in pairs:
        if pair.left.outcome != pair.right.outcome:
            differences.append({
                "type": "outcome", "operation_id": pair.left.operation_id,
                "kind": pair.left.kind, "left": asdict(pair.left), "right": asdict(pair.right),
            })
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair.left.operation_id].append(pair)
    for op_id, group in groups.items():
        # group already follows baseline order. Compare only matched kinds:
        # missing events cannot manufacture an apparent ordering difference.
        other = sorted(group, key=lambda p: p.right.sequence)
        for expected, actual in zip(group, other):
            if expected.left.kind != actual.left.kind:
                differences.append({
                    "type": "event_order", "operation_id": op_id,
                    "kind": expected.left.kind,
                    "left": asdict(expected.left), "right": asdict(actual.right),
                    "order_witness": {
                        "left_other": asdict(actual.left),
                        "right_other": asdict(expected.right),
                    },
                })
                # Earliest observed divergence of relative order in this operation.
                break
    return sorted(differences, key=lambda d: (d["left"]["sequence"],
                                             d["type"] != "event_order"))


def compare(left: Iterable[Event], right: Iterable[Event]) -> dict:
    """Return an evidence-bearing JSON-compatible result; never infer root cause."""
    result = align(left, right)
    differences = find_differences(result.pairs)
    if result.ambiguous:
        status = "ambiguous_alignment"
    elif differences:
        status = "difference"
    elif result.complete:
        status = "no_difference"
    else:
        status = "insufficient_evidence"
    return {
        "status": status,
        "alignment_mode": result.mode,
        "evidence_complete": result.complete,
        "first_difference": differences[0] if differences else None,
        "differences": differences,
        "matched_count": len(result.pairs),
        "matches": [{"left": asdict(p.left), "right": asdict(p.right)} for p in result.pairs],
        "unmatched_left": [asdict(e) for e in result.unmatched_left],
        "unmatched_right": [asdict(e) for e in result.unmatched_right],
        "ignored_left": [asdict(e) for e in result.ignored_left],
        "ignored_right": [asdict(e) for e in result.ignored_right],
        "reasons": result.reasons,
        "first_difference_basis": "baseline physical sequence among verified pairs",
    }



"""TraceBug Gate 3 — local, dependency-free HTTP adapter for Gate 1/2."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from urllib.parse import urlsplit




HTML = '<!doctype html>\n<html lang="tr">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>TraceBug 4.2 · Run comparison</title>\n<style>\n:root{color-scheme:dark;--bg:#0d121b;--panel:#141c28;--surface:#101722;--line:#2a3849;--ink:#eff5fa;--muted:#9bacbf;--cyan:#74e1d0;--amber:#f4bd70;--red:#ff9b9c;--blue:#9cbef9;--mono:Consolas,"SFMono-Regular",monospace;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif}\n*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-size:14px;line-height:1.5}button,select,textarea,input{font:inherit}button:focus-visible,select:focus-visible,textarea:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}button{cursor:pointer;color:var(--ink);background:#1e2938;border:1px solid var(--line);border-radius:8px;padding:9px 13px;font-weight:650;white-space:nowrap}button:hover:not(:disabled){background:#2a3a4c}button:disabled{opacity:.42;cursor:not-allowed}button.primary{background:var(--cyan);color:#0c302c;border-color:var(--cyan);font-weight:750}button.primary:hover:not(:disabled){background:#a0f0e3}select{min-width:0;background:#172231;border:1px solid var(--line);border-radius:7px;color:var(--ink);padding:8px 10px}header{border-bottom:1px solid var(--line);background:#101620}header>div{max-width:1440px;margin:auto;padding:18px 30px;display:flex;align-items:center;justify-content:space-between;gap:18px}.brand{display:flex;gap:12px;align-items:center}.brand-mark{display:grid;place-items:center;width:37px;height:37px;border-radius:9px;background:#213e43;color:var(--cyan);font-family:var(--mono);font-weight:900;font-size:22px;letter-spacing:-4px;padding-right:4px}.brand strong{display:block;font-size:20px;letter-spacing:-.7px}.brand small,.local,.hint{color:var(--muted);font-size:12px}.local{display:flex;align-items:center;gap:8px}.local i{display:inline-block;width:8px;height:8px;background:var(--cyan);border-radius:50%}main{max-width:1440px;margin:auto;padding:28px 30px 46px}h1{font-size:26px;line-height:1.2;letter-spacing:-.7px;margin:0 0 6px}h2{font-size:16px;letter-spacing:-.16px;margin:0}p{margin:0}section{margin-top:22px}.intro{display:flex;align-items:flex-end;justify-content:space-between;gap:18px}.examples{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.examples label{color:var(--muted);font-size:12px}.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}.pane{background:var(--panel);border:1px solid var(--line);border-radius:13px;overflow:hidden;min-width:0}.panehead{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:13px 16px;background:#192332;border-bottom:1px solid var(--line)}.side-title{display:flex;align-items:center;gap:9px;min-width:0}.letter{width:28px;height:28px;border-radius:7px;background:#24384d;color:var(--blue);display:grid;place-items:center;font-weight:bold;font-family:var(--mono);flex:none}.candidate .letter{color:var(--cyan);background:#22433f}.panehead small{display:block;color:var(--muted);font-size:11px}.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}.controls select,.filebtn{font-size:12px}.filebtn{display:inline-block;padding:8px 10px;border-radius:7px;border:1px solid var(--line);background:#1e2938;cursor:pointer;font-weight:650;white-space:nowrap}.filebtn:hover{background:#2a3a4c}.file-input{position:absolute;opacity:0;width:1px;height:1px;overflow:hidden}.file-input:focus-visible+.filebtn{outline:2px solid var(--cyan);outline-offset:3px}textarea{display:block;background:var(--surface);color:var(--ink);width:100%;height:190px;min-height:150px;resize:vertical;padding:14px 16px;line-height:1.65;font-family:var(--mono);font-size:12px;border:none;outline:none;border-radius:0;tab-size:2;white-space:pre;overflow:auto}textarea:focus-visible{outline-offset:-2px}.foot{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:8px 16px;font-size:11px;color:var(--muted);border-top:1px solid var(--line)}.filename{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.actions{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:13px;flex-wrap:wrap}.action-pair{display:flex;gap:8px;align-items:center}.status{font-size:13px;display:flex;align-items:center;gap:7px;color:var(--muted)}.status.error{color:var(--red)}.result-surface{border-top:1px solid var(--line);padding-top:22px}.result-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px}.result-head .action-pair{flex-wrap:wrap}.result-summary{padding:17px 19px;background:var(--panel);border:1px solid var(--line);border-radius:12px;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center}.result-summary[data-state="difference"]{border-color:#745240;background:#211f23}.result-summary[data-state="no_difference"]{border-color:#37675f;background:#142825}.result-summary[data-state="insufficient_evidence"]{border-color:#6a5737;background:#24231e}.result-summary[data-state="ambiguous_alignment"]{border-color:#694b55;background:#271e27}.summary-title{display:flex;align-items:center;gap:9px;font-size:19px;font-weight:750;letter-spacing:-.35px}.summary-title::before{content:"";width:10px;height:10px;border-radius:50%;background:var(--muted);flex:none}.result-summary[data-state="difference"] .summary-title::before,.result-summary[data-state="insufficient_evidence"] .summary-title::before{background:var(--amber)}.result-summary[data-state="no_difference"] .summary-title::before{background:var(--cyan)}.result-summary[data-state="ambiguous_alignment"] .summary-title::before{background:var(--red)}.summary-desc{margin-top:4px;color:var(--muted);font-size:13px}.metric-group{display:flex;gap:9px;flex-wrap:wrap;justify-content:flex-end}.metric{min-width:90px;border-left:1px solid var(--line);padding-left:13px}.metric strong{display:block;font-family:var(--mono);font-size:20px;line-height:1.2;font-weight:700}.metric span{font-size:11px;color:var(--muted)}#reason-list{margin:10px 0 0;padding-left:20px;color:var(--muted);font-size:12px}#first-evidence{margin-top:12px;border:1px solid #795241;background:#1e1b21;border-radius:12px;padding:14px 16px}.evidence-heading{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.evidence-heading h3{font-size:15px;margin:0;color:var(--amber)}.evidence-heading p{font-size:12px;color:var(--muted)}.evidence-pair{margin-top:11px;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px}.evidence-box{background:#101722;border:1px solid #473d42;border-radius:8px;padding:10px;min-width:0}.evidence-box strong{font-size:12px;color:var(--amber);display:block;margin-bottom:5px}.raw{font-family:var(--mono);font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;margin:0}.timeline{margin-top:15px}.log-list{max-height:430px;overflow:auto;min-height:160px;padding:0;margin:0;list-style:none;scroll-behavior:smooth}.log-row{display:grid;grid-template-columns:36px minmax(0,1fr);gap:10px;align-items:start;padding:10px 12px;border-bottom:1px solid #273344;min-height:63px;scroll-margin:10px}.log-row:last-child{border-bottom:0}.log-row .number{color:var(--muted);font-family:var(--mono);font-size:12px;text-align:right;padding-top:2px}.row-meta{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:5px;font-size:10px;color:var(--muted)}.row-meta .tag{border:1px solid #415064;padding:1px 5px;border-radius:4px}.log-row[data-kind="ignored"]{background:#181b23}.log-row[data-kind="unmatched"]{background:#22211f}.log-row[data-kind="diff"]{background:#2a2228;border-left:3px solid #b77960;padding-left:9px}.log-row[data-kind="first"]{background:#342621;border-left:3px solid var(--amber);padding-left:9px}.log-row.selected{outline:2px solid var(--cyan);outline-offset:-2px}.log-row[tabindex]{cursor:pointer}.log-row[data-kind="first"] .tag,.log-row[data-kind="diff"] .tag{color:var(--amber);border-color:#795241}.empty-list{padding:26px;color:var(--muted);font-size:13px}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:11px;margin-top:10px}.legend i{vertical-align:middle;display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}.legend .first{background:var(--amber)}.legend .unmatched{background:#ab915f}.legend .ignored{background:#667589}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap}[hidden]{display:none!important}@media(max-width:900px){main,header>div{padding-left:18px;padding-right:18px}.intro{align-items:flex-start;flex-direction:column}.panehead{align-items:flex-start;flex-wrap:wrap}.controls{justify-content:flex-start}.result-summary{grid-template-columns:1fr}.metric-group{justify-content:flex-start}.metric:first-child{border-left:0;padding-left:0}}@media(max-width:620px){.pair,.evidence-pair{grid-template-columns:1fr}.local{font-size:10px}.brand strong{font-size:17px}.examples>*{max-width:100%}header>div,main{padding-left:12px;padding-right:12px}.metric{min-width:72px}.log-list{max-height:330px}h1{font-size:23px}}\ntextarea{white-space:pre-wrap;overflow-wrap:anywhere;height:220px}.row-meta,.evidence-box,.side-title,.examples{overflow-wrap:anywhere;min-width:0}.panehead{flex-wrap:wrap}.log-row:focus-visible{outline:2px solid var(--cyan);outline-offset:-2px}#suggestions{margin-bottom:12px}#suggestions p{margin-top:5px}.result-surface{scroll-margin-top:12px}.log-list{scroll-behavior:auto}\n@media(max-width:620px){.actions,.action-pair{flex-wrap:wrap}.examples select{max-width:100%}.intro{align-items:stretch}.log-row{grid-template-columns:25px minmax(0,1fr)}}\n@media(max-width:620px){header>div{flex-wrap:wrap;gap:8px}.brand{min-width:0;max-width:100%}.local{flex-wrap:wrap}.pair,.evidence-pair{grid-template-columns:minmax(0,1fr)}main,section,.pane,.result-summary,.result-head,.intro,.examples,.actions,.action-pair,#suggestions,#reason-list{min-width:0;max-width:100%}.controls{max-width:100%}.metric-group{min-width:0;max-width:100%}.summary-desc,#reason-list,#suggestions{overflow-wrap:anywhere}.foot{flex-wrap:wrap}.brand-mark{flex:none}}</style>\n</head>\n<body>\n<header><div><div class="brand"><div class="brand-mark" aria-hidden="true">≠</div><div><strong>TraceBug 4.2</strong><small>Evidence-based regression analysis</small></div></div><div class="local"><i></i>Yerel · Çevrimdışı</div></div></header>\n<main>\n<div class="intro"><div><h1>İki koşuyu karşılaştır</h1><p class="hint">NoteLite · Kayıt ve güncelleme regresyonları</p></div><div class="examples"><label for="example">Hazır vaka</label><select id="example"><option value="difference">Kayıt hatası</option><option value="update">Güncelleme hatası · Eski değer</option><option value="hint">Model önerisi · Yazma hatası</option><option value="readbackHint">Model önerisi · Okuma sonucu</option><option value="equal">Fark yok</option><option value="incomplete">Eksik kanıt</option><option value="ambiguous">Belirsiz eşleşme</option><option value="malformed">Bozuk JSONL</option><option value="order">Olay sırası değişikliği</option></select><button id="load-example" type="button">Örneği yükle</button></div></div>\n<section aria-label="Karşılaştırma girdileri" class="pair">\n<article class="pane"><div class="panehead"><div class="side-title"><span class="letter">A</span><div><h2>Referans koşu</h2><small>Önceki sürüm</small></div></div><div class="controls"><label class="sr-only" for="format-A">A giriş biçimi</label><select id="format-A" aria-label="A giriş biçimi"><option value="text">Düz metin</option><option value="jsonl">JSONL</option></select><input type="file" id="file-A" class="file-input" accept=".txt,.log,.jsonl,text/plain,application/json"><label class="filebtn" for="file-A">Dosya aç</label></div></div><textarea id="input-A" aria-label="A log içeriği" spellcheck="false" placeholder="save_request started op=note-7"></textarea><div class="foot"><span class="filename" id="name-A">Yapıştırılmış içerik</span><span id="count-A">0 satır</span></div></article>\n<article class="pane candidate"><div class="panehead"><div class="side-title"><span class="letter">B</span><div><h2>Aday koşu</h2><small>Sonraki sürüm</small></div></div><div class="controls"><label class="sr-only" for="format-B">B giriş biçimi</label><select id="format-B" aria-label="B giriş biçimi"><option value="text">Düz metin</option><option value="jsonl">JSONL</option></select><input type="file" id="file-B" class="file-input" accept=".txt,.log,.jsonl,text/plain,application/json"><label class="filebtn" for="file-B">Dosya aç</label></div></div><textarea id="input-B" aria-label="B log içeriği" spellcheck="false" placeholder=\'{"kind":"save_request","outcome":"started","operation_id":"note-7"}\'></textarea><div class="foot"><span class="filename" id="name-B">Yapıştırılmış içerik</span><span id="count-B">0 satır</span></div></article>\n</section>\n<div class="actions"><span id="request-status" class="status" role="status">Karşılaştırma bekleniyor.</span><div class="action-pair"><label><input type="checkbox" id="model" checked> Yerel model</label><button id="clear" type="button">Temizle</button><button id="compare" type="button" class="primary">Karşılaştır</button></div></div>\n<section class="result-surface" aria-label="Karşılaştırma sonucu"><div class="result-head"><h2>Karşılaştırma sonucu</h2><div class="action-pair"><button id="download-md" type="button" disabled>Markdown indir</button><button id="download-json" type="button" disabled>JSON indir</button></div></div>\n<div id="summary" class="result-summary" data-state="idle"><div><div class="summary-title" id="result-title" role="status">Henüz karşılaştırma yok</div><p id="result-desc" class="summary-desc">Bir örnek yükleyin veya iki kayıt girin.</p></div><div class="metric-group"><div class="metric"><strong id="matched">—</strong><span>Eşleşen</span></div><div class="metric"><strong id="unmatched">—</strong><span>Eşleşmeyen</span></div><div class="metric"><strong id="ignored">—</strong><span>Kanıt dışı</span></div></div></div>\n<ul id="reason-list" hidden></ul>\n<article id="suggestions" class="evidence-box" style="margin-top:12px;border-color:#486c99" hidden></article><div id="first-evidence" hidden><div class="evidence-heading"><div><h3 id="first-title">İlk doğrulanabilir fark</h3><p id="first-meta"></p></div><button id="goto-diff" type="button">Farka git</button></div><div id="first-pair" class="evidence-pair"></div></div>\n<div class="pair timeline"><article class="pane"><div class="panehead"><div class="side-title"><span class="letter">A</span><h2>Referans olayları</h2></div><span class="hint">Ham satırlar</span></div><ol id="rows-A" class="log-list"><li class="empty-list">Karşılaştırma sonrası olaylar burada gösterilecek.</li></ol></article><article class="pane candidate"><div class="panehead"><div class="side-title"><span class="letter">B</span><h2>Aday olayları</h2></div><span class="hint">Ham satırlar</span></div><ol id="rows-B" class="log-list"><li class="empty-list">Karşılaştırma sonrası olaylar burada gösterilecek.</li></ol></article></div>\n<div class="legend"><span><i class="first"></i>Doğrulanabilir fark</span><span><i class="unmatched"></i>Eşleşmeyen</span><span><i class="ignored"></i>Kanıt dışı</span></div>\n</section>\n</main>\n<script>\n\'use strict\';\nconst $=id=>document.getElementById(id);\nconst sides=[\'A\',\'B\'];\nconst maxBytes=100*1024;\nlet result=null,revision=0,busy=false;\nconst fileTokens={A:0,B:0};\nconst states={difference:[\'Doğrulanabilir fark\',\'İki koşuda eşleşen olaylar farklı sonuç veya göreli sıra gösteriyor.\'],no_difference:[\'Fark yok\',\'Eşleşen ve eksiksiz NoteLite olaylarında doğrulanabilir fark görülmedi.\'],insufficient_evidence:[\'Kanıt yetersiz\',\'Mevcut kayıtlar fark olmadığı sonucunu doğrulamak için yeterli değil.\'],ambiguous_alignment:[\'Eşleşme belirsiz\',\'İşlem veya olay eşleşmesi kesin değil; fark üretilmedi.\']};\nconst reasonTranslations={\n\'Unrecognized/malformed lines excluded from evidence.\':\'Tanınmayan veya bozuk satırlar kanıt dışında tutuldu.\',\n\'At least one run has no eligible events.\':\'En az bir koşuda kanıt niteliği taşıyan olay yok.\',\n\'Duplicate sequence positions; ordering is ambiguous.\':\'Yinelenen sıra numaraları nedeniyle sıra belirsiz.\',\n\'Multiple untagged save requests; operation mapping is ambiguous.\':\'Birden fazla kimliksiz kayıt isteği var; eşleştirme belirsiz.\',\n\'An untagged run must begin with a recognized save request.\':\'Kimliksiz koşu, tanınan bir kayıt isteğiyle başlamalı.\',\n\'Sequence-only match assumes both inputs describe one save scenario.\':\'Kimliksiz eşleşmede iki girişin aynı tek kayıt senaryosu olduğu varsayıldı.\',\n\'Mixed or missing operation IDs; operation mapping is ambiguous.\':\'Karışık veya eksik işlem kimlikleri nedeniyle eşleşme belirsiz.\',\n\'Repeated event kind within an operation; occurrence mapping is ambiguous.\':\'Aynı işlemde tekrarlanan olay türü nedeniyle eşleşme belirsiz.\',\n\'Both runs have different operation IDs; no ID remapping is inferred.\':\'İşlem kimlikleri farklı; otomatik kimlik eşlemesi yapılmadı.\',\n\'No shared operation can be matched.\':\'Eşleştirilebilen ortak işlem yok.\',\n\'Unmatched events are retained; absence alone is not proof of a difference.\':\'Eşleşmeyen olaylar korundu; yokluk tek başına fark kanıtı değildir.\',\n\'At least one operation lacks a required NoteLite stage.\':\'En az bir işlemde gerekli NoteLite aşaması eksik.\'};\nconst base=[[\'save_request\',\'started\'],[\'persistence\',\'committed\'],[\'ui_feedback\',\'reported_saved\'],[\'reopen\',\'opened\'],[\'readback\',\'present\']];\nconst asText=(rows,op=\'note-7\')=>rows.map(([kind,outcome])=>kind+\' \'+outcome+\' op=\'+op).join(\'\\n\');\nconst asJson=(rows,op=\'note-7\')=>rows.map(([kind,outcome])=>JSON.stringify({kind,outcome,operation_id:op})).join(\'\\n\');\nfunction sample(name){let rows=base.map(r=>[...r]),op=\'note-7\';if(name===\'difference\'){rows[1][1]=\'rejected\';rows[4][1]=\'absent\'}else if(name===\'update\'){rows[4][1]=\'absent\';return {left:asText(base,\'update1\'),right:asJson(rows,\'update1\')}}else if(name===\'readbackHint\'){return {left:asText(base,\'update1\'),right:asText(base,\'update1\').replace(\'readback present\',\'expected record missing\')}}else if(name===\'incomplete\'){rows.splice(1,1)}else if(name===\'ambiguous\'){op=\'note-8\'}else if(name===\'order\'){[rows[1],rows[2]]=[rows[2],rows[1]]}let right=asJson(rows,op);if(name===\'hint\')return {left:asText(base),right:asText(rows).replace(\'persistence committed\',\'save write failed\')};if(name===\'malformed\')right=right.split(\'\\n\').map((line,i)=>i===1?\'{broken\':line).join(\'\\n\');return {left:asText(base),right}}\nfunction node(tag,cls,text){const el=document.createElement(tag);if(cls)el.className=cls;if(text!==undefined)el.textContent=text;return el}\nfunction lineCount(s){if(!s)return 0;return s.split(/\\r\\n|\\n|\\r/).length-(/(?:\\r\\n|\\n|\\r)$/.test(s)?1:0)}\nfunction count(side){const s=$(\'input-\'+side).value;$(\'count-\'+side).textContent=lineCount(s)+\' satır · \'+new TextEncoder().encode(s).length+\' B\'}\nfunction setStatus(message,error=false){$(\'request-status\').textContent=message;$(\'request-status\').classList.toggle(\'error\',error)}\nfunction placeholder(side,message){const list=$(\'rows-\'+side);list.replaceChildren(node(\'li\',\'empty-list\',message))}\nfunction invalidate(message=\'Karşılaştırma bekleniyor.\'){revision++;result=null;$(\'suggestions\').hidden=true;setStatus(message);$(\'summary\').dataset.state=\'idle\';$(\'result-title\').textContent=\'Henüz karşılaştırma yok\';$(\'result-desc\').textContent=\'Güncel girdileri karşılaştırın.\';for(const id of [\'matched\',\'unmatched\',\'ignored\'])$(id).textContent=\'—\';$(\'reason-list\').hidden=true;$(\'reason-list\').replaceChildren();$(\'first-evidence\').hidden=true;$(\'first-pair\').replaceChildren();$(\'download-md\').disabled=true;$(\'download-json\').disabled=true;sides.forEach(s=>placeholder(s,\'Karşılaştırmayı çalıştırın.\'))}\nfunction loadSample(){const s=sample($(\'example\').value);$(\'format-A\').value=\'text\';$(\'format-B\').value=[\'hint\',\'readbackHint\'].includes($(\'example\').value)?\'text\':\'jsonl\';$(\'input-A\').value=s.left;$(\'input-B\').value=s.right;for(const side of sides){fileTokens[side]++;$(\'file-\'+side).value=\'\';$(\'name-\'+side).textContent=\'Sentetik NoteLite örneği\';count(side)}invalidate()}\n$(\'load-example\').addEventListener(\'click\',loadSample);\n$(\'clear\').addEventListener(\'click\',()=>{for(const side of sides){fileTokens[side]++;$(\'input-\'+side).value=\'\';$(\'file-\'+side).value=\'\';$(\'name-\'+side).textContent=\'Yapıştırılmış içerik\';count(side)}invalidate()});\nfor(const side of sides){$(\'input-\'+side).addEventListener(\'input\',()=>{fileTokens[side]++;$(\'name-\'+side).textContent=\'Yapıştırılmış içerik\';count(side);invalidate()});$(\'format-\'+side).addEventListener(\'change\',()=>invalidate());$(\'file-\'+side).addEventListener(\'change\',async e=>{const file=e.target.files[0];if(!file)return;const fileToken=++fileTokens[side];$(\'input-\'+side).value=\'\';$(\'name-\'+side).textContent=\'Dosya bekleniyor\';count(side);if(file.size>maxBytes){invalidate();e.target.value=\'\';setStatus(side+\': Dosya 100 KiB sınırını aşıyor.\',true);return}invalidate(\'Dosya okunuyor…\');try{const text=new TextDecoder(\'utf-8\',{fatal:true}).decode(await file.arrayBuffer());if(fileToken!==fileTokens[side])return;$(\'input-\'+side).value=text;$(\'format-\'+side).value=file.name.toLowerCase().endsWith(\'.jsonl\')?\'jsonl\':\'text\';$(\'name-\'+side).textContent=file.name;count(side);invalidate()}catch{if(fileToken!==fileTokens[side])return;setStatus(side+\': Dosya UTF-8 olarak okunamadı.\',true)}finally{e.target.value=\'\'}})}\nfunction rowInfo(side){const key=side===\'A\'?\'left\':\'right\',other=key===\'left\'?\'right\':\'left\',map=new Map();for(const m of result.matches){map.set(m[key].line_number,{event:m[key],kind:\'matched\',peer:m[other].line_number})}for(const e of result[\'unmatched_\'+key])map.set(e.line_number,{event:e,kind:\'unmatched\'});for(const e of result[\'ignored_\'+key])map.set(e.line_number,{event:e,kind:\'ignored\'});for(const d of result.differences){for(const ev of [d[key],d.order_witness?.[key+\'_other\']].filter(Boolean)){const entry=map.get(ev.line_number);if(entry)entry.kind=\'diff\'}}if(result.first_difference){const first=result.first_difference;for(const e of [first[key],first.order_witness?.[key+\'_other\']].filter(Boolean)){let row=map.get(e.line_number);if(row)row.kind=\'first\'}}return [...map.values()].sort((a,b)=>a.event.line_number-b.event.line_number)}\nfunction chooseRow(side,line,peer){document.querySelectorAll(\'.log-row.selected\').forEach(e=>e.classList.remove(\'selected\'));const target=$(\'row-\'+side+\'-\'+line);if(target)target.classList.add(\'selected\');if(peer!==undefined){const opposite=$(\'row-\'+(side===\'A\'?\'B\':\'A\')+\'-\'+peer);if(opposite){opposite.classList.add(\'selected\');opposite.scrollIntoView({block:\'nearest\'})}}}\nconst rowLabels={first:\'İlk fark\',diff:\'Fark\',matched:\'Eşleşti\',unmatched:\'Eşleşmiyor\',ignored:\'Kanıt dışı\'};\nfunction renderRows(side){const list=$(\'rows-\'+side);list.replaceChildren();const entries=rowInfo(side);if(!entries.length){placeholder(side,\'Bu tarafta kayıt yok.\');return}for(const item of entries){const e=item.event,li=node(\'li\',\'log-row\');li.id=\'row-\'+side+\'-\'+e.line_number;li.dataset.kind=item.kind;li.append(node(\'div\',\'number\',String(e.line_number)));const content=node(\'div\');content.append(node(\'pre\',\'raw\',e.raw_line===\'\'?\'(boş satır)\':e.raw_line));const meta=node(\'div\',\'row-meta\');meta.append(node(\'span\',\'tag\',rowLabels[item.kind]));if(e.kind)meta.append(node(\'span\',\'\',e.kind));if(e.outcome)meta.append(node(\'span\',\'\',e.outcome));if(e.operation_id)meta.append(node(\'span\',\'\',\'op=\'+e.operation_id));if(item.kind===\'ignored\')meta.append(node(\'span\',\'\',e.status));if(item.peer!==undefined)meta.append(node(\'span\',\'\',(side===\'A\'?\'B\':\'A\')+\': \'+item.peer));content.append(meta);li.append(content);if(item.peer!==undefined){li.tabIndex=0;li.setAttribute(\'aria-label\',side+\' satır \'+e.line_number+\'; eşleşen satır \'+item.peer);li.addEventListener(\'click\',()=>chooseRow(side,e.line_number,item.peer));li.addEventListener(\'keydown\',ev=>{if(ev.key===\'Enter\'||ev.key===\' \'){ev.preventDefault();chooseRow(side,e.line_number,item.peer)}})}list.append(li)}}\nfunction evidenceBox(side,event,extra){const box=node(\'div\',\'evidence-box\');box.append(node(\'strong\',\'\',side+\' · Satır \'+event.line_number),node(\'pre\',\'raw\',event.raw_line));if(extra){box.append(node(\'strong\',\'\',side+\' · Satır \'+extra.line_number),node(\'pre\',\'raw\',extra.raw_line))}return box}\n$(\'model\').addEventListener(\'change\',()=>invalidate());\nfunction render(){\n const panel=$(\'suggestions\'),model=result.model;\n panel.hidden=false;panel.replaceChildren(node(\'h2\',\'\',model.enabled?\'Yerel model · Öneriler\':\'Yerel model kapalı\'));\n if(model.enabled){\n panel.append(node(\'p\',\'hint\',model.suggestions.length?\'Öneriler kanıt sayılmaz ve kararı değiştirmez. Benzerlik puanı olasılık değildir.\':\'Uygun öneri yok. Karar yalnız doğrudan kanıta dayanıyor.\'));\n for(const s of model.suggestions){\n const a=s.side===\'left\'?\'A\':\'B\';\n panel.append(node(\'p\',\'\',a+\' · Satır \'+s.event.line_number+\' → \'+s.reference.kind+\' / \'+s.outcome+\' · Benzerlik \'+s.similarity),node(\'pre\',\'raw\',s.event.raw_line),node(\'p\',\'hint\',\'Karşı kayıt \'+(a===\'A\'?\'B\':\'A\')+\' · Satır \'+s.reference.line_number),node(\'pre\',\'raw\',s.reference.raw_line));\n }\n }\nconst state=states[result.status];$(\'summary\').dataset.state=result.status;$(\'result-title\').textContent=state[0];$(\'result-desc\').textContent=state[1]+(result.evidence_complete?\'\':\' Kanıt kapsamı eksik.\');$(\'matched\').textContent=result.matched_count;$(\'unmatched\').textContent=result.unmatched_left.length+result.unmatched_right.length;$(\'ignored\').textContent=result.ignored_left.length+result.ignored_right.length;const reasons=$(\'reason-list\');reasons.replaceChildren();for(const reason of result.reasons)reasons.append(node(\'li\',\'\',reasonTranslations[reason]||reason));reasons.hidden=result.reasons.length===0;\nconst first=result.first_difference;$(\'first-evidence\').hidden=!first;$(\'first-pair\').replaceChildren();if(first){$(\'first-title\').textContent=\'İlk doğrulanabilir fark · \'+(first.type===\'outcome\'?\'Olay sonucu\':\'Olay sırası\');$(\'first-meta\').textContent=(first.operation_id?\'op=\'+first.operation_id+\' · \':\'\')+first.kind+\' · Referans sırasına göre\';$(\'first-pair\').append(evidenceBox(\'A\',first.left,first.order_witness?.left_other),evidenceBox(\'B\',first.right,first.order_witness?.right_other))}sides.forEach(renderRows);$(\'download-md\').disabled=false;$(\'download-json\').disabled=false}\n$(\'goto-diff\').addEventListener(\'click\',()=>{if(!result?.first_difference)return;const first=result.first_difference;for(const side of sides){const key=side===\'A\'?\'left\':\'right\';const row=$(\'row-\'+side+\'-\'+first[key].line_number);if(row)row.scrollIntoView({block:\'center\'})}});\n$(\'compare\').addEventListener(\'click\',async()=>{if(busy)return;const start=revision;busy=true;$(\'compare\').disabled=true;setStatus(\'Karşılaştırılıyor…\');try{const response=await fetch(\'/api/compare\',{method:\'POST\',headers:{\'Content-Type\':\'application/json\'},body:JSON.stringify({model:$(\'model\').checked,left:{format:$(\'format-A\').value,content:$(\'input-A\').value},right:{format:$(\'format-B\').value,content:$(\'input-B\').value}})});const data=await response.json();if(start!==revision)return;if(!response.ok)throw new Error(data.error||\'Karşılaştırma başarısız.\');result=data;render();setStatus(\'Karşılaştırma tamamlandı.\')}catch(error){if(start===revision){invalidate();setStatus(error.message||\'Yerel API erişilemedi.\',true)}}finally{busy=false;$(\'compare\').disabled=false}});\nfunction download(name,content,type){const url=URL.createObjectURL(new Blob([content],{type}));const a=node(\'a\');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}\nfunction fence(text){const longest=Math.max(2,...(text.match(/\\x60+/g)||[]).map(s=>s.length));const delim=\'\\x60\'.repeat(longest+1);return delim+\'text\\n\'+text+\'\\n\'+delim+\'\\n\'}\nfunction mdReport(){let text=\'# TraceBug — NoteLite karşılaştırması\\n\\nDurum: \'+states[result.status][0]+\'\\n\\nEşleşen olay: \'+result.matched_count+\'\\n\\nKanıt kapsamı: \'+(result.evidence_complete?\'Tam\':\'Eksik\')+\'\\n\\n\';if(result.first_difference){const d=result.first_difference;text+=\'## İlk doğrulanabilir fark\\n\\nTür: \'+d.type+\' — \'+d.kind+\'\\n\\n\';for(const key of [\'left\',\'right\']){for(const e of [d[key],d.order_witness?.[key+\'_other\']].filter(Boolean)){text+=\'- \'+(key===\'left\'?\'A\':\'B\')+\' satır \'+e.line_number+\'\\n\\n\'+fence(e.raw_line)+\'\\n\'}}}else{text+=\'İlk doğrulanabilir fark bulunmadı.\\n\\n\'}if(result.reasons.length)text+=\'## Sınırlamalar\\n\\n\'+result.reasons.map(r=>\'- \'+(reasonTranslations[r]||r)).join(\'\\n\')+\'\\n\\n\';text+=\'## Olay kayıtları\\n\\n\';for(const side of sides){text+=\'### \'+side+\'\\n\\n\';for(const item of rowInfo(side)){text+=\'Satır \'+item.event.line_number+\' — \'+rowLabels[item.kind]+\'\\n\\n\'+fence(item.event.raw_line)+\'\\n\'}}if(result.model.suggestions.length){text+=\'\\n## Model önerileri (kanıt değildir)\\n\';for(const s of result.model.suggestions)text+=s.event.source+\' satır \'+s.event.line_number+\' → \'+s.reference.kind+\' / \'+s.outcome+\' (benzerlik \'+s.similarity+\')\\n\'+fence(s.event.raw_line)}return text}\n$(\'download-md\').addEventListener(\'click\',()=>{if(result)download(\'TraceBug_Report.md\',mdReport(),\'text/markdown;charset=utf-8\')});$(\'download-json\').addEventListener(\'click\',()=>{if(result)download(\'TraceBug_Report.json\',JSON.stringify(result,null,2),\'application/json;charset=utf-8\')});loadSample();\n\nasync function verifyBrowser(){\n const checks=[[\'difference\',\'difference\'],[\'equal\',\'no_difference\'],[\'incomplete\',\'insufficient_evidence\'],[\'ambiguous\',\'ambiguous_alignment\'],[\'malformed\',\'insufficient_evidence\'],[\'order\',\'difference\'],[\'update\',\'difference\'],[\'readbackHint\',\'insufficient_evidence\'],[\'readbackHint\',\'insufficient_evidence\']];\n const banner=node(\'div\',\'panehead\',\'Tarayıcı testi çalışıyor…\');\n banner.setAttribute(\'role\',\'status\');document.querySelector(\'main\').prepend(banner);\n let n=0;\n const main=document.querySelector(\'main\');\n main.inert=true;\n try{\n for(const [example,expected] of checks){\n $(\'model\').checked=n!==8;$(\'example\').value=example;$(\'load-example\').click();$(\'compare\').click();\n const end=Date.now()+6000;\n while(busy && Date.now()<end)await new Promise(resolve=>setTimeout(resolve,25));\n if(busy||!result||result.status!==expected||$(\'summary\').dataset.state!==expected)throw Error(example);\n if(example===\'update\'){\n for(const side of sides){const row=$(\'row-\'+side+\'-5\');if(!row||row.dataset.kind!==\'first\'||row.querySelector(\'.raw\').textContent!==$(\'input-\'+side).value.split(\'\\n\')[4])throw Error(\'Güncelleme \'+side)}\n if(result.first_difference.kind!==\'readback\')throw Error(\'Okuma\');\n }\n if(example===\'readbackHint\'){\n const enabled=n===7;\n if(result.model.enabled!==enabled||result.first_difference||result.model.suggestions.length!==Number(enabled)||$(\'suggestions\').textContent.includes(\'readback / absent\')!==enabled||mdReport().includes(\'readback / absent\')!==enabled)throw Error(\'Model\');\n }\n if(example===\'difference\'){\n for(const side of sides){\n const row=$(\'row-\'+side+\'-2\');\n if(!row||row.dataset.kind!==\'first\'||row.querySelector(\'.raw\').textContent!==$(\'input-\'+side).value.split(\'\\n\')[1])throw Error(\'Ham satır \'+side);\n }\n $(\'row-A-2\').click();\n if(!$(\'row-B-2\').classList.contains(\'selected\'))throw Error(\'Satır eşleştirme\');\n }\n if(expected!==\'difference\'&&!$(\'first-evidence\').hidden)throw Error(\'Eski kanıt\');\n n++;\n }\n banner.textContent=\'Tarayıcı ve yerel API testi geçti · \'+n+\'/9 vaka\';\n banner.style.color=\'var(--cyan)\';\n }catch(err){banner.textContent=\'Test durdu · \'+n+\'/9 geçti · \'+err.message;banner.style.color=\'var(--red)\'}\n finally{main.inert=false;$(\'model\').checked=true;$(\'example\').value=\'update\';loadSample();$(\'compare\').click();window.scrollTo(0,0)}\n}\nif(location.search===\'?test=1\')verifyBrowser();\n</script>\n</body>\n</html>\n'
MAX_BODY = 512 * 1024
MAX_LOG_BYTES = 100 * 1024
MAX_LINES = 1000
FORMATS = {"text", "jsonl"}


class InputError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def parse_input(value, side):
    if not isinstance(value, dict):
        raise InputError(f"{side}: format ve content alanları gerekli.")
    fmt, content = value.get("format"), value.get("content")
    if not isinstance(fmt, str) or fmt not in FORMATS:
        raise InputError(f"{side}: biçim text veya jsonl olmalı.")
    if not isinstance(content, str):
        raise InputError(f"{side}: içerik metin olmalı.")
    try:
        data = content.encode("utf-8")
    except UnicodeEncodeError:
        raise InputError(f"{side}: geçersiz Unicode içeriği.") from None
    if len(data) > MAX_LOG_BYTES:
        raise InputError(f"{side}: kayıt en fazla 100 KiB olabilir.", 413)
    # Match Gate 1's physical-file line handling, including CRLF.
    lines = list(io.StringIO(content, newline=None))
    if len(lines) > MAX_LINES:
        raise InputError(f"{side}: en fazla {MAX_LINES} satır olabilir.", 413)
    return list(parse(lines, side, fmt))


import math
from collections import Counter

TRAIN = {
 'committed': ['note written successfully','note stored successfully','save completed successfully','note saved successfully'],
 'rejected': ['note write failed','note storage failed','save failed','note save rejected']
}
def words(s):
    # Normalize a narrow vocabulary. Unknown words remain visible to the veto.
    aliases = {**dict.fromkeys("write storage save persist commit".split(),"save"),
               **dict.fromkeys("written stored saved persisted".split(),"saved"),
               **dict.fromkeys("successful successfully succeeded completed".split(),"successfully"),
               **dict.fromkeys("failure failed denied rejected".split(),"failed")}
    return Counter(aliases.get(token,token) for token in s.lower().split())
def train():
    docs=[(label,words(t)) for label,examples in TRAIN.items() for t in examples]
    df=Counter(w for _,d in docs for w in d)
    return docs,{w:1+math.log((1+len(docs))/(1+n)) for w,n in df.items()}
DOCS,IDF=train()
def predict(message):
    tokens=message.lower().split()
    if len(tokens)!=len(set(tokens)):return None
    q=words(message)
    if "failed" in q and "saved" in q:return None
    if q["save"]>1 and set(tokens)&{"save"} and len(tokens)==3:q["save"]=1
    if not q or set(q)-IDF.keys() or max(q.values())>1:return None
    good=set(q)&{'successfully','completed'}
    bad=set(q)&{'failed','rejected'}
    if bool(good)==bool(bad) or not set(q)&{'save','write','written','stored','saved','storage'}:return None
    def dot(a,b):return sum(v*b[w]*IDF[w]**2 for w,v in a.items())
    scores={k:0 for k in TRAIN}
    for label,d in DOCS:
        scores[label]=max(scores[label],dot(q,d)/math.sqrt(dot(q,q)*dot(d,d)))
    label=max(scores,key=scores.get)
    if scores[label]<.68 or abs(scores['committed']-scores['rejected'])<.20:return None
    if (label=='committed')!=bool(good):return None
    return label,round(scores[label],3)

# Readback suggestions use their own vocabulary and labels, not persistence guesses.
READBACK_TRAIN={
 'present':['expected value found','expected content present','readback matched','expected note matched'],
 'absent':['expected value missing','expected content absent','readback mismatched','expected note missing'],
}
def readback_words(message):
    aliases={**dict.fromkeys('value content note record'.split(),'value'),
             **dict.fromkeys('present matched found'.split(),'present'),
             **dict.fromkeys('absent missing mismatched'.split(),'absent')}
    return Counter(aliases.get(token,token) for token in message.lower().split())
def train_readback():
    docs=[(label,readback_words(t)) for label,examples in READBACK_TRAIN.items() for t in examples]
    df=Counter(w for _,d in docs for w in d)
    return docs,{w:1+math.log((1+len(docs))/(1+n)) for w,n in df.items()}
READBACK_DOCS,READBACK_IDF=train_readback()
def predict_readback(message):
    tokens=message.lower().split()
    q=readback_words(message)
    if (not q or len(tokens)!=len(set(tokens)) or set(q)-READBACK_IDF.keys()
            or max(q.values())>1 or bool(q['present'])==bool(q['absent'])):return None
    if not (q['readback'] or (q['expected'] and q['value'])):return None
    def dot(a,b):return sum(v*b[w]*READBACK_IDF[w]**2 for w,v in a.items())
    scores={k:0 for k in READBACK_TRAIN}
    for label,d in READBACK_DOCS:
        scores[label]=max(scores[label],dot(q,d)/math.sqrt(dot(q,q)*dot(d,d)))
    label=max(scores,key=scores.get)
    if scores[label]<.68 or abs(scores['present']-scores['absent'])<.20:return None
    if (label=='present')!=bool(q['present']):return None
    return label,round(scores[label],3)

def hints(report,enabled):
    result={'enabled':enabled,'suggestions':[]}
    if not enabled or report['status']=='ambiguous_alignment':return result
    for side,other in [('left','right'),('right','left')]:
        candidates={}
        for event in report['ignored_'+side]:
            if event['status']!='unknown':continue
            m=re.fullmatch(r'([A-Za-z ]{3,100}) op=([A-Za-z0-9_-]{1,64})',event['raw_line'])
            if m:candidates.setdefault(m[2],[]).append((event,m[1]))
        for ref in report['unmatched_'+other]:
            op=ref['operation_id']
            if ref['kind'] not in ('persistence','readback') or len(candidates.get(op,[]))!=1:continue
            event,message=candidates[op][0]
            anchors={m[side]['kind']:m[side]['sequence'] for m in report['matches'] if m[side]['operation_id']==op}
            if ref['kind']=='persistence':
                if not anchors.get('save_request',0) or not anchors['save_request']<event['sequence']<anchors.get('ui_feedback',0):continue
                prediction=predict(message)
            else:
                # Require four matched, ordered anchors; the unknown line must be the next physical line.
                stages=('save_request','persistence','ui_feedback','reopen')
                if not all(st in anchors for st in stages):continue
                positions=[anchors[st] for st in stages]
                if positions!=sorted(set(positions)) or event['sequence']!=positions[-1]+1:continue
                prediction=predict_readback(message)
            if prediction:
                result['suggestions'].append(dict(side=side,event=event,reference=ref,outcome=prediction[0],similarity=prediction[1]))
    return result

def compare_payload(payload):
    if not isinstance(payload, dict):
        raise InputError("Giriş bir JSON nesnesi olmalı.")
    left = parse_input(payload.get("left"), "A")
    right = parse_input(payload.get("right"), "B")
    enabled=payload.get("model",False)
    if type(enabled) is not bool:raise InputError("model boolean olmalı.")
    report=compare(left,right)
    report["model"]=hints(report,enabled)
    return report


class TraceBugHandler(BaseHTTPRequestHandler):
    server_version = "TraceBugLocal/3"
    sys_version = ""

    def log_message(self, fmt, *args):
        # Request bodies and raw evidence are never logged.
        pass

    def send_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; "
                         "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, payload):
        self.send_bytes(status, json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8"),
                        "application/json; charset=utf-8")

    def authorized_host(self):
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update({"127.0.0.1", "localhost"})
        host = self.headers.get("Host", "").lower()
        if host not in allowed:
            self.send_json(403, {"error": "Yalnız yerel adres erişimine izin verilir."})
            return False
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + host:
            self.send_json(403, {"error": "Çapraz kaynak isteği reddedildi."})
            return False
        return True

    def do_GET(self):
        if not self.authorized_host():
            return
        if urlsplit(self.path).path == "/":
            try:
                data = HTML.encode("utf-8")
            except OSError:
                self.send_json(500, {"error": "Yerel arayüz dosyası bulunamadı."})
                return
            self.send_bytes(200, data, "text/html; charset=utf-8")
        elif urlsplit(self.path).path == "/health":
            self.send_json(200, {"status": "ok"})
        elif urlsplit(self.path).path == "/api/compare":
            self.send_json(405, {"error": "POST gerekli."})
        else:
            self.send_json(404, {"error": "Bulunamadı."})

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        if not self.authorized_host():
            return
        if urlsplit(self.path).path != "/api/compare":
            self.send_json(404, {"error": "Bulunamadı."})
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_json(400, {"error": "Parçalı aktarım desteklenmiyor."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Content-Type application/json olmalı."})
            return
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.send_json(411, {"error": "Geçerli Content-Length gerekli."})
            return
        if len(lengths[0]) > 12 or int(lengths[0]) > MAX_BODY:
            self.send_json(413, {"error": "İstek çok büyük."})
            return
        if int(lengths[0]) == 0:
            self.send_json(400, {"error": "Boş JSON isteği."})
            return
        try:
            self.connection.settimeout(10)
            data = self.rfile.read(int(lengths[0]))
            if len(data) != int(lengths[0]):
                raise InputError("Eksik istek gövdesi.")
            payload = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields,
                                 parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
            result = compare_payload(payload)
        except InputError as exc:
            self.send_json(exc.status, {"error": str(exc)})
            return
        except (UnicodeError, ValueError, RecursionError):
            self.send_json(400, {"error": "Geçersiz JSON isteği."})
            return
        except TimeoutError:
            self.send_json(408, {"error": "İstek zaman aşımına uğradı."})
            return
        self.send_json(200, result)


def make_server(port=8765):
    return ThreadingHTTPServer(("127.0.0.1", port), TraceBugHandler)



def launch():
    import webbrowser, os, threading
    try:
        server = make_server(8765)
    except OSError:
        server = make_server(0)
    with server:
        url = f"http://127.0.0.1:{server.server_address[1]}/?test=1"
        print("TraceBug | " + url, flush=True)
        print("Durdurmak icin Ctrl+C", flush=True)
        def open_ui():
            import subprocess
            if sys.platform == "win32":
                for key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
                    if os.getenv(key):
                        chrome=Path(os.environ[key])/"Google/Chrome/Application/chrome.exe"
                        if chrome.is_file():
                            try:
                                subprocess.Popen([str(chrome), url])
                                return
                            except OSError:
                                continue
            webbrowser.open(url)
        if "--no-browser" not in sys.argv:
            threading.Timer(0.4, open_ui).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    launch()
