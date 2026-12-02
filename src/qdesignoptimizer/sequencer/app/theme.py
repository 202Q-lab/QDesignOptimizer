"""Colours and the page stylesheet. One home for every visual constant."""

from __future__ import annotations

#: Status -> (text colour, background). One colour per meaning.
STATUS_COLORS = {
    "running": ("#0d47a1", "#bbdefb"),
    "done": ("#1b5e20", "#c8e6c9"),
    "failed": ("#b71c1c", "#ffcdd2"),
    "interrupted": ("#e65100", "#ffe0b2"),
    "committing": ("#0d47a1", "#bbdefb"),
    # Loops (engine/loop.py)
    "applying step": ("#0d47a1", "#bbdefb"),
    "waiting": ("#37474f", "#eceff1"),
    "queued": ("#37474f", "#eceff1"),
    "converged": ("#1b5e20", "#c8e6c9"),
    "unresolved": ("#e65100", "#ffe0b2"),
    "max rounds reached": ("#e65100", "#ffe0b2"),
    "stopped": ("#37474f", "#eceff1"),
    "not met": ("#b71c1c", "#ffcdd2"),
}

RUN_COLORS = {
    "idle": "#546e7a",
    "running": "#0d47a1",
    "finished": "#1b5e20",
    "stopped": "#546e7a",
    "aborted": "#b71c1c",
    "error": "#b71c1c",
    "stopped unexpectedly": "#b71c1c",
}

MUTED = "#607d8b"
#: The lines beside the queue from a study to the ones waiting for it:
#: a colour per independent chain, in order (none of them red: red marks
#: a study queued before what it needs).
DEPENDENCY_COLORS = (
    "#5c6bc0",  # indigo
    "#00897b",  # teal
    "#ef6c00",  # orange
    "#8e24aa",  # purple
    "#7cb342",  # green
    "#6d4c41",  # brown
)
SELECTED_BG = "#e3f2fd"

CSS = """
body { font-family: "Segoe UI", system-ui, sans-serif; margin: 0;
       background: #fafafa; color: #263238; font-size: 14px; }
.qs-page { padding: 8px 12px; height: 100vh; box-sizing: border-box;
           display: flex; flex-direction: column; }
.qs-header { display: flex; flex-wrap: wrap; align-items: center;
             gap: 10px; margin-bottom: 10px; }
.qs-logo { height: 26px; }
.qs-project { margin-bottom: 8px; font-weight: 600; }
.qs-navhead { display: flex; justify-content: space-between;
              align-items: center; margin: 10px 0 4px;
              border-bottom: 1px solid #eceff1; padding-bottom: 2px; }
.qs-title { font-size: 20px; font-weight: 600; }
.qs-new-buttons { display: flex; flex-direction: column; gap: 6px;
                  align-items: flex-start; margin: 8px 0 12px;
                  padding-bottom: 12px; border-bottom: 1px solid #eceff1; }
.qs-btn-large { padding: 6px 16px; font-size: 14px; min-width: 240px;
                text-align: left; }
.qs-muted { color: #607d8b; }
.qs-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
          margin: 8px 0; }
.qs-btn { border: 1px solid #b0bec5; background: white; border-radius: 6px;
          padding: 5px 12px; cursor: pointer; font-size: 13px; }
.qs-btn:hover { background: #eceff1; }
.qs-btn:disabled { opacity: 0.45; cursor: default; }
.qs-btn-primary { border-color: #1565c0; color: #1565c0; }
.qs-btn-danger { border-color: #b71c1c; color: #b71c1c; }
.qs-icon { border: none; background: none; cursor: pointer; padding: 0 4px;
           font-size: 14px; color: #546e7a; }
.qs-icon:hover { color: #1565c0; }
/* Left (shared queue | divider | projects) | divider | editor. The left
   width is --qs-left and the queue's height --qs-top, set by dragging the
   dividers (assets/splitter.js). */
.qs-main { display: grid; flex: 1; min-height: 0;
           grid-template-columns: var(--qs-left, 42%) 8px minmax(0, 1fr); }
.qs-left { display: flex; flex-direction: column; min-height: 0;
           min-width: 0; }
.qs-left > .qs-area { flex: 1 1 0; }
.qs-left > .qs-area:first-child { flex: 0 0 var(--qs-top, 50%);
                                  box-sizing: border-box; }
.qs-area { background: white; border: 1px solid #cfd8dc; border-radius: 8px;
           padding: 0 12px 10px; overflow: auto; min-height: 0; }
.qs-editor-area { height: 100%; box-sizing: border-box; }
/* An area's first row: its side padding is taken back, so the colour goes
   from edge to edge. */
.qs-area-head { display: flex; justify-content: space-between;
                align-items: center; gap: 8px; height: 34px;
                box-sizing: border-box; padding: 0 12px;
                margin: 0 -12px 10px; background: #1f3a5f;
                position: sticky; top: 0; z-index: 6;
                /* Scrolled sideways (a wide table), the colour goes on. */
                box-shadow: 0 0 0 100vw #1f3a5f;
                clip-path: inset(0 -100vw 0 0); }
.qs-area-title { font-size: 14px; text-transform: uppercase;
                 letter-spacing: 0.06em; color: white; margin: 0;
                 position: sticky; left: 0; }
.qs-area-what { text-transform: none; letter-spacing: 0; font-weight: 400;
                color: #cfdcec; }
/* Jumped to, a heading is below that row, not under it. */
.qs-area [id^="title-"] { scroll-margin-top: 40px; }
/* Two classes: over .qs-field label. */
.qs-checks .dash-options-list-option {
  display: flex; align-items: flex-start; gap: 7px; padding: 3px 0;
  font-size: 12px; }
.qs-splitter { cursor: col-resize; position: relative; }
.qs-splitter::after { content: ""; position: absolute; top: 0; bottom: 0;
                      left: 3px; width: 2px; background: #cfd8dc; }
.qs-splitter-rows { cursor: row-resize; flex: 0 0 8px; }
.qs-splitter-rows::after { top: 3px; bottom: auto; left: 0; right: 0;
                           width: auto; height: 2px; }
.qs-splitter:hover::after, .qs-splitter.qs-active::after {
  background: #1565c0; }
.qs-inset { border: 1px solid #eceff1; border-radius: 6px; padding: 8px;
            margin: 6px 0; }
.qs-mode { display: flex; flex-wrap: wrap; justify-content: space-between;
           align-items: center; gap: 8px; border-radius: 6px;
           padding: 6px 10px; margin-bottom: 8px; }
.qs-valid { background: #e8f5e9; border: 1px solid #66bb6a;
            border-radius: 6px; padding: 8px 12px; margin: 8px 0; }
.qs-mode-inspect { background: #eceff1; border: 1px solid #cfd8dc; }
.qs-mode-edit { background: #e8f5e9; border: 1px solid #66bb6a; }
.qs-warning { background: #fff8e1; border: 1px solid #ffb300;
              border-radius: 6px; padding: 8px; margin-bottom: 8px; }
.qs-sticky { position: sticky; top: 34px; z-index: 5; background: #fff; }
/* What is asked before unsaved edits go: seen from wherever it was asked. */
#unsaved-warning { position: sticky; top: 34px; z-index: 6; }
.qs-flag { background: #fff8e1; border-left: 3px solid #ffb300;
           padding: 3px 8px; margin: 4px 0; }
.qs-brow { padding: 2px 4px; border-radius: 4px; }
.qs-readme { font-size: 13px; }
/* Narrower than this, the areas stack and the page scrolls. */
@media (max-width: 1100px) {
  .qs-page { height: auto; }
  /* minmax(0, ...): the column is the window's width, not its widest
     content's (a report's tables), so pictures shrink to fit. */
  .qs-main { grid-template-columns: minmax(0, 1fr); gap: 8px; }
  .qs-splitter { display: none; }
  .qs-area { overflow: visible; }
  .qs-area-head { clip-path: none; box-shadow: none; }
  /* As tall as what they hold: a long queue must not run under the
     project area (it did, hidden behind it). */
  .qs-left { gap: 8px; }
  .qs-left > .qs-area, .qs-left > .qs-area:first-child { flex: none; }
}
.qs-seqrow { border-bottom: 1px solid #eceff1; padding: 4px 0; }
.qs-table { width: 100%; border-collapse: collapse; }
.qs-table th { text-align: left; font-weight: 500; color: #607d8b;
               border-bottom: 1px solid #b0bec5; padding: 6px; }
.qs-table td { border-bottom: 1px solid #eceff1; padding: 6px;
               vertical-align: top; }
.qs-row { cursor: pointer; }
.qs-table td.qs-num, .qs-table th.qs-num {
    border-right: 1px solid #cfd8dc; }
.qs-table td.qs-lanes, .qs-table th.qs-lanes { position: relative;
    padding: 0; }
.qs-lane { position: absolute; width: 2px; }
.qs-lane-node { position: absolute; top: 16px; width: 8px; height: 8px;
    margin-top: -4px; border-radius: 50%; box-sizing: border-box;
    border: 1px solid #fff; }
.qs-lane-arrow { position: absolute; top: 16px; margin-top: -11px;
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-top: 6px solid; }
.qs-row:hover { background: #f5f9ff; }
.qs-chip { display: inline-block; border-radius: 10px; padding: 1px 9px;
           font-size: 12px; white-space: nowrap; }
.qs-h { margin: 0 0 8px; font-size: 15px; }
.qs-pick { cursor: pointer; }
.qs-pick:hover { color: #1565c0; }
.qs-small { font-size: 12px; color: #607d8b; }
.qs-tag-by { background: #f3e5f5 !important; color: #6a1b9a !important; }
.qs-by { margin: 4px 0; padding: 4px 8px; background: #f3e5f5; color: #4a148c;
  border-radius: 4px; font-size: 13px; }
.qs-jump { font-size: 13px; margin: 6px 0 2px; }
.qs-jump a { color: inherit; }
/* Running, Queue, On hold, Completed: each under a bold line. */
.qs-part { border-top: 3px solid #78909c; margin-top: 18px;
           padding-top: 8px; }
.qs-section > summary { cursor: pointer; list-style: revert; }
.qs-section > summary > h3 { display: inline; }
.qs-tag-code { background: #fff8e1 !important; color: #8d6e00 !important; }
.qs-thumb { border: 1px solid #cfd8dc; border-radius: 4px; padding: 2px;
            background: white; cursor: zoom-in; }
.qs-thumb:hover { border-color: #1565c0; }
.qs-thumb img { display: block; max-width: 180px; max-height: 100px; }
.qs-thumb-stale img { opacity: 0.35; }
.qs-lightbox { position: fixed; inset: 0; z-index: 1000; display: flex;
               align-items: center; justify-content: center; }
.qs-lightbox-back { position: absolute; inset: 0; cursor: zoom-out;
                    background: rgba(38, 50, 56, 0.6); }
.qs-lightbox-card { position: relative; background: white; border-radius: 8px;
                    padding: 12px 16px; box-sizing: border-box;
                    width: min(1100px, 94vw); max-height: 94vh; overflow: auto; }
.qs-lightbox-head { display: flex; justify-content: space-between;
                    align-items: center; margin-bottom: 6px; }
.qs-lightbox-card img { width: auto !important; max-width: 100%;
                        max-height: 68vh; display: block; margin: 0 auto; }
.qs-tag-waits { background: #e3f2fd !important; color: #0d47a1 !important;
                white-space: normal !important; }
.qs-tag-editing { background: #fff3e0 !important; color: #e65100 !important; }
.qs-tag-type { background: #eceff1 !important; color: #37474f !important; }
.qs-tag { display: inline-block; border-radius: 4px; padding: 0 6px;
          font-size: 11px; background: #ede7f6; color: #4527a0;
          white-space: nowrap; }
.qs-btn-small { padding: 2px 8px; font-size: 12px; }
.qs-file { max-height: 420px; }
.qs-tabs { margin-top: 10px; }
.qs-row[draggable="true"] { cursor: grab; }
.qs-dragging { opacity: 0.4; }
.qs-drop-before td { box-shadow: inset 0 2px 0 #1565c0; }
.qs-drop-after td { box-shadow: inset 0 -2px 0 #1565c0; }
.qs-pre { background: #263238; color: #eceff1; border-radius: 6px;
          padding: 8px; font-size: 12px; max-height: 260px;
          overflow: auto; white-space: pre-wrap; }
/* A report's wide tables scroll sideways on their own, not the page. */
.qs-report table { display: block; max-width: 100%; overflow-x: auto; }
/* The design's picture fits the column; a side note in a table is small. */
.qs-report img { max-width: 100%; height: auto; }
.qs-report td em { color: #6b7380; font-size: 11px; }
.qs-field { margin: 6px 0; }
.qs-field label { display: block; font-size: 12px; color: #607d8b; }
.qs-field textarea { width: 100%; font-family: Consolas, monospace;
                     font-size: 12px; }
.qs-problems { background: #fff3e0; border: 1px solid #ffb74d;
               border-radius: 6px; padding: 8px 12px; margin: 8px 0; }
.qs-message { min-height: 20px; color: #37474f; }
.qs-form { margin: 8px 0; }
.qs-sec { border-left: 2px solid #cfd8dc; margin: 6px 0 6px 4px;
          padding-left: 10px; }
.qs-sec > summary { cursor: pointer; padding: 2px 0; }
.qs-sec-body { padding: 2px 0 4px; }
.qs-off { opacity: 0.55; border-left-style: dashed; }
.qs-off-tag { color: #b71c1c; font-size: 12px; }
.qs-frow { display: grid; grid-template-columns: minmax(140px, 38%) 1fr;
           gap: 8px; align-items: center; margin: 2px 0; }
.qs-frow label { font-size: 12px; color: #455a64; overflow-wrap: anywhere; }
/* The new-study form: the same row for every choice. */
.qs-nrow { display: grid; grid-template-columns: 110px minmax(0, 420px);
           gap: 12px; align-items: center; margin: 8px 0; }
.qs-nrow > label { font-size: 13px; color: #455a64; }
/* On hold / Add to queue: a green circle beside the one chosen. */
.qs-toggle { display: inline-flex; gap: 22px; }
.qs-toggle .dash-options-list-option,
.qs-toggle .dash-options-list-option:hover,
.qs-toggle .dash-options-list-option.selected { display: inline-flex;
             align-items: center; gap: 7px; margin: 0; padding: 4px 0;
             cursor: pointer; font-size: 13px; background: none;
             color: #263238; }
.qs-toggle input[type=radio] { appearance: none; width: 14px; height: 14px;
             margin: 0; border: 2px solid #b0bec5; border-radius: 50%;
             background: white; cursor: pointer; display: block; }
.qs-toggle input[type=radio]:checked { background: #2e9e4f;
             border-color: #2e9e4f; }
.qs-named { display: flex; gap: 10px; align-items: center; font-size: 13px;
            color: #455a64; }
.qs-named + .qs-named { margin-top: 6px; }
.qs-named > .qs-pick { flex: 1; min-width: 0; }
.qs-input { width: 100%; box-sizing: border-box; padding: 2px 6px;
            font-size: 13px; }
.qs-mono { font-family: Consolas, monospace; font-size: 12px; }
.qs-scroll { max-height: 380px; overflow: auto; }
/* Making a report takes a while: a wheel turns until it is there. */
.qs-busy { display: flex; align-items: center; gap: 10px; padding: 12px 0;
           color: #455a64; font-size: 13px; }
.qs-spinner { width: 22px; height: 22px; border-radius: 50%;
              border: 3px solid #cfd8dc; border-top-color: #1565c0;
              animation: qs-spin 0.9s linear infinite; flex: none; }
@keyframes qs-spin { to { transform: rotate(360deg); } }
"""
