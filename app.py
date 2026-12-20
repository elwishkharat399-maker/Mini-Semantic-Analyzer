# -*- coding: utf-8 -*-
"""
Mini Semantic Analyzer for Error Detection
------------------------------------------
Two analysis modes:
  1. RULE-BASED (default, NO API key required)
     Uses semantic_engine.py — Python AST analysis + JS regex patterns.
  2. GEMINI-ENHANCED (set GEMINI_API_KEY env var)
     Sends code to Gemini 3.8 Flash for deeper AI-powered analysis.

Run:
    python app.py
    open http://localhost:5000
"""

import os
import json
from flask import Flask, request, jsonify, render_template_string
from semantic_engine import analyze as rule_analyze

app = Flask(__name__)

# ─── Gemini client (optional) ──────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
gemini_client = None

if GEMINI_API_KEY:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print("[INFO] Gemini API connected — AI-enhanced mode active.")
    except ImportError:
        print("[WARN] google-genai not installed. Falling back to rule-based mode.")
else:
    print("[INFO] No GEMINI_API_KEY found — running in rule-based mode (no API key needed).")

MODEL = "gemini-3.8-flash"

ANALYSIS_SCHEMA = {
    "type": "object",
    "required": ["language", "summary", "errors", "suggestions"],
    "properties": {
        "language": {"type": "string"},
        "summary": {"type": "string"},
        "errors": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type", "line", "description", "severity"],
                "properties": {
                    "type": {"type": "string"},
                    "line": {"type": ["integer", "null"]},
                    "description": {"type": "string"},
                    "severity": {"type": "string", "enum": ["critical", "warning", "info"]},
                },
            },
        },
        "suggestions": {"type": "array", "items": {"type": "string"}},
    },
}

SYSTEM_INSTRUCTION = (
    "You are a world-class semantic code analyzer. "
    "Analyze the provided code for semantic errors: wrong variable usage, "
    "logic errors, type mismatches, undefined variables, unreachable code, "
    "null dereferences, infinite loops, and anti-patterns. "
    "Classify each error by severity: 'critical' (runtime crash), "
    "'warning' (bad practice), or 'info' (style/minor). "
    "Focus on SEMANTIC errors, not syntax errors."
)

# ─────────────────────────────────────────────────────────
# HTML Template (single-page app)
# ─────────────────────────────────────────────────────────
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>Mini Semantic Analyzer</title>
  <style>
    :root{
      --bg:#0f1117;--surface:#1a1d27;--surface2:#22263a;
      --border:#2e3250;--accent:#6c63ff;--accent2:#00d4aa;
      --text:#e2e8f0;--muted:#8892b0;
      --critical:#ff4757;--warning:#ffa502;--info:#1e90ff;--success:#2ed573;
      --radius:12px;
    }
    *{box-sizing:border-box;margin:0;padding:0;}
    body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;}
    header{
      background:linear-gradient(135deg,var(--surface) 0%,#1e213a 100%);
      border-bottom:1px solid var(--border);
      padding:1.2rem 2rem;display:flex;align-items:center;gap:1rem;
    }
    .logo{
      width:38px;height:38px;background:linear-gradient(135deg,var(--accent),var(--accent2));
      border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:1.2rem;
    }
    header h1{font-size:1.3rem;font-weight:700;}
    header p{font-size:.8rem;color:var(--muted);}
    .mode-badge{
      margin-left:auto;font-size:.72rem;font-weight:600;
      padding:.3rem .8rem;border-radius:999px;letter-spacing:.04em;
    }
    .mode-ai{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;}
    .mode-rule{background:linear-gradient(135deg,#22263a,#2e3250);color:var(--accent2);border:1px solid var(--border);}
    .container{
      max-width:1400px;margin:0 auto;padding:2rem;
      display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;
    }
    @media(max-width:900px){.container{grid-template-columns:1fr;}}
    .card{
      background:var(--surface);border:1px solid var(--border);
      border-radius:var(--radius);padding:1.5rem;
      display:flex;flex-direction:column;gap:1rem;
    }
    .card-title{font-size:.85rem;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.1em;}
    .editor-controls{display:flex;gap:.75rem;flex-wrap:wrap;align-items:center;}
    select,textarea{
      width:100%;background:var(--surface2);border:1px solid var(--border);
      border-radius:8px;color:var(--text);padding:.75rem 1rem;
      font-size:.9rem;outline:none;transition:border-color .2s;
    }
    select{width:auto;cursor:pointer;}
    select:focus,textarea:focus{border-color:var(--accent);}
    textarea{
      font-family:'Cascadia Code','Fira Code','Consolas',monospace;
      font-size:.85rem;line-height:1.6;resize:vertical;min-height:320px;
    }
    .example-btn{
      background:var(--surface2);border:1px solid var(--border);
      color:var(--muted);border-radius:6px;padding:.4rem .8rem;
      font-size:.78rem;cursor:pointer;transition:all .2s;
    }
    .example-btn:hover{border-color:var(--accent);color:var(--text);}
    .analyze-btn{
      background:linear-gradient(135deg,var(--accent),#8b80ff);
      border:none;color:#fff;font-size:.95rem;font-weight:600;
      padding:.75rem 2rem;border-radius:8px;cursor:pointer;
      transition:transform .15s,opacity .15s;
      display:flex;align-items:center;gap:.5rem;width:fit-content;
    }
    .analyze-btn:hover{transform:translateY(-1px);opacity:.92;}
    .analyze-btn:disabled{opacity:.5;cursor:not-allowed;transform:none;}
    .spinner{
      width:16px;height:16px;border:2px solid rgba(255,255,255,.3);
      border-top-color:#fff;border-radius:50%;
      animation:spin .7s linear infinite;display:none;
    }
    .loading .spinner{display:block;}
    .loading .btn-icon{display:none;}
    @keyframes spin{to{transform:rotate(360deg);}}
    .results-panel{min-height:400px;}
    .summary-box{
      background:var(--surface2);border:1px solid var(--border);
      border-radius:8px;padding:1rem;font-size:.88rem;line-height:1.6;
    }
    .lang-tag{
      display:inline-block;
      background:linear-gradient(135deg,var(--accent),var(--accent2));
      color:#fff;font-size:.72rem;font-weight:700;
      padding:.2rem .7rem;border-radius:999px;margin-bottom:.5rem;
    }
    .stats-row{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem;}
    .stat-card{
      background:var(--surface2);border:1px solid var(--border);
      border-radius:8px;padding:.8rem;text-align:center;
    }
    .stat-number{font-size:1.6rem;font-weight:800;}
    .stat-label{font-size:.72rem;color:var(--muted);margin-top:.2rem;}
    .stat-critical .stat-number{color:var(--critical);}
    .stat-warning  .stat-number{color:var(--warning);}
    .stat-info     .stat-number{color:var(--info);}
    .errors-list{display:flex;flex-direction:column;gap:.75rem;}
    .error-card{
      background:var(--surface2);border-left:3px solid var(--border);
      border-radius:0 8px 8px 0;padding:.85rem 1rem;
    }
    .error-card.critical{border-left-color:var(--critical);}
    .error-card.warning {border-left-color:var(--warning);}
    .error-card.info    {border-left-color:var(--info);}
    .error-header{display:flex;align-items:center;gap:.5rem;margin-bottom:.4rem;}
    .severity-badge{
      font-size:.65rem;font-weight:700;padding:.15rem .5rem;
      border-radius:4px;text-transform:uppercase;letter-spacing:.06em;
    }
    .severity-badge.critical{background:rgba(255,71,87,.2);color:var(--critical);}
    .severity-badge.warning {background:rgba(255,165,2,.2);color:var(--warning);}
    .severity-badge.info    {background:rgba(30,144,255,.2);color:var(--info);}
    .error-type{font-size:.82rem;font-weight:600;}
    .error-line{font-size:.75rem;color:var(--muted);margin-left:auto;}
    .error-desc{font-size:.83rem;color:var(--muted);line-height:1.5;}
    .suggestions-list{list-style:none;display:flex;flex-direction:column;gap:.5rem;}
    .suggestions-list li{
      background:var(--surface2);border:1px solid var(--border);
      border-radius:8px;padding:.7rem 1rem;font-size:.83rem;
      line-height:1.5;display:flex;gap:.6rem;
    }
    .suggestions-list li::before{content:">>";color:var(--accent2);font-weight:bold;flex-shrink:0;}
    .empty-state{
      display:flex;flex-direction:column;align-items:center;
      justify-content:center;gap:.75rem;height:100%;
      min-height:300px;color:var(--muted);text-align:center;
    }
    .empty-icon{font-size:2.5rem;}
    .error-alert{
      background:rgba(255,71,87,.1);border:1px solid rgba(255,71,87,.4);
      border-radius:8px;padding:1rem;color:var(--critical);font-size:.88rem;
    }
    .section-title{
      font-size:.8rem;font-weight:600;color:var(--muted);
      text-transform:uppercase;letter-spacing:.08em;margin-top:.5rem;
    }
    .no-errors{
      background:rgba(46,213,115,.1);border:1px solid rgba(46,213,115,.3);
      border-radius:8px;padding:.8rem 1rem;color:var(--success);font-size:.88rem;
    }
    .mode-info-bar{
      background:var(--surface2);border-bottom:1px solid var(--border);
      padding:.5rem 2rem;font-size:.78rem;color:var(--muted);
      display:flex;align-items:center;gap:.5rem;
    }
    .mode-info-bar span{color:var(--accent2);font-weight:600;}
  </style>
</head>
<body>

<header>
  <div class="logo">&#128269;</div>
  <div>
    <h1>Mini Semantic Analyzer</h1>
    <p>Error Detection &mdash; Rule-Based + AI Powered</p>
  </div>
  <span class="mode-badge {{ 'mode-ai' if ai_mode else 'mode-rule' }}">
    {{ 'AI Mode (Gemini)' if ai_mode else 'Rule-Based Mode' }}
  </span>
</header>

<div class="mode-info-bar">
  {% if ai_mode %}
    &#9889; <span>Gemini AI active</span> &mdash; Deep semantic analysis using gemini-3.8-flash
  {% else %}
    &#9881; <span>Rule-Based Engine active</span> &mdash; Python AST + JS regex patterns &mdash;
    Set <code>GEMINI_API_KEY</code> env var to enable AI mode
  {% endif %}
</div>

<div class="container">

  <!-- LEFT: Editor -->
  <div class="card">
    <div class="card-title">Code / Text Input</div>
    <div class="editor-controls">
      <select id="lang-select">
        <option value="">Auto-detect</option>
        <option value="Python">Python</option>
        <option value="JavaScript">JavaScript</option>
      </select>
      <button class="example-btn" onclick="loadExample('python')">Python Example</button>
      <button class="example-btn" onclick="loadExample('js')">JS Example</button>
      <button class="example-btn" onclick="loadExample('clear')">Clear</button>
    </div>
    <textarea id="code-input" placeholder="Paste your code here for semantic analysis...&#10;&#10;Tip: Press Ctrl+Enter to analyze."></textarea>
    <button class="analyze-btn" id="analyze-btn" onclick="analyze()">
      <span class="btn-icon">&#9889;</span>
      <div class="spinner" id="spinner"></div>
      <span id="btn-label">Analyze</span>
    </button>
  </div>

  <!-- RIGHT: Results -->
  <div class="card results-panel">
    <div class="card-title">Analysis Results</div>
    <div id="results-container">
      <div class="empty-state">
        <div class="empty-icon">&#128302;</div>
        <strong>Ready to Analyze</strong>
        <p>Paste code and click <strong>Analyze</strong><br>to detect semantic errors.</p>
      </div>
    </div>
  </div>

</div>

<script>
const EXAMPLES = {
  python: `def greet(name, messages=[]):
    # BUG: mutable default argument — shared across all calls
    messages.append(f"Hello, {name}!")
    return messages
    print("This is unreachable")   # after return

def divide(a, b):
    return a / 0                   # ZeroDivisionError

x = 10
if x is 10:                        # use == not 'is'
    print("ten")

try:
    do_something()
except:                            # bare except — catches everything
    pass`,

  js: `var count = 0;               // use const/let
if (count = 5) {                  // assignment in condition, not comparison
  console.log("count is five");
}
null.toString();                  // null dereference
eval("alert('hi')");              // dangerous eval
document.body.innerHTML = userInput; // XSS risk`
};

function loadExample(type){
  const ta=document.getElementById('code-input');
  if(type==='clear'){ta.value='';return;}
  ta.value=EXAMPLES[type]||'';
}

async function analyze(){
  const code=document.getElementById('code-input').value.trim();
  const lang=document.getElementById('lang-select').value;
  if(!code){alert('Please enter some code to analyze.');return;}

  const btn=document.getElementById('analyze-btn');
  const label=document.getElementById('btn-label');
  btn.disabled=true;
  btn.classList.add('loading');
  label.textContent='Analyzing...';

  document.getElementById('results-container').innerHTML=`
    <div class="empty-state">
      <div class="empty-icon">&#8987;</div>
      <strong>Analyzing your code...</strong>
    </div>`;

  try{
    const resp=await fetch('/analyze',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({code,language:lang})
    });
    const data=await resp.json();
    if(!resp.ok) throw new Error(data.error||'Analysis failed.');
    renderResults(data);
  }catch(err){
    document.getElementById('results-container').innerHTML=
      `<div class="error-alert">&#10060; ${err.message}</div>`;
  }finally{
    btn.disabled=false;
    btn.classList.remove('loading');
    label.textContent='Analyze';
  }
}

function renderResults(d){
  const critical=d.errors.filter(e=>e.severity==='critical').length;
  const warning =d.errors.filter(e=>e.severity==='warning').length;
  const info    =d.errors.filter(e=>e.severity==='info').length;

  const errorsHTML=d.errors.length===0
    ?`<div class="no-errors">&#9989; No semantic errors detected! Code looks good.</div>`
    :d.errors.map(e=>`
      <div class="error-card ${esc(e.severity)}">
        <div class="error-header">
          <span class="severity-badge ${esc(e.severity)}">${esc(e.severity)}</span>
          <span class="error-type">${esc(e.type)}</span>
          ${e.line!=null?`<span class="error-line">Line ${e.line}</span>`:''}
        </div>
        <div class="error-desc">${esc(e.description)}</div>
      </div>`).join('');

  const sugg=d.suggestions.length===0
    ?'<p style="color:var(--muted);font-size:.85rem">No additional suggestions.</p>'
    :`<ul class="suggestions-list">${d.suggestions.map(s=>`<li>${esc(s)}</li>`).join('')}</ul>`;

  document.getElementById('results-container').innerHTML=`
    <div class="lang-tag">${esc(d.language)}</div>
    <div class="summary-box">${esc(d.summary)}</div>
    <div class="stats-row">
      <div class="stat-card stat-critical"><div class="stat-number">${critical}</div><div class="stat-label">Critical</div></div>
      <div class="stat-card stat-warning"><div class="stat-number">${warning}</div><div class="stat-label">Warnings</div></div>
      <div class="stat-card stat-info"><div class="stat-number">${info}</div><div class="stat-label">Info</div></div>
    </div>
    <div class="section-title">Detected Errors</div>
    <div class="errors-list">${errorsHTML}</div>
    <div class="section-title">Suggestions</div>
    ${sugg}`;
}

function esc(s){
  if(s==null)return'';
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

document.addEventListener('DOMContentLoaded',()=>{
  document.getElementById('code-input').addEventListener('keydown',e=>{
    if(e.ctrlKey&&e.key==='Enter') analyze();
  });
});
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    from flask import render_template_string
    return render_template_string(HTML_TEMPLATE, ai_mode=bool(gemini_client))


@app.route("/analyze", methods=["POST"])
def analyze():
    body = request.get_json(force=True)
    code = (body.get("code") or "").strip()
    language = (body.get("language") or "").strip()

    if not code:
        return jsonify({"error": "No code provided."}), 400

    # ── AI mode (Gemini) ───────────────────────────────
    if gemini_client:
        lang_hint = f" The code is written in {language}." if language else ""
        prompt = (
            "Analyze the following code for semantic errors."
            + lang_hint + "\n\n```\n" + code + "\n```"
        )
        try:
            response = gemini_client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "system_instruction": SYSTEM_INSTRUCTION,
                    "response_mime_type": "application/json",
                    "response_json_schema": ANALYSIS_SCHEMA,
                },
            )
            result = json.loads(response.text)
            return jsonify(result)
        except Exception as exc:
            # Fallback to rule-based on Gemini error
            print(f"[WARN] Gemini error, falling back to rule-based: {exc}")

    # ── Rule-based mode ───────────────────────────────
    result = rule_analyze(code, language)
    return jsonify(result.to_dict())


# ─────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5000)
