/* ======================================================================
   AURA — Client app
   Vanilla JS, no build step. Talks to the FastAPI server at /api/*.
   ====================================================================== */
(() => {
  "use strict";

  // ====================================================================
  // Config & state
  // ====================================================================

  const API = {
    health:        () => fetch("/api/health").then(r => r.json()),
    vram:          () => fetch("/api/vram").then(r => r.json()),
    convList:      () => fetch("/api/conversations").then(r => r.json()),
    convNew:       () => fetch("/api/conversations/new", { method: "POST" }).then(r => r.json()),
    convDelete:    (id) => fetch(`/api/conversations/${id}`, { method: "DELETE" }).then(r => r.json()),
    convMessages:  (id) => fetch(`/api/conversations/${id}/messages`).then(r => r.json()),
    chat:          (formData) => fetch("/api/chat", { method: "POST", body: formData }).then(r => r.json()),
    reset:         (id) => fetch("/api/reset", {
                       method: "POST",
                       headers: { "Content-Type": "application/json" },
                       body: JSON.stringify({ conv_id: id || null }),
                     }).then(r => r.json()),
    modelsList:    () => fetch("/api/models").then(r => r.json()),
    modelStatus:   (id) => fetch(`/api/models/${id}/status`).then(r => r.json()),
    modelDownload: (id) => fetch(`/api/models/${id}/download`, { method: "POST" }).then(r => r.json()),
    modelDelete:   (id) => fetch(`/api/models/${id}`, { method: "DELETE" }).then(r => r.json()),
  };

  const state = {
    convId: null,
    conversations: [],   // [{id, title, created, active, message_count}]
    messages: [],        // current conversation's messages
    attachedFile: null,  // File object (image)
    attachedPreviewUrl: null, // object URL for preview
    pending: false,      // a request is in flight
    theme: localStorage.getItem("aura-theme") || "light",
    sidebarCollapsed: window.matchMedia("(max-width: 880px)").matches ? false : (localStorage.getItem("aura-sidebar") === "collapsed"),
    view: "chat",        // "chat" | "models"
    models: [],          // cached list of models for the Models page
    modelPollHandles: {}, // tool_id -> interval id while downloading
  };

  // ====================================================================
  // Algorithm / degradation highlighting (port of chat_ui.py)
  // ====================================================================

  const ALGORITHM_NAMES = [
    "JORDER", "PReNet", "MPRNet", "Restormer", "SwinIR", "Swin2SR",
    "DehazeFormer", "DWGAN", "RetinexFormer", "CoTF", "DRBNet",
    "FBCNN", "DiffBIR", "HAT", "Real-ESRGAN", "GFPGAN", "MAIXM",
    "AdaIR", "InstructIR", "MiOIR", "AirNet", "PromptIR", "DA-CLIP", "AutoDIR",
    "CLIP", "CLIPSeg", "Grounding DINO", "SAM", "MAIR", "IAMAgent",
  ];
  const DEGRADATION_LABELS = [
    "rain streak", "rain streaks", "haze", "blur", "noise", "jpeg", "jpeg compression",
    "low light", "low-light", "low resolution", "overexposure", "shadow",
    "watermark", "flare", "raindrop", "snow", "fog",
  ];

  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /**
   * Take raw text from the server and insert HTML <span class="..."> tags
   * around known algorithms / degradations / scores / filenames. The
   * result still looks like plain text, but contains inline HTML spans
   * that marked will leave alone and DOMPurify will keep.
   */
  function applySemanticHighlight(raw) {
    if (!raw) return "";
    // We're working on escaped text so the spans we inject don't get
    // re-escaped. After escaping, we insert our own <span> tags.
    let s = escapeHtml(raw);

    // Algorithm names → <span class="alg">
    // longest first so "Grounding DINO" wins over "DINO"
    const algs = [...ALGORITHM_NAMES].sort((a, b) => b.length - a.length);
    for (const name of algs) {
      const re = new RegExp(`\\b${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "g");
      s = s.replace(re, `<span class="alg">${name}</span>`);
    }

    // Numeric quality scores (e.g. "quality 0.42", "MUSIQ 75.0")
    s = s.replace(
      /(\b(?:quality|score|MUSIQ|PSNR|SSIM|NIQE)\b[^.\n]{0,20}?)\b(\d+\.\d+|\d+)\b/gi,
      (m, pre, num) => `${pre}<span class="num">${num}</span>`,
    );

    // Delta: Δ +0.123 or delta -0.04
    s = s.replace(
      /(Δ|delta)\s*([+\-]?\d+\.\d+)/gi,
      (m, sym, n) => {
        const cls = n.startsWith("-") ? "delta-neg" : "delta-pos";
        return `${sym} <span class="${cls}">${n}</span>`;
      },
    );

    // Degradations → <span class="deg">
    const degs = DEGRADATION_LABELS.map(d => d.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    s = s.replace(
      new RegExp(`\\b(${degs})\\b`, "gi"),
      `<span class="deg">$1</span>`,
    );

    // Filenames → <span class="fname">
    s = s.replace(
      /\b([\w\-_.]+\.(?:png|jpg|jpeg|webp))\b/gi,
      `<span class="fname">$1</span>`,
    );

    return s;
  }

  // ====================================================================
  // Markdown rendering + sanitization
  // ====================================================================

  function renderMarkdown(text) {
    if (!text) return "";
    const highlighted = applySemanticHighlight(text);
    let html;
    try {
      html = window.marked
        ? window.marked.parse(highlighted)
        : highlighted.replace(/\n/g, "<br>");
    } catch (e) {
      html = highlighted.replace(/\n/g, "<br>");
    }
    if (window.DOMPurify) {
      return window.DOMPurify.sanitize(html, {
        ADD_ATTR: ["class", "target"],
        ADD_TAGS: ["span"],
      });
    }
    return html;
  }

  function addCopyButtons(rootEl) {
    rootEl.querySelectorAll("pre > code").forEach((code) => {
      const pre = code.parentElement;
      if (pre.parentElement.classList.contains("code-block-wrap")) return;
      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(pre);

      const btn = document.createElement("button");
      btn.className = "code-copy-btn";
      btn.type = "button";
      btn.textContent = "Copy";
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(code.innerText);
          btn.textContent = "Copied";
          btn.classList.add("copied");
          setTimeout(() => {
            btn.textContent = "Copy";
            btn.classList.remove("copied");
          }, 1500);
        } catch (e) {
          btn.textContent = "Failed";
        }
      });
      wrap.appendChild(btn);
    });
  }

  // ====================================================================
  // Avatars (mirrors chat_ui.py SVGs, themed via CSS variables)
  // ====================================================================

  const AURA_AVATAR = `
    <svg viewBox="0 0 100 100" class="avatar-svg" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="0" y="0" width="100" height="100" rx="22" fill="var(--ink)"/>
      <circle cx="38" cy="50" r="22" fill="none" stroke="var(--surface)" stroke-width="3"/>
      <circle cx="62" cy="50" r="22" fill="none" stroke="var(--accent)" stroke-width="3"/>
      <circle cx="50" cy="50" r="6" fill="var(--accent)"/>
      <circle cx="50" cy="50" r="3" fill="var(--surface)"/>
    </svg>`;
  const USER_AVATAR = `
    <svg viewBox="0 0 100 100" class="avatar-svg" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="0" y="0" width="100" height="100" rx="22" fill="var(--surface-3)" stroke="var(--ink)" stroke-width="1.5"/>
      <text x="50" y="66" font-family="ui-monospace, Menlo, monospace" font-size="44" font-weight="500" fill="var(--ink)" text-anchor="middle">U</text>
    </svg>`;

  // ====================================================================
  // DOM helpers
  // ====================================================================

  const $  = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") node.className = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (v === false || v == null) continue;
      else if (v === true) node.setAttribute(k, "");
      else node.setAttribute(k, v);
    }
    for (const c of children) {
      if (c == null) continue;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return node;
  }

  function toast(msg, kind = "") {
    const wrap = $("#toasts");
    const t = el("div", { class: "toast" + (kind ? " " + kind : "") }, msg);
    wrap.appendChild(t);
    setTimeout(() => t.remove(), 3200);
  }

  // ====================================================================
  // Welcome screen
  // ====================================================================

  const SUGGESTED_PROMPTS = [
    { title: "Restore this photo",     sub: "Bring a degraded image back to high quality", text: "Restore this image to high quality" },
    { title: "Remove noise & grain",   sub: "Clean up sensor noise and JPEG artifacts",     text: "Remove noise and grain from this image" },
    { title: "What's wrong with it?",  sub: "Have AURA analyze degradations",              text: "What issues do you see in this image?" },
    { title: "Enhance just the face",  sub: "Regional refinement with text-driven mask",   text: "Enhance just the face" },
  ];

  function buildWelcome() {
    const root = el("div", { class: "welcome" },
      el("div", { class: "welcome-eyebrow" }, "AURA · Multi-agent image restoration"),
      el("h1", { html: `Restore images<br>through <em>conversational</em> intelligence.` }),
      el("p", { class: "welcome-sub" },
        "Three-stage restoration framework · CLIP perception · 19 expert tools · regional refinement with text-driven masks. Upload an image to start."),
      el("div", { class: "welcome-tags" },
        tagPill("MAIR · IJCV 2026"),
        tagPill("IAMAGENT · IEEE TIP 2026"),
        tagPill("RTX 4060 · 8GB"),
        tagPill("19 expert tools"),
      ),
    );

    const grid = el("div", { class: "welcome-prompts" });
    for (const p of SUGGESTED_PROMPTS) {
      const card = el("button", {
        class: "welcome-prompt",
        type: "button",
        onclick: () => {
          $("#user-input").value = p.text;
          autosizeInput();
          $("#user-input").focus();
        },
      },
        el("div", { class: "welcome-prompt-title" }, p.title),
        el("div", { class: "welcome-prompt-sub" }, p.sub),
      );
      grid.appendChild(card);
    }
    root.appendChild(grid);
    return root;
  }

  function tagPill(text) {
    return el("span", { class: "welcome-tag" }, text);
  }

  // ====================================================================
  // Before/After slider (Phase C)
  // ====================================================================

  /**
   * A draggable split-view slider. Renders the "after" image with the
   * "before" image clipped to the left of the divider.
   *
   * Args:
   *   beforeUrl / afterUrl: image data URLs
   *   beforeLabel / afterLabel: small caption shown on each side
   *   initialPct: starting divider position (0-100, default 50)
   */
  class BeforeAfterSlider {
    constructor({ beforeUrl, afterUrl, beforeLabel = "Before", afterLabel = "After", initialPct = 50 }) {
      this.beforeUrl = beforeUrl;
      this.afterUrl = afterUrl;
      this.beforeLabel = beforeLabel;
      this.afterLabel = afterLabel;
      this.pct = Math.max(0, Math.min(100, initialPct));
      this.root = el("div", { class: "ba-slider", tabindex: "0" });
      this._build();
      this._wire();
    }
    _build() {
      this.root.innerHTML = `
        <div class="ba-stage">
          <img class="ba-img ba-img-after" src="${this.afterUrl}" alt="${this.afterLabel}" draggable="false" />
          <div class="ba-before-clip">
            <img class="ba-img ba-img-before" src="${this.beforeUrl}" alt="${this.beforeLabel}" draggable="false" />
          </div>
          <div class="ba-divider"><span class="ba-handle"></span></div>
          <span class="ba-tag ba-tag-before">${escapeHtml(this.beforeLabel)}</span>
          <span class="ba-tag ba-tag-after">${escapeHtml(this.afterLabel)}</span>
        </div>
        <div class="ba-controls">
          <button class="ba-btn" data-action="reset" title="Center divider (50%)">50/50</button>
          <button class="ba-btn" data-action="all-before" title="Show only the original">◀ Original</button>
          <button class="ba-btn" data-action="all-after" title="Show only the restored">Restored ▶</button>
          <span class="ba-pct">${this.pct.toFixed(0)}%</span>
        </div>
      `;
      this._stage = this.root.querySelector(".ba-stage");
      this._clip = this.root.querySelector(".ba-before-clip");
      this._handle = this.root.querySelector(".ba-divider");
      this._pctLabel = this.root.querySelector(".ba-pct");
      this._applyClip();
    }
    _wire() {
      // Drag (mouse)
      const onMove = (e) => {
        const rect = this._stage.getBoundingClientRect();
        const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
        this.setPct((x / rect.width) * 100);
      };
      let dragging = false;
      const start = (e) => {
        dragging = true;
        e.preventDefault();
        onMove(e);
      };
      const stop = () => { dragging = false; };
      this._handle.addEventListener("mousedown", start);
      this._handle.addEventListener("touchstart", start, { passive: false });
      window.addEventListener("mousemove", (e) => dragging && onMove(e));
      window.addEventListener("touchmove", (e) => dragging && onMove(e), { passive: false });
      window.addEventListener("mouseup", stop);
      window.addEventListener("touchend", stop);

      // Click anywhere on the stage to jump the divider there
      this._stage.addEventListener("click", (e) => {
        if (e.target.closest(".ba-handle, .ba-btn")) return;
        onMove(e);
      });

      // Buttons
      this.root.querySelectorAll(".ba-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const a = btn.dataset.action;
          if (a === "reset") this.setPct(50);
          else if (a === "all-before") this.setPct(0);
          else if (a === "all-after") this.setPct(100);
        });
      });

      // Keyboard: arrows / home / end
      this.root.addEventListener("keydown", (e) => {
        const step = e.shiftKey ? 10 : 2;
        if (e.key === "ArrowLeft")  { this.setPct(this.pct - step); e.preventDefault(); }
        if (e.key === "ArrowRight") { this.setPct(this.pct + step); e.preventDefault(); }
        if (e.key === "Home")       { this.setPct(0);  e.preventDefault(); }
        if (e.key === "End")        { this.setPct(100); e.preventDefault(); }
      });
    }
    setPct(p) {
      this.pct = Math.max(0, Math.min(100, p));
      this._applyClip();
      this._pctLabel.textContent = this.pct.toFixed(0) + "%";
    }
    _applyClip() {
      this._clip.style.clipPath = `inset(0 ${100 - this.pct}% 0 0)`;
      this._handle.style.left = this.pct + "%";
    }
  }

  // ====================================================================
  // Message rendering
  // ====================================================================

  // ====================================================================
  // Trace card (Track 1: reflection/rollback trace)
  // ====================================================================

  /**
   * Build a "Reflection" card showing the per-degradation candidate trials
   * and any rollbacks that fired. Returned by the v2 pipeline under
   * msg.meta.trace; v1 messages have no meta and don't get a card.
   */
  function buildTraceCard(meta) {
    const trace = meta && meta.trace;
    if (!trace) return null;

    const root = el("div", { class: "trace-card" });

    // ---- Header row: pipeline + counters ----
    const counters = [];
    if (trace.candidates_tried)
      counters.push(`${trace.candidates_tried} candidate${trace.candidates_tried === 1 ? "" : "s"} tried`);
    if (trace.rolled_back_count)
      counters.push(`${trace.rolled_back_count} rolled back`);
    if (meta.repair_attempts)
      counters.push(`plan repaired × ${meta.repair_attempts} (${meta.repair_succeeded ? "ok" : "partial"})`);

    const header = el("div", { class: "trace-header" },
      el("span", { class: "trace-pill" }, (meta.pipeline || "v2").replace("v2_", "v2 · ")),
      el("span", { class: "trace-counters" }, counters.join("  ·  ") || "no degradations needed"),
      el("div", { class: "trace-scores" },
        el("span", { class: "trace-score" },
          el("span", { class: "k" }, "before"),
          el("span", { class: "v" }, (trace.initial_score ?? 0).toFixed(3)),
        ),
        el("span", { class: "trace-arrow" }, "→"),
        el("span", { class: "trace-score trace-score-final" },
          el("span", { class: "k" }, "after"),
          el("span", { class: "v" }, (trace.final_score ?? 0).toFixed(3)),
        ),
        el("span", { class: "trace-delta", "data-sign": (trace.improvement ?? 0) >= 0 ? "pos" : "neg" },
          ((trace.improvement ?? 0) >= 0 ? "Δ +" : "Δ ") + (trace.improvement ?? 0).toFixed(3)),
      ),
    );
    root.appendChild(header);

    // ---- Per-stage, per-degradation rows ----
    const stages = (trace.stages || []).filter(s => !s.skipped);
    if (stages.length) {
      const list = el("div", { class: "trace-stages" });
      for (const s of stages) {
        const stageRow = el("div", { class: "trace-stage" });
        stageRow.appendChild(
          el("div", { class: "trace-stage-title" },
            el("span", { class: "trace-stage-name" }, s.stage.replace("stage", "Stage ").replace("_", " ")),
            el("span", { class: "trace-stage-delta", "data-sign": s.delta >= 0 ? "pos" : "neg" },
              (s.delta >= 0 ? "+" : "") + s.delta.toFixed(3)),
            el("span", { class: "trace-stage-elapsed" }, s.elapsed_s.toFixed(1) + "s"),
          ),
        );
        for (const d of s.degradations) {
          stageRow.appendChild(buildTraceDeg(d));
        }
        list.appendChild(stageRow);
      }
      root.appendChild(list);
    } else {
      root.appendChild(el("div", { class: "trace-empty" },
        "Heuristic plan had no degradations to apply."));
    }

    // ---- Optional repair log (collapsed by default) ----
    if (meta.repair_log && meta.repair_log.length) {
      const det = el("details", { class: "trace-repair" },
        el("summary", {}, `Plan repair log (${meta.repair_log.length})`),
      );
      for (const line of meta.repair_log) {
        det.appendChild(el("div", { class: "trace-repair-line" }, line));
      }
      root.appendChild(det);
    }

    return root;
  }

  function buildTraceDeg(d) {
    const row = el("div", { class: "trace-deg" });
    row.appendChild(
      el("div", { class: "trace-deg-head" },
        el("span", { class: "trace-deg-type" }, d.deg_type),
        el("span", { class: "trace-deg-subtask" }, d.subtask),
        d.rolled_back
          ? el("span", { class: "trace-badge trace-badge-rollback" }, "rolled back")
          : el("span", { class: "trace-badge trace-badge-ok" },
              `kept ${d.winner_tool}`),
      ),
    );
    const attempts = el("div", { class: "trace-attempts" });
    // Sort attempts: kept one first, then by score desc
    const sorted = [...(d.attempts || [])].sort((a, b) => {
      if (a.kept && !b.kept) return -1;
      if (!a.kept && b.kept) return 1;
      return (b.score ?? -1) - (a.score ?? -1);
    });
    for (const a of sorted) {
      const cls = ["trace-attempt"];
      if (a.kept) cls.push("is-kept");
      if (a.error) cls.push("is-error");
      const att = el("div", { class: cls.join(" ") },
        el("span", { class: "trace-attempt-tool" }, a.tool),
        el("span", { class: "trace-attempt-score",
                     "data-sign": (a.score ?? 0) >= (d.winner_score ?? 0) - 0.001 ? "pos" : "neg" },
          a.error ? "err" : (a.score ?? 0).toFixed(3)),
        el("span", { class: "trace-attempt-time" }, (a.elapsed_s ?? 0).toFixed(2) + "s"),
        a.error ? el("span", { class: "trace-attempt-err" }, a.error) : null,
      );
      attempts.appendChild(att);
    }
    row.appendChild(attempts);
    return row;
  }

  function buildMessage(msg, idx) {
    const isUser = msg.side === "user";
    const wrap = el("article", { class: "msg " + (isUser ? "msg-user" : "msg-aura") });

    // Avatar column
    const avatar = el("aside", { class: "msg-avatar" });
    avatar.innerHTML = isUser ? USER_AVATAR : AURA_AVATAR;
    avatar.appendChild(el("div", { class: "avatar-idx" }, String(idx + 1).padStart(3, "0")));

    // Body column
    const body = el("div", { class: "msg-body" });
    body.appendChild(
      el("div", { class: "msg-meta" },
        el("span", { class: "name" }, isUser ? "You" : "AURA"),
        el("span", { class: "role" }, isUser ? "User" : "Restoration Agent"),
      ),
    );

    const content = el("div", { class: "msg-content", html: renderMarkdown(msg.text || "") });
    body.appendChild(content);

    // Sending indicator: small pulsing dot with the filename being uploaded
    if (msg._sending && msg.image_label) {
      content.appendChild(
        el("div", { class: "sending-badge" },
          "↑ uploading " + msg.image_label),
      );
    }

    if (msg.image) {
      // For aura messages with a restored image, render the BeforeAfterSlider
      // if there's a prior user-uploaded image to compare against.
      if (!isUser && msg._beforeUrl) {
        const slider = new BeforeAfterSlider({
          beforeUrl: msg._beforeUrl,
          afterUrl: msg.image,
          beforeLabel: msg._beforeLabel || "Original",
          afterLabel: msg.image_label || "Restored",
        });
        body.appendChild(el("div", { class: "msg-image msg-image-compare" }, slider.root));
        // Also keep a "view full" link that opens the after image
        content.appendChild(el("button", {
          class: "msg-img-open",
          type: "button",
          onclick: () => openLightbox(msg.image),
        }, "↗ view full restored"));
      } else {
        const imgWrap = el("div", { class: "msg-image" });
        const img = el("img", { src: msg.image, alt: msg.image_label || "image", loading: "lazy" });
        img.addEventListener("click", () => openLightbox(msg.image));
        imgWrap.appendChild(img);
        if (msg.image_label) {
          imgWrap.appendChild(el("div", { class: "img-label" }, msg.image_label));
        }
        body.appendChild(imgWrap);
      }
    }

    // v2 trace card (Track 1: reflection/rollback/candidate trials)
    if (!isUser && msg.meta && msg.meta.trace) {
      const card = buildTraceCard(msg.meta);
      if (card) body.appendChild(card);
    }

    if (isUser) {
      wrap.appendChild(body);
      wrap.appendChild(avatar);
    } else {
      wrap.appendChild(avatar);
      wrap.appendChild(body);
    }
    return wrap;
  }

  function buildThinkingBubble() {
    const wrap = el("article", { class: "msg msg-aura msg-thinking" });
    const avatar = el("aside", { class: "msg-avatar" });
    avatar.innerHTML = AURA_AVATAR;
    const body = el("div", { class: "msg-body" });
    body.appendChild(el("div", { class: "msg-meta" },
      el("span", { class: "name" }, "AURA"),
      el("span", { class: "role" }, "Restoration Agent"),
    ));
    body.appendChild(
      el("div", { class: "msg-content" },
        el("div", { class: "thinking-dots" },
          el("span"), el("span"), el("span"),
        ),
        el("span", {}, "Thinking"),
      ),
    );
    wrap.appendChild(avatar);
    wrap.appendChild(body);
    return wrap;
  }

  // ====================================================================
  // Render the messages area
  // ====================================================================

  /**
   * For each aura message with an image, find the most recent preceding
   * user message with an image and attach it as `_beforeUrl` / `_beforeLabel`
   * so the BeforeAfterSlider can render. We mutate the messages array; it's
   * re-rendered after every change anyway.
   */
  function annotateBeforeUrls(messages) {
    let lastUserImg = null;  // {url, label}
    for (const m of messages) {
      if (m.side === "user" && m.image) {
        lastUserImg = { url: m.image, label: m.image_label || "Original" };
      } else if (m.side === "aura" && m.image) {
        if (lastUserImg) {
          m._beforeUrl = lastUserImg.url;
          m._beforeLabel = lastUserImg.label;
        }
        // A restored image becomes the new "before" for subsequent
        // regional refinements etc.
        lastUserImg = { url: m.image, label: m.image_label || "Restored" };
      }
    }
  }

  function renderMessages() {
    const root = $("#messages");
    root.innerHTML = "";
    const inner = el("div", { class: "messages-inner" });
    root.appendChild(inner);

    if (!state.messages.length) {
      inner.appendChild(buildWelcome());
      return;
    }
    annotateBeforeUrls(state.messages);
    state.messages.forEach((m, i) => {
      inner.appendChild(buildMessage(m, i));
    });
    addCopyButtons(inner);
    // Scroll to bottom
    requestAnimationFrame(() => {
      root.scrollTop = root.scrollHeight;
    });
  }

  function appendMessage(msg) {
    const root = $("#messages");
    let inner = root.querySelector(".messages-inner");
    if (!inner) {
      root.innerHTML = "";
      inner = el("div", { class: "messages-inner" });
      root.appendChild(inner);
    }
    // Remove welcome if present
    inner.querySelectorAll(".welcome").forEach(n => n.remove());
    // Re-annotate so the new message gets its before-image if any
    annotateBeforeUrls(state.messages);
    inner.appendChild(buildMessage(msg, state.messages.length - 1));
    addCopyButtons(inner);
    requestAnimationFrame(() => {
      root.scrollTop = root.scrollHeight;
    });
  }

  function setThinking(on) {
    const root = $("#messages");
    let inner = root.querySelector(".messages-inner");
    if (!inner) {
      if (!on) return;
      root.innerHTML = "";
      inner = el("div", { class: "messages-inner" });
      root.appendChild(inner);
    }
    const existing = inner.querySelector(".msg-thinking");
    if (on) {
      if (existing) return;
      inner.appendChild(buildThinkingBubble());
      requestAnimationFrame(() => { root.scrollTop = root.scrollHeight; });
    } else {
      if (existing) existing.remove();
    }
  }

  // ====================================================================
  // Sidebar: conversation list
  // ====================================================================

  function renderConvList() {
    const root = $("#conv-list");
    root.innerHTML = "";
    if (!state.conversations.length) {
      root.appendChild(el("div", { class: "conv-empty" }, "No conversations yet."));
      return;
    }
    for (const c of state.conversations) {
      const item = el("div", {
        class: "conv-item" + (c.active ? " active" : ""),
        onclick: (e) => {
          if (e.target.closest(".conv-item-delete")) return;
          if (c.active) return;
          switchConversation(c.id);
        },
      },
        el("span", { class: "conv-item-meta" }, String(c.message_count).padStart(2, "0")),
        el("span", { class: "conv-item-title" }, c.title || "New conversation"),
        el("button", {
          class: "conv-item-delete",
          title: "Delete",
          "aria-label": "Delete conversation",
          onclick: (e) => { e.stopPropagation(); deleteConversation(c.id); },
        }, "×"),
      );
      root.appendChild(item);
    }
  }

  // ====================================================================
  // Status / system
  // ====================================================================

  function setState(stateName) {
    const dot = $("#status-dot");
    const topDot = $("#topbar-dot");
    const label = $("#state-label");
    const topLabel = $("#topbar-state");
    if (dot)   { dot.dataset.state = stateName; }
    if (topDot){ topDot.dataset.state = stateName; }
    if (label) { label.textContent = stateName; }
    if (topLabel) { topLabel.textContent = stateName; }
    const strip = $("#status-strip");
    if (strip) strip.dataset.state = stateName;
  }

  function setVram(vram) {
    const line = $("#vram-line");
    const top = $("#topbar-vram");
    if (!vram) return;
    const used = (vram.allocated_gb || 0).toFixed(1);
    const total = (vram.total_gb || 0).toFixed(1);
    if (line) line.textContent = `GPU ${used}/${total}GB`;
    if (top)  top.textContent  = `${used}/${total}GB`;
  }

  function setCloud(cloud, model) {
    const elTop = $("#topbar-cloud");
    if (elTop) elTop.textContent = cloud ? (model || "CLOUD") : "LOCAL";
  }

  // ====================================================================
  // API calls
  // ====================================================================

  async function refreshHealth() {
    try {
      const h = await API.health();
      setVram(h.vram);
      setCloud(h.cloud, h.model);
    } catch (e) {
      // server may be down — show error
      const line = $("#vram-line");
      if (line) line.textContent = "server offline";
    }
  }

  async function refreshConvList() {
    try {
      const data = await API.convList();
      state.conversations = data.list;
      if (!state.convId && data.active) state.convId = data.active;
      renderConvList();
    } catch (e) {
      console.error("convList failed", e);
    }
  }

  async function switchConversation(id) {
    if (state.pending) return;
    state.convId = id;
    try {
      const data = await API.convMessages(id);
      state.messages = data.messages || [];
      renderMessages();
      renderConvList();
    } catch (e) {
      toast("Failed to load conversation", "error");
    }
  }

  async function newConversation() {
    if (state.pending) return;
    try {
      const data = await API.convNew();
      state.convId = data.conv_id;
      state.messages = [];
      state.conversations = data.list;
      renderConvList();
      renderMessages();
      $("#user-input").focus();
    } catch (e) {
      toast("Failed to create conversation", "error");
    }
  }

  async function deleteConversation(id) {
    if (!confirm("Delete this conversation?")) return;
    try {
      const data = await API.convDelete(id);
      state.conversations = data.list;
      if (state.convId === id) {
        // switched to a new one
        const newActive = data.list.find(c => c.active);
        if (newActive) {
          state.convId = newActive.id;
          await switchConversation(newActive.id);
        } else {
          state.messages = [];
          renderMessages();
        }
      } else {
        renderConvList();
      }
    } catch (e) {
      toast("Delete failed", "error");
    }
  }

  async function resetCurrent() {
    if (state.pending) return;
    try {
      const data = await API.reset(state.convId);
      state.messages = data.messages || [];
      renderMessages();
      toast("Conversation reset", "ok");
    } catch (e) {
      toast("Reset failed", "error");
    }
  }

  /**
   * Send a chat message. Uses SSE streaming when the active conversation
   * is v2 (Track 1) — this lets us render live progress events from the
   * reflective engine instead of a static "thinking" spinner.
   * Falls back to the plain /api/chat if SSE fails or the conversation
   * is v1.
   */
  async function sendMessage() {
    if (state.pending) return;
    const text = $("#user-input").value.trim();
    const attachedFile = state.attachedFile;
    if (!text && !attachedFile) return;

    state.pending = true;
    setSendEnabled(false);
    setState("THINKING");
    setThinking(true);

    // Optimistic user-message placeholder
    if (text) {
      const optimisticUser = {
        side: "user",
        text: text,
        image: null,
        image_label: attachedFile ? attachedFile.name : null,
        _sending: true,
      };
      state.messages.push(optimisticUser);
      appendMessage(optimisticUser);
    }
    clearInput();

    const form = new FormData();
    form.append("text", text);
    if (state.convId) form.append("conv_id", state.convId);
    if (attachedFile) form.append("image", attachedFile);

    // Decide: streaming or non-streaming? We use streaming when we have
    // an active v2 conversation (so progress events come through), AND
    // the browser supports fetch streaming (all modern browsers do).
    const useStream = !!(window.fetch && window.ReadableStream);
    if (useStream) {
      try {
        await sendMessageStream(form);
        return;
      } catch (e) {
        console.warn("SSE failed, falling back to /api/chat", e);
        // fall through to non-streaming path
      }
    }

    // Non-streaming fallback
    try {
      const data = await API.chat(form);
      setThinking(false);
      state.messages = data.messages;
      if (data.conv_id) state.convId = data.conv_id;
      renderMessages();
      setState(data.state || "READY");
      setVram(data.vram);
      refreshConvList();
    } catch (e) {
      setThinking(false);
      setState("ERROR");
      if (state.messages.length && state.messages[state.messages.length - 1]._sending) {
        state.messages.pop();
      }
      renderMessages();
      toast("Request failed: " + e.message, "error");
    } finally {
      state.pending = false;
      setSendEnabled(true);
      $("#user-input").focus();
    }
  }

  /**
   * Streaming variant. POSTs to /api/chat/stream, reads chunks, parses
   * SSE events, and updates the UI as events arrive.
   *
   * Event flow from the server:
   *   start, progress (with phase), tool_try, stage_done, message, done
   */
  async function sendMessageStream(form) {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      body: form,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    if (!resp.body || !resp.body.getReader) {
      throw new Error("ReadableStream not supported");
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let progressLog = [];   // shown in the thinking bubble
    let pendingMessages = []; // new messages collected during the stream

    const updateProgress = () => {
      const bubble = $(".msg-thinking");
      if (!bubble) return;
      const content = bubble.querySelector(".msg-content");
      if (!content) return;
      let log = content.querySelector(".progress-log");
      if (!log) {
        log = el("div", { class: "progress-log" });
        content.appendChild(log);
      }
      // Cap the visible log to the last 6 lines to keep the bubble small
      const tail = progressLog.slice(-6);
      log.innerHTML = tail.map(p => `<div class="progress-line">${escapeHtml(p)}</div>`).join("");
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by \n\n
      let sep;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const raw = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        if (!raw.trim() || raw.trim().startsWith(":")) continue;
        for (const line of raw.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          let ev;
          try { ev = JSON.parse(line.slice(6)); } catch { continue; }
          // Replace the optimistic user msg with the real one once we
          // see a `message` event from the server (image populated then).
          if (ev.event === "message") {
            // Drop the optimistic placeholder
            if (state.messages.length && state.messages[state.messages.length - 1]._sending) {
              state.messages.pop();
            }
            pendingMessages.push(ev.message);
            state.messages.push(ev.message);
            renderMessages();
            // Re-engage the thinking bubble
            setThinking(true);
            progressLog = [];  // reset since the bubble was re-rendered
            updateProgress();
          } else if (ev.event === "progress" || ev.event === "tool_try"
                     || ev.event === "stage_done" || ev.event === "stage_skip"
                     || ev.event === "stage_start" || ev.event === "start") {
            // Pretty-print the progress line
            const phase = ev.phase || ev.event;
            if (phase === "start" || phase === "done") continue; // noise
            let line;
            if (phase === "tool_try") {
              line = `↳ trying ${ev.tool}…`;
            } else if (phase === "stage_done") {
              line = `✓ ${ev.stage} (Δ ${(ev.delta ?? 0).toFixed(3)}, ${(ev.elapsed_s ?? 0).toFixed(1)}s)`;
            } else if (phase === "stage_skip") {
              line = `↷ skipping ${ev.stage}`;
            } else {
              line = `· ${phase}`;
            }
            progressLog.push(line);
            updateProgress();
          } else if (ev.event === "done") {
            setThinking(false);
            // ev.payload has the full conv state
            if (ev.payload) {
              state.messages = ev.payload.messages || state.messages;
              if (ev.payload.conv_id) state.convId = ev.payload.conv_id;
              setState(ev.payload.state || "DONE");
              setVram(ev.payload.vram);
            }
            renderMessages();
            refreshConvList();
          } else if (ev.event === "error") {
            throw new Error(ev.message || "server error");
          }
        }
      }
    }

    setThinking(false);
    setState("DONE");
    state.pending = false;
    setSendEnabled(true);
    $("#user-input").focus();
  }

  // ====================================================================
  // Input handling
  // ====================================================================

  function autosizeInput() {
    const ta = $("#user-input");
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 200) + "px";
  }

  function setSendEnabled(enabled) {
    const btn = $("#send-btn");
    if (enabled) {
      btn.disabled = false;
    } else {
      btn.disabled = true;
    }
    // Enable when there's content or an attachment
    const hasText = $("#user-input").value.trim().length > 0;
    const hasImage = state.attachedFile != null;
    btn.disabled = state.pending || (!hasText && !hasImage);
  }

  function clearInput() {
    $("#user-input").value = "";
    autosizeInput();
    clearAttachment();
    setSendEnabled(false);
  }

  function clearAttachment() {
    if (state.attachedPreviewUrl) URL.revokeObjectURL(state.attachedPreviewUrl);
    state.attachedFile = null;
    state.attachedPreviewUrl = null;
    $("#attachment-preview").hidden = true;
    $("#attachment-img").src = "";
    setSendEnabled(false);
  }

  function setAttachment(file) {
    if (!file || !file.type.startsWith("image/")) {
      toast("Please attach an image file", "error");
      return;
    }
    if (state.attachedPreviewUrl) URL.revokeObjectURL(state.attachedPreviewUrl);
    state.attachedFile = file;
    state.attachedPreviewUrl = URL.createObjectURL(file);
    $("#attachment-img").src = state.attachedPreviewUrl;
    $("#attachment-preview").hidden = false;
    setSendEnabled(true);
  }

  // ====================================================================
  // Drag & drop, paste
  // ====================================================================

  function setupDragDrop() {
    let dragDepth = 0;
    window.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth++;
      document.body.classList.add("drop-active");
    });
    window.addEventListener("dragover", (e) => { e.preventDefault(); });
    window.addEventListener("dragleave", (e) => {
      e.preventDefault();
      dragDepth--;
      if (dragDepth <= 0) {
        dragDepth = 0;
        document.body.classList.remove("drop-active");
      }
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      document.body.classList.remove("drop-active");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) setAttachment(file);
    });
  }

  function setupPaste() {
    document.addEventListener("paste", (e) => {
      // ignore paste inside the textarea (let it paste text)
      if (document.activeElement === $("#user-input")) return;
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const it of items) {
        if (it.type && it.type.startsWith("image/")) {
          const file = it.getAsFile();
          if (file) {
            e.preventDefault();
            setAttachment(file);
            return;
          }
        }
      }
    });
  }

  // ====================================================================
  // Lightbox
  // ====================================================================

  function openLightbox(src) {
    let lb = document.querySelector(".lightbox");
    if (!lb) {
      lb = el("div", { class: "lightbox", onclick: () => lb.classList.remove("open") });
      lb.appendChild(el("img", { alt: "zoomed" }));
      document.body.appendChild(lb);
    }
    lb.querySelector("img").src = src;
    lb.classList.add("open");
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") document.querySelector(".lightbox")?.classList.remove("open");
  });

  // ====================================================================
  // Theme
  // ====================================================================

  function applyTheme(theme) {
    state.theme = theme;
    document.body.dataset.theme = theme;
    localStorage.setItem("aura-theme", theme);
    const label = document.querySelector("#theme-toggle .action-label");
    if (label) label.textContent = theme === "dark" ? "Dark" : "Light";
    // Toggle highlight.js theme
    const light = document.getElementById("hl-light");
    const dark = document.getElementById("hl-dark");
    if (light) light.disabled = (theme === "dark");
    if (dark)  dark.disabled  = (theme !== "dark");
  }
  function toggleTheme() { applyTheme(state.theme === "dark" ? "light" : "dark"); }

  // ====================================================================
  // Sidebar
  // ====================================================================

  function applySidebarCollapsed(collapsed) {
    state.sidebarCollapsed = collapsed;
    document.body.classList.toggle("sidebar-collapsed", collapsed);
    localStorage.setItem("aura-sidebar", collapsed ? "collapsed" : "open");
  }
  function toggleSidebar() {
    if (window.matchMedia("(max-width: 880px)").matches) {
      document.body.classList.toggle("sidebar-open");
    } else {
      applySidebarCollapsed(!state.sidebarCollapsed);
    }
  }

  // ====================================================================
  // View switching (Chat ↔ Models)
  // ====================================================================

  function switchView(view) {
    state.view = view;
    if (view === "models") {
      $("#messages").hidden = true;
      $("#input-area").hidden = true;
      $("#models-page").hidden = false;
      $("#models-nav-btn").classList.add("active");
      refreshModelsPage();
    } else {
      $("#messages").hidden = false;
      $("#input-area").hidden = false;
      $("#models-page").hidden = true;
      $("#models-nav-btn").classList.remove("active");
    }
  }

  async function refreshModelsPage() {
    try {
      const data = await API.modelsList();
      state.models = data.models || [];
      renderModelsSummary(data);
      renderModelsGrid();
      // If any model is mid-download, start polling
      for (const m of state.models) {
        if (m.state === "downloading" || m.state === "queued") {
          startModelPolling(m.tool_id);
        }
      }
    } catch (e) {
      console.error("refreshModelsPage failed", e);
      toast("Failed to load models: " + e.message, "err");
    }
  }

  function renderModelsSummary(data) {
    const grid = $("#models-summary");
    grid.innerHTML = "";
    const total = data.models.length;
    const byState = {};
    for (const m of data.models) {
      byState[m.state] = (byState[m.state] || 0) + 1;
    }
    const downloadable = data.models.filter(m => m.status_hint !== "classical_only").length;
    const ready = data.models.filter(m => m.state === "ready").length;
    const classical = data.models.filter(m => m.status_hint === "classical_only").length;

    const cards = [
      { label: "Tools", value: total, sub: `${downloadable} AI · ${classical} classical` },
      { label: "Ready", value: ready, sub: "available right now" },
      { label: "Cache", value: `${(data.total_cache_mb / 1024).toFixed(1)}GB`, sub: "downloaded on disk" },
      { label: "Classical-only", value: classical, sub: "no download needed" },
    ];
    for (const c of cards) {
      grid.appendChild(
        el("div", { class: "summary-card" },
          el("div", { class: "summary-card-label" }, c.label),
          el("div", { class: "summary-card-value" }, String(c.value)),
          el("div", { class: "summary-card-sub" }, c.sub),
        )
      );
    }
  }

  function renderModelsGrid() {
    const grid = $("#models-grid");
    grid.innerHTML = "";
    // Sort: classical-only first, then by status (ready > not_downloaded > downloading)
    const order = { "ready": 0, "queued": 1, "downloading": 2, "not_downloaded": 3, "error": 4 };
    const sorted = [...state.models].sort((a, b) => {
      if (a.status_hint === "classical_only" && b.status_hint !== "classical_only") return -1;
      if (b.status_hint === "classical_only" && a.status_hint !== "classical_only") return 1;
      return (order[a.state] ?? 9) - (order[b.state] ?? 9);
    });
    for (const m of sorted) grid.appendChild(buildModelCard(m));
  }

  function buildModelCard(m) {
    const isClassical = m.status_hint === "classical_only";
    const card = el("div", {
      class: "model-card" + (isClassical ? " classical-only" : "") +
             (m.state === "downloading" ? " downloading" : ""),
      "data-tool-id": m.tool_id,
    });
    // Title + paper + status badge
    const statusBadge = el("div", { class: "model-card-status status-" + m.state },
      el("span", { class: "dot" }),
      statusLabel(m.state),
    );
    const titleCol = el("div", null,
      el("div", { class: "model-card-title" }, m.tool_id.replace(/_/g, " ")),
      m.paper ? el("div", { class: "model-card-paper" }, m.paper) : null,
    );
    card.appendChild(
      el("div", { class: "model-card-header" }, titleCol, statusBadge)
    );

    // Description
    if (m.description) {
      card.appendChild(el("div", { class: "model-card-desc" }, m.description));
    }

    // Meta row
    const meta = el("div", { class: "model-card-meta" });
    if (m.classical_algo) {
      meta.appendChild(metaSpan("algo", m.classical_algo));
    }
    if (m.hf_model_id) {
      meta.appendChild(metaSpan("hf", m.hf_model_id));
    }
    if (m.vram_allocation_gb) {
      meta.appendChild(metaSpan("vram", `${m.vram_allocation_gb}GB`));
    }
    if (m.download_size_mb && !isClassical) {
      meta.appendChild(metaSpan("size", `${m.download_size_mb}MB`));
    }
    if (m.parameter_count_m) {
      meta.appendChild(metaSpan("params", `${m.parameter_count_m}M`));
    }
    if (m.cached_size_mb) {
      meta.appendChild(metaSpan("cached", `${m.cached_size_mb}MB`));
    }
    card.appendChild(meta);

    // Progress (only when downloading)
    if (m.state === "downloading" || m.state === "queued") {
      const prog = el("div", { class: "model-card-progress active" },
        el("div", null, m.state === "queued" ? "Queued…" : `Downloading… ${m.progress_pct.toFixed(0)}%`),
        el("div", { class: "model-card-progress-bar" },
          el("div", { class: "model-card-progress-fill", style: `width:${m.progress_pct}%` })
        ),
      );
      card.appendChild(prog);
    }

    // Actions
    const actions = el("div", { class: "model-card-actions" });
    if (isClassical) {
      actions.appendChild(
        el("button", { class: "btn", disabled: true, title: "Uses a built-in algorithm — no download needed" },
          "Built-in")
      );
    } else if (m.state === "ready") {
      actions.appendChild(
        el("button", {
          class: "btn btn-primary", onclick: () => onUseModel(m),
          title: "Use this model in the chat",
        }, "Use")
      );
      actions.appendChild(
        el("button", {
          class: "btn btn-danger", onclick: () => onDeleteModel(m),
          title: "Remove from disk to free space",
        }, "Remove")
      );
    } else if (m.state === "downloading" || m.state === "queued") {
      actions.appendChild(
        el("button", { class: "btn", disabled: true }, "Downloading…")
      );
    } else {
      // not_downloaded or error
      actions.appendChild(
        el("button", {
          class: "btn btn-primary",
          onclick: () => onDownloadModel(m),
          title: m.state === "error" ? `Retry: ${m.error_message || "previous error"}` : "Download from HuggingFace",
        }, m.state === "error" ? "Retry download" : "Download")
      );
    }
    card.appendChild(actions);
    return card;
  }

  function metaSpan(label, value) {
    return el("span", null,
      el("span", { class: "model-card-meta-label" }, label),
      el("span", { class: "model-card-meta-value" }, value),
    );
  }

  function statusLabel(state) {
    return ({
      "ready": "ready",
      "not_downloaded": "not downloaded",
      "downloading": "downloading",
      "queued": "queued",
      "error": "error",
    })[state] || state;
  }

  async function onDownloadModel(m) {
    try {
      const result = await API.modelDownload(m.tool_id);
      if (result.ok) {
        toast(`Downloading ${m.tool_id}…`, "");
        m.state = result.state === "ready" ? "ready" : (result.state || "downloading");
        startModelPolling(m.tool_id);
        // Update the card in place
        const card = $(`.model-card[data-tool-id="${m.tool_id}"]`);
        if (card) card.replaceWith(buildModelCard(m));
      } else {
        toast(`Download failed: ${result.error}`, "err");
      }
    } catch (e) {
      toast(`Download error: ${e.message}`, "err");
    }
  }

  async function onDeleteModel(m) {
    if (!confirm(`Remove ${m.tool_id} from cache? (${m.cached_size_mb}MB will be freed)`)) return;
    try {
      const result = await API.modelDelete(m.tool_id);
      if (result.ok) {
        toast(`Removed ${m.tool_id}`, "");
        m.state = "not_downloaded";
        m.cached_size_mb = 0;
        const card = $(`.model-card[data-tool-id="${m.tool_id}"]`);
        if (card) card.replaceWith(buildModelCard(m));
        // Refresh summary
        const data = await API.modelsList();
        renderModelsSummary(data);
      } else {
        toast(`Delete failed: ${result.error}`, "err");
      }
    } catch (e) {
      toast(`Delete error: ${e.message}`, "err");
    }
  }

  function onUseModel(m) {
    // Switch back to chat and put a prompt referencing this model
    switchView("chat");
    const prompt = `Use ${m.tool_id} to restore this image`;
    $("#user-input").value = prompt;
    autosizeInput();
    $("#user-input").focus();
    toast(`Switched to chat. Send the prompt + an image to use ${m.tool_id}.`, "");
  }

  function startModelPolling(tool_id) {
    if (state.modelPollHandles[tool_id]) return;
    const handle = setInterval(async () => {
      try {
        const m = await API.modelStatus(tool_id);
        const card = $(`.model-card[data-tool-id="${tool_id}"]`);
        if (card) {
          // Find the old model in state and update it
          const idx = state.models.findIndex(x => x.tool_id === tool_id);
          if (idx >= 0) state.models[idx] = m;
          card.replaceWith(buildModelCard(m));
        }
        if (m.state === "ready" || m.state === "error") {
          clearInterval(handle);
          delete state.modelPollHandles[tool_id];
          if (m.state === "ready") {
            toast(`${tool_id} is ready.`, "");
            const data = await API.modelsList();
            renderModelsSummary(data);
          } else {
            toast(`${tool_id} failed: ${m.error_message}`, "err");
          }
        }
      } catch (e) {
        console.error("poll failed", e);
        clearInterval(handle);
        delete state.modelPollHandles[tool_id];
      }
    }, 800);
    state.modelPollHandles[tool_id] = handle;
  }

  // ====================================================================
  // Wire everything up
  // ====================================================================

  function init() {
    // Theme + sidebar from storage
    applyTheme(state.theme);
    if (state.sidebarCollapsed) document.body.classList.add("sidebar-collapsed");

    // Events
    $("#send-btn").addEventListener("click", sendMessage);
    $("#user-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    $("#user-input").addEventListener("input", () => {
      autosizeInput();
      setSendEnabled(true);
    });

    $("#upload-btn").addEventListener("click", () => $("#file-input").click());
    $("#file-input").addEventListener("change", (e) => {
      const f = e.target.files[0];
      if (f) setAttachment(f);
      e.target.value = "";  // allow re-selecting the same file
    });
    $("#remove-attachment").addEventListener("click", clearAttachment);

    $("#new-chat-btn").addEventListener("click", newConversation);
    $("#reset-btn").addEventListener("click", resetCurrent);
    $("#theme-toggle").addEventListener("click", toggleTheme);
    $("#sidebar-toggle").addEventListener("click", toggleSidebar);
    $("#sidebar-handle").addEventListener("click", toggleSidebar);
    $("#mobile-menu").addEventListener("click", toggleSidebar);
    $("#models-nav-btn").addEventListener("click", () => switchView(state.view === "models" ? "chat" : "models"));

    setupDragDrop();
    setupPaste();

    // Initial load
    (async () => {
      setState("READY");
      await refreshHealth();
      await refreshConvList();
      if (state.convId) {
        await switchConversation(state.convId);
      } else {
        renderMessages();  // show welcome
      }
    })();

    // Periodic refresh
    setInterval(refreshHealth, 5000);
    $("#user-input").focus();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
