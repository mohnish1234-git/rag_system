const docStatus = document.getElementById("docStatus");
const docStatusLabel = document.getElementById("docStatusLabel");
const uploadLabel = document.getElementById("uploadLabel");
const fileInput = document.getElementById("fileInput");

const transcript = document.getElementById("transcript");
const transcriptEmpty = document.getElementById("transcriptEmpty");
const marginNotes = document.getElementById("marginNotes");

const composer = document.getElementById("composer");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");

function setStatus(state, label) {
  docStatus.dataset.state = state;
  docStatusLabel.textContent = label;
}

function setComposerEnabled(enabled) {
  questionInput.disabled = !enabled;
  sendBtn.disabled = !enabled;
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.indexed) {
      setStatus("ready", `${data.filename} · ${data.num_chunks} chunks`);
      setComposerEnabled(true);
    } else {
      setStatus("empty", "No document open");
      setComposerEnabled(false);
    }
  } catch (err) {
    setStatus("error", "Could not reach server");
  }
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  setStatus("loading", `Indexing ${file.name}...`);
  uploadLabel.textContent = "Indexing...";
  setComposerEnabled(false);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/ingest", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || "Failed to index PDF.");
    }

    setStatus("ready", `${data.filename} · ${data.num_chunks} chunks`);
    setComposerEnabled(true);
    clearTranscript();
  } catch (err) {
    setStatus("error", err.message);
  } finally {
    uploadLabel.textContent = "Open a PDF";
    fileInput.value = "";
  }
});

function clearTranscript() {
  transcript.innerHTML = "";
  marginNotes.innerHTML = "";
}

function addQuestionTurn(text) {
  transcriptEmpty.remove();
  const el = document.createElement("div");
  el.className = "turn turn--question";
  el.innerHTML = `<div class="turn__bubble"></div>`;
  el.querySelector(".turn__bubble").textContent = text;
  transcript.appendChild(el);
  transcript.scrollTop = transcript.scrollHeight;
  return el;
}

function addThinkingTurn() {
  const el = document.createElement("div");
  el.className = "turn turn--answer";
  el.innerHTML = `<div class="thinking"><span></span><span></span><span></span></div>`;
  transcript.appendChild(el);
  transcript.scrollTop = transcript.scrollHeight;
  return el;
}

function renderAnswerTurn(el, answerText, sources, isError) {
  const bubbleClass = isError ? "turn__bubble is-error" : "turn__bubble";
  const refCount = sources && sources.length
    ? `<div class="turn__sources-ref">${sources.length} passage${sources.length > 1 ? "s" : ""} referenced — see margin →</div>`
    : "";

  el.innerHTML = `<div class="${bubbleClass}"></div>${refCount}`;
  el.querySelector(".turn__bubble").textContent = answerText;
  transcript.scrollTop = transcript.scrollHeight;
}

function renderMarginNotes(sources) {
  marginNotes.innerHTML = "";
  if (!sources || !sources.length) return;

  sources.forEach((s) => {
    const note = document.createElement("div");
    note.className = "note";
    note.tabIndex = 0;
    note.innerHTML = `
      <div class="note__page">
        <span>Pg. ${s.page}</span>
        <span>${s.score.toFixed(2)}</span>
      </div>
      <div class="note__excerpt"></div>
    `;
    note.querySelector(".note__excerpt").textContent = s.text;

    const toggle = () => note.classList.toggle("is-expanded");
    note.addEventListener("click", toggle);
    note.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggle();
      }
    });

    marginNotes.appendChild(note);
  });
}

composer.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  addQuestionTurn(question);
  questionInput.value = "";
  questionInput.style.height = "auto";
  setComposerEnabled(false);

  const answerEl = addThinkingTurn();

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || "Something went wrong.");
    }

    renderAnswerTurn(answerEl, data.answer, data.sources, false);
    renderMarginNotes(data.sources);
  } catch (err) {
    renderAnswerTurn(answerEl, err.message, [], true);
  } finally {
    setComposerEnabled(true);
    questionInput.focus();
  }
});

// Auto-grow textarea up to CSS max-height
questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${questionInput.scrollHeight}px`;
});

// Submit on Enter, newline on Shift+Enter
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

refreshStatus();
