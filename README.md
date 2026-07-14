# Context-Aware Proposal Writing Assistant (Shining Cloud)

An AI-driven business assistant with a ChatGPT-like interface designed to help **Shining Cloud** generate professional business proposals, consult corporate knowledge bases via Retrieval-Augmented Generation (RAG), and manage client outreach.

---

## 🏗️ System Architecture

The following diagram illustrates how user requests are routed, validated, and enriched with vector search results and pricing data:

```mermaid
graph TD
    A[User Request in Streamlit app.py] --> B{Intent Classifier / Router}
    
    %% Proposal Route
    B -- "Proposal Request" --> C[proposal_engine.py]
    C --> D[Pydantic Structured Validation]
    D -->|Missing Details| E[Ask Clarification Question]
    D -->|Details Complete| F[Draft Structured Proposal]
    
    %% RAG Enrichment
    F --> G{Is Corporate PDF Uploaded?}
    G -- Yes --> H[FAISS Vector Store Similarity Search]
    H -->|Company Context| I[Merge Context & Prompts]
    G -- No --> I[Standard Prompt Template]
    
    %% Pricing integration
    I --> J[Pricing Estimator Data Editor]
    J -->|Formatted Pricing Table| K[Gemini 3.5 Flash API]
    K --> L[Generate Styled Markdown Proposal]
    
    %% PDF / MD Downloads
    L --> M[Export as Markdown .md]
    L --> N[Compile to PDF using fpdf2]

    %% RAG Search Route
    B -- "Knowledge Base Query" --> O{FAISS Vector Store}
    O -->|Similarity Search Results| P[Gemini RAG Prompt]
    P --> Q[Provide Grounded Answer]
    
    %% General Fallback
    B -- "General Query" --> R[Gemini General Chat]
```

## 🌟 Key Features

1. **Task 1 - Chat Interface**: A clean, responsive chat window maintaining conversation state and flow.
2. **Task 2 - Proposal Generator**:
   - Structured parsing using **Pydantic** validation models to detect missing criteria (e.g. project scope, client name).
   - Dynamic prompt generation using exact Markdown layout headers.
3. **Task 3 - Company Knowledge (RAG Engine)**:
   - Sidebar PDF uploader for company brochures or profiles.
   - Text chunk splitting and vectorization via Google's active `models/gemini-embedding-001`.
   - Local, high-performance indexing using **FAISS** vector store.
4. **Task 4 - Prompt Engineering**:
   - Three reusable prompts (`prompts.py`) demonstrating structured AI design:
     1. **Proposal Generation Prompt**: Focuses on structured output structure (Scope, Timeline, Terms).
     2. **Client Follow-up Email Prompt**: Drafts professional client emails referencing proposals (auto-syncs with the latest proposal generated in the chat).
     3. **Scope of Work Prompt**: Generates detailed, phase-by-step modular scopes.
5. **Bonus Features Implemented**:
   - **PDF Proposal Export**: Compiles generated markdown proposals directly to clean PDFs with structured table grids and headers using `fpdf2`.
   - **Save & Load Chat History**: Downloads the chat timeline as a JSON file and restores it.
   - **Interactive Pricing Estimator**: A live spreadsheet editor where you can adjust task rates and quantities to auto-inject pricing tables into the Commercial Note of proposals, with a one-click button to update existing proposals.
   - **Dynamic Model Settings**: A sidebar selectbox to toggle between `Gemini 3.1 Flash-Lite` (ultra fast, ~1.5s) and `Gemini 3.5 Flash` (thinking, high quality).
   - **App Color Theme Toggle**: A sidebar widget to switch between Custom Slate-Dark and Forced Light Mode in real-time.
   - **Voice Assistant ("Review & Edit" Voice Mode)**: Captures voice inputs in the main chat panel using Streamlit's native `st.audio_input`, transcribes them instantly using `gemini-3.1-flash-lite`, appends the text directly into the main message input area (supporting multiple appends without overwriting), and lets you edit and submit using the Send button.

---

## 🛠️ Installation & Setup

1. **Clone or navigate to the repository directory**:
   ```bash
   cd context-aware-proposal-assistant
   ```

2. **Setup virtual environment and install dependencies**:
   Using `uv` (recommended for ultra-fast setup):
   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```
   Or using standard `pip`:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your Google Generative AI API Key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to include:
   ```env
   GEMINI_API_KEY=AIzaSy...
   ```
   *(Note: You can also enter the API key directly in the sidebar of the web application at runtime).*

---

## 🚀 Running the Application

### If using `uv` (Recommended):
Simply use `uv run`, which automatically runs the command inside the virtual environment without needing manual activation:
```bash
uv run streamlit run app.py
```

### If using standard virtualenv/pip:
Activate your environment first:
```bash
source .venv/bin/activate
streamlit run app.py
```

This will start a local server, usually opening automatically in your browser at `http://localhost:8501`.

---

## 🎤 Voice Assistant Testing Guidelines
1. Scroll down to the **Voice Input Assistant** section in the main chat panel (located right above the text input area).
2. Click the **Record** button, speak your request clearly (e.g., *"What services does Shining Cloud provide?"* or *"Prepare a proposal for XYZ Builders for a 3D Walkthrough"*), and click **Stop**.
3. A spinner will show `"Transcribing..."` and in about 1-2 seconds, the transcribed text will load directly inside the message text area.
4. **Append Speech:** If you want to add details, click **Record** again and speak more query instructions. The new transcription will append to the end of the text box (separated by a space) instead of overwriting.
5. **Edit & Send:** You can manually edit or type additional text directly inside the message text area. Once you are ready, click the **Send** button next to it to submit your query.

---

## 📚 Prompt Engineering Structure

The reusable prompt structures are defined in `prompts.py`:

- **Proposal Writing**: Formulates a detailed project structure, replacing placeholder values with context data, enforcing standard sections like company overview, scope of work, key deliverables, milestones, commercial table, and terms.
- **Client Follow-up Email**: Generates tailored emails from the proposal context to politely check review status and offer coordination calls.
- **Scope of Work**: Formats a raw description of tasks into five clean project phases (Discovery, Design, Execution, Testing, Delivery).
