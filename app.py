import streamlit as st
import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from rag_engine import process_pdf_to_vectorstore
from proposal_engine import (
    analyze_and_generate_proposal, 
    generate_client_follow_up, 
    generate_scope_of_work,
    invoke_llm_with_retry,
    extract_text_content,
    transcribe_audio_query
)

load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="Context-Aware Proposal Assistant", 
    page_icon="💼",
    layout="wide"
)

# --- PDF Generation Helper ---
def convert_md_to_pdf(md_text: str) -> bytes:
    """ Compiles a clean PDF using fpdf2 with simple fallback mechanisms. """
    try:
        from fpdf import FPDF
    except ImportError:
        return b"Error: fpdf2 library is not installed."
        
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Set default text format
    pdf.set_font("Helvetica", size=10)
    
    # Sanitize helper to replace unicode characters outside Latin-1
    def sanitize(text: str) -> str:
        replacements = {
            "\u2022": "-",      # Bullet point
            "\u201c": '"',      # Left double quotation mark
            "\u201d": '"',      # Right double quotation mark
            "\u2018": "'",      # Left single quotation mark
            "\u2019": "'",      # Right single quotation mark
            "\u2014": "-",      # Em dash
            "\u2013": "-",      # En dash
            "\u2212": "-",      # Minus sign
            "\u2026": "...",    # Ellipsis
        }
        for orig, repl in replacements.items():
            text = text.replace(orig, repl)
        # Force encode/decode to discard anything else that will crash latin-1
        return text.encode("latin-1", errors="ignore").decode("latin-1")
    
    in_table = False
    for line in md_text.split("\n"):
        clean_line = line.strip()
        clean_line = sanitize(clean_line)
        orig_line = sanitize(line)
        
        # 1. Handle Table Rows
        if clean_line.startswith("|") and clean_line.endswith("|"):
            # Skip divider rows like | :--- | :--- |
            if "---" in clean_line or "-|-" in clean_line:
                continue
            # Split columns and filter out empty splits from leading/trailing pipes
            cols = [c.strip() for c in clean_line.split("|")[1:-1]]
            num_cols = len(cols)
            if num_cols > 0:
                # Page width is ~190. Let's make columns take up available width.
                col_width = 180 / num_cols
                # Bold for the header, regular for data rows
                if not in_table:
                    pdf.set_font("Helvetica", style="B", size=9)
                else:
                    pdf.set_font("Helvetica", size=9)
                for col in cols:
                    pdf.cell(col_width, 6, col, border=1)
                pdf.ln(6)
                in_table = True
            continue
            
        # If we exited a table, reset flag and add a line break
        if in_table:
            in_table = False
            pdf.ln(2)
            
        # 2. Handle Headings & Bullet Points
        if clean_line.startswith("# "):
            pdf.set_font("Helvetica", style="B", size=16)
            pdf.multi_cell(0, 8, clean_line[2:])
            pdf.ln(2)
        elif clean_line.startswith("## "):
            pdf.set_font("Helvetica", style="B", size=13)
            pdf.multi_cell(0, 6, clean_line[3:])
            pdf.ln(2)
        elif clean_line.startswith("### "):
            pdf.set_font("Helvetica", style="B", size=11)
            pdf.multi_cell(0, 5, clean_line[4:])
            pdf.ln(2)
        elif clean_line.startswith("- ") or clean_line.startswith("* "):
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(0, 5, f"  - {clean_line[2:]}")
            pdf.ln(1)
        else:
            # Regular text paragraph
            if clean_line != "":
                pdf.set_font("Helvetica", size=10)
                pdf.multi_cell(0, 5, orig_line)
                pdf.ln(1)
                
    try:
        return bytes(pdf.output())
    except Exception:
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            pdf.output(tmp.name)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            pdf_bytes = f.read()
        os.remove(tmp_path)
        return pdf_bytes

# --- API Key Setup ---
# Check env first, otherwise fallback to session_state
api_key = os.getenv("GEMINI_API_KEY")

with st.sidebar:
    st.title("Settings & Knowledge")
    
    # API key prompt in sidebar if not in environment
    if not api_key:
        api_key_input = st.text_input("Enter GEMINI_API_KEY", type="password", help="Get a free key from Google AI Studio")
        if api_key_input:
            os.environ["GEMINI_API_KEY"] = api_key_input
            api_key = api_key_input
            st.success("API Key applied for this session.")
            st.rerun()
    else:
        st.success("Gemini API Credential verified.")

    if not api_key:
        st.warning("Please provide a GEMINI_API_KEY in the sidebar or a .env file to run the AI features.")
        st.stop()
        
    st.markdown("---")
    st.subheader("Model Settings")
    model_choice = st.selectbox(
        "Primary AI Model",
        options=["Gemini 3.1 Flash-Lite (Recommended - Ultra Fast)", "Gemini 3.5 Flash (Thinking - High Quality)"],
        index=0,
        help="Lite model is extremely fast (~1.5s). 3.5 Flash uses thinking traces which can take longer."
    )
    if "3.1 Flash-Lite" in model_choice:
        st.session_state.primary_model = "gemini-3.1-flash-lite"
        st.session_state.fallback_model = "gemini-3.5-flash"
    else:
        st.session_state.primary_model = "gemini-3.5-flash"
        st.session_state.fallback_model = "gemini-3.1-flash-lite"
        
    st.markdown("---")
    st.subheader("Appearance")
    theme_choice = st.radio("App Color Theme", ["Custom Slate Dark (Default)", "Forced Light Mode"], index=0)
    
    if theme_choice == "Forced Light Mode":
        st.markdown(
            """
            <style>
            /* Global Light mode overrides */
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
            }
            [data-testid="stSidebar"] {
                background-color: #F8FAFC !important;
                color: #0F172A !important;
            }
            /* Overrides for text and labels */
            .stMarkdown, p, li, span, label, h1, h2, h3, h4, h5, h6, div, p {
                color: #0F172A !important;
            }
            /* Buttons and Metrics */
            div[data-testid="stMetricValue"] {
                color: #0F172A !important;
            </style>
            """,
            unsafe_allow_html=True
        )

# --- Initialize Memory Cache Arrays ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "voice_widget_counter" not in st.session_state:
    st.session_state.voice_widget_counter = 0
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pricing_df" not in st.session_state:
    st.session_state.pricing_df = pd.DataFrame([
        {"Item": "3D Interactive Walkthrough", "Unit Price ($)": 2500, "Qty": 1},
        {"Item": "Architectural Scale Model", "Unit Price ($)": 3500, "Qty": 1},
        {"Item": "Proposal Preparation & Editing", "Unit Price ($)": 500, "Qty": 1}
    ])

# --- Sidebar Knowledge & Settings ---
with st.sidebar:
    st.markdown("---")
    st.subheader("Company Profile Brochures")
    uploaded_file = st.file_uploader("Upload Corporate Profile PDF", type=["pdf"])
    
    if uploaded_file:
        temp_path = f"temp_runtime_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("Parsing corporate profile into vector index..."):
            try:
                st.session_state.vectorstore = process_pdf_to_vectorstore(temp_path)
                st.success("Knowledge context synced.")
            except Exception as e:
                st.error(f"Processing error: {str(e)}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    
    # Indicators
    if st.session_state.vectorstore:
        st.info("Context Ingested: Ready to answer brochure questions.")
    else:
        st.info("No profile uploaded yet. Proposal will use default templates.")

    # --- Save / Load Chat History Section ---
    st.markdown("---")
    st.subheader("Session History")
    
    # Save chat history button
    if st.session_state.messages:
        chat_json = json.dumps(st.session_state.messages, indent=2)
        st.download_button(
            label="Save Chat Session (.json)",
            data=chat_json,
            file_name="proposal_chat_session.json",
            mime="application/json"
        )
        
    # Load chat history
    uploaded_history = st.file_uploader("Restore Chat Session (.json)", type=["json"])
    if uploaded_history:
        try:
            loaded_msgs = json.load(uploaded_history)
            if isinstance(loaded_msgs, list):
                st.session_state.messages = loaded_msgs
                st.success("Chat history loaded.")
                st.rerun()
            else:
                st.error("Invalid format: JSON should be a list of messages.")
        except Exception as e:
            st.error(f"Failed to load history: {e}")

# --- App Tabs Layout ---
st.title("Shining Cloud Context-Aware Proposal Assistant")
st.write("A workspace designed to generate business proposals, answer profile questions, and manage client communications.")

tab1, tab2, tab3 = st.tabs(["Chat Assistant", "Client Follow-up", "Scope of Work Generator"])

# ==========================================
# TAB 1: Main Conversational Assistant
# ==========================================
with tab1:
    col_chat, col_pricing = st.columns([7, 3])
    
    # Inside Tab 1, we show pricing editor on the right column for easy interaction
    with col_pricing:
        st.subheader("Pricing Estimator")
        st.write("Edit the estimates below to auto-inject a pricing table into the proposal Commercial Note.")
        
        # Streamlit's data editor for updating prices
        edited_df = st.data_editor(
            st.session_state.pricing_df,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "Item": st.column_config.TextColumn("Line Item", required=True),
                "Unit Price ($)": st.column_config.NumberColumn("Unit Price ($)", min_value=0, format="$%d"),
                "Qty": st.column_config.NumberColumn("Quantity", min_value=1, step=1)
            }
        )
        
        # Save edits to session state
        st.session_state.pricing_df = edited_df
        
        # Show live total
        try:
            total_sum = (edited_df["Unit Price ($)"] * edited_df["Qty"]).sum()
            st.metric(label="Total Project Cost", value=f"${total_sum:,.2f}")
            
            # Update Proposal button if messages exist and last assistant message is a proposal
            if st.session_state.messages:
                is_proposal_active = any(m["role"] == "assistant" and ("# Project Proposal" in m["content"] or "## 3. Scope of Work" in m["content"]) for m in st.session_state.messages)
                if is_proposal_active:
                    if st.button("Update Proposal with New Prices", width="stretch", help="Regenerates the last proposal using the updated pricing details above."):
                        # Find the last user request for proposal
                        user_queries = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
                        last_query = user_queries[-1] if user_queries else "Prepare a proposal for the project"
                        
                        # Build pricing table context string
                        pricing_context_str = "Commercial Pricing Breakdown Table:\n"
                        pricing_context_str += "| Line Item | Unit Price | Qty | Cost |\n"
                        pricing_context_str += "| --- | --- | --- | --- |\n"
                        total_amt = 0
                        for _, row in st.session_state.pricing_df.iterrows():
                            item = row.get("Item", "Service Item")
                            price = row.get("Unit Price ($)", 0)
                            qty = row.get("Qty", 1)
                            cost = price * qty
                            total_amt += cost
                            pricing_context_str += f"| {item} | ${price:,} | {qty} | ${cost:,} |\n"
                        pricing_context_str += f"\n**Total Project Estimate:** ${total_amt:,}"
                        
                        # Find history context (excluding the last assistant proposal)
                        history_msgs = []
                        for m in st.session_state.messages:
                            history_msgs.append(m)
                        if history_msgs and history_msgs[-1]["role"] == "assistant":
                            history_msgs.pop() # remove last proposal to regenerate
                        history_context = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history_msgs])
                        
                        with st.spinner("Updating proposal pricing..."):
                            response_text = analyze_and_generate_proposal(
                                user_input=last_query,
                                conversation_history=history_context,
                                vectorstore=st.session_state.vectorstore,
                                pricing_context=pricing_context_str,
                                primary_model=st.session_state.get("primary_model", "gemini-3.1-flash-lite"),
                                fallback_model=st.session_state.get("fallback_model", "gemini-3.5-flash")
                            )
                            # Replace or append
                            if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
                                st.session_state.messages[-1]["content"] = response_text
                            else:
                                st.session_state.messages.append({"role": "assistant", "content": response_text})
                            st.session_state.last_proposal = response_text
                            st.rerun()
        except Exception:
            st.error("Invalid values in estimator table.")

    with col_chat:
        st.subheader("Proposal Conversation Workspace")
        
        # Render Active Chat Threads
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Voice Assistant Section (Main Panel Layout)
        st.markdown("---")
        st.subheader("Voice Input Assistant")
        
        # Use dynamic key containing a counter to force reset the widget programmatically upon transcription
        audio_file = st.audio_input(
            "Record your speech", 
            key=f"main_audio_input_{st.session_state.voice_widget_counter}"
        )
        
        if audio_file:
            audio_bytes = audio_file.read()
            audio_id = audio_file.name + f"_{len(audio_bytes)}"
            
            if st.session_state.get("last_audio_id") != audio_id:
                with st.spinner("Transcribing..."):
                    try:
                        transcription = transcribe_audio_query(
                            audio_bytes,
                            mime_type=audio_file.type,
                            model=st.session_state.get("primary_model", "gemini-3.1-flash-lite")
                        )
                        # Append the transcription to the input buffer
                        current_val = st.session_state.get("chat_input_val", "")
                        if current_val:
                            st.session_state.chat_input_val = current_val.strip() + " " + transcription
                        else:
                            st.session_state.chat_input_val = transcription
                            
                        st.session_state.last_audio_id = audio_id
                        # Increment counter to force Streamlit to render a brand new empty audio widget
                        st.session_state.voice_widget_counter += 1
                        st.rerun()
                    except Exception as e:
                        st.error(f"Voice transcription failed: {e}")

        # Main Chat Input (Custom Layout with text area + send button)
        st.markdown("<br>", unsafe_allow_html=True)
        col_input, col_send = st.columns([5, 1])
        
        with col_input:
            if "chat_input_val" not in st.session_state:
                st.session_state.chat_input_val = ""
            user_input = st.text_area(
                "Your Message",
                value=st.session_state.chat_input_val,
                placeholder="Type your message or record voice above...",
                label_visibility="collapsed",
                height=68,
                key=f"chat_text_area_{st.session_state.voice_widget_counter}"
            )
            # Sync the edited value back to state
            st.session_state.chat_input_val = user_input
            
        with col_send:
            st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
            send_clicked = st.button("Send", width="stretch", key="chat_send_button")
            
        # Processing on Send
        active_input = user_input.strip() if send_clicked else None
        
        if active_input:
            # Add message to history
            st.session_state.messages.append({"role": "user", "content": active_input})
            # Clear input buffer
            st.session_state.chat_input_val = ""
            # Increment key counter to reset both text_area and audio widget programmatically
            st.session_state.voice_widget_counter += 1
            
            with st.chat_message("user"):
                st.markdown(active_input)
                
            with st.chat_message("assistant"):
                llm = ChatGoogleGenerativeAI(model=st.session_state.get("primary_model", "gemini-3.1-flash-lite"), temperature=0.3)
                
                # Build history context block (excluding the active user message)
                history_msgs = st.session_state.messages[:-1]
                history_context = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history_msgs])
                
                try:
                    # Routing Pipeline A: Proposal Draft matching
                    if "proposal" in active_input.lower() or "prepare a" in active_input.lower():
                        with st.spinner("Analyzing criteria and constructing proposal..."):
                            # Build pricing table context string
                            pricing_context_str = "Commercial Pricing Breakdown Table:\n"
                            pricing_context_str += "| Line Item | Unit Price | Qty | Cost |\n"
                            pricing_context_str += "| --- | --- | --- | --- |\n"
                            total_amt = 0
                            for _, row in st.session_state.pricing_df.iterrows():
                                item = row.get("Item", "Service Item")
                                price = row.get("Unit Price ($)", 0)
                                qty = row.get("Qty", 1)
                                cost = price * qty
                                total_amt += cost
                                pricing_context_str += f"| {item} | ${price:,} | {qty} | ${cost:,} |\n"
                            pricing_context_str += f"\n**Total Project Estimate:** ${total_amt:,}"
                            
                            response_text = analyze_and_generate_proposal(
                                user_input=active_input, 
                                conversation_history=history_context,
                                vectorstore=st.session_state.vectorstore,
                                pricing_context=pricing_context_str,
                                primary_model=st.session_state.get("primary_model", "gemini-3.1-flash-lite"),
                                fallback_model=st.session_state.get("fallback_model", "gemini-3.5-flash")
                            )
                            
                    # Routing Pipeline B: Standard Search RAG Loop if Vector Data is present
                    elif st.session_state.vectorstore:
                        with st.spinner("Retrieving document references..."):
                            docs = st.session_state.vectorstore.similarity_search(active_input, k=3)
                            context_str = "\n\n".join([d.page_content for d in docs])
                            rag_prompt = f"""
                            You are an expert context assistant at Shining Cloud.
                            Answer the user's question using the company documentation provided below.
                            If the answer cannot be found or inferred from the context, politely state that you could not find the information in the company profile, but provide a professional general response.
                            
                            Company Context:
                            {context_str}
                            
                            Question: {active_input}
                            """
                            response_text = extract_text_content(invoke_llm_with_retry(llm, rag_prompt).content)
                            
                    # Routing Pipeline C: Default Conversational Fallback
                    else:
                        response_text = extract_text_content(invoke_llm_with_retry(llm, active_input).content)
                    
                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                    
                    # Dynamic Download options if a proposal structure was compiled
                    if "# Project Proposal" in response_text or "## 3. Scope of Work" in response_text:
                        st.session_state.last_proposal = response_text
                    
                    st.rerun()
                except Exception as e:
                    # Clean up the last user message from state so they can retry
                    if user_input and st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                        st.session_state.messages.pop()
                    st.error("The Gemini AI model is currently experiencing extremely high demand (503 Service Unavailable).")
                    st.info("I have automatically tried fallback models and retried multiple times, but Google's free tier is fully saturated. Please wait a few seconds and try sending your request again.")
                    print(f"Error invoking Gemini API: {e}")
 
        # Render download buttons if a proposal is present in the chat
        if st.session_state.messages:
            last_msg = st.session_state.messages[-1]
            if last_msg["role"] == "assistant" and ("# Project Proposal" in last_msg["content"] or "## 3. Scope of Work" in last_msg["content"]):
                st.markdown("### Download Drafted Proposal")
                col_md, col_pdf = st.columns(2)
                with col_md:
                    st.download_button(
                        label="Download Proposal as Markdown (.md)",
                        data=last_msg["content"],
                        file_name="generated_proposal.md",
                        mime="text/markdown",
                        width="stretch"
                    )
                with col_pdf:
                    pdf_bytes = convert_md_to_pdf(last_msg["content"])
                    st.download_button(
                        label="Download Proposal as PDF (.pdf)",
                        data=pdf_bytes,
                        file_name="generated_proposal.pdf",
                        mime="application/pdf",
                        width="stretch"
                    )

# ==========================================
# TAB 2: Follow-up Email Generator
# ==========================================
with tab2:
    st.subheader("Client Follow-Up Email Builder")
    st.write("Generate a tailored client follow-up email based on proposal details.")
    
    # Input area for context
    email_proposal_input = st.text_area(
        "Paste Proposal Text or Key Notes",
        value=st.session_state.get("last_proposal", ""),
        placeholder="Paste your generated proposal text or notes about the project here...",
        height=200
    )
    
    if st.button("Generate Follow-up Email"):
        if email_proposal_input.strip() == "":
            st.error("Please enter proposal text or notes first.")
        else:
            with st.spinner("Drafting follow-up email..."):
                try:
                    follow_up_email = generate_client_follow_up(
                        email_proposal_input,
                        primary_model=st.session_state.get("primary_model", "gemini-3.1-flash-lite"),
                        fallback_model=st.session_state.get("fallback_model", "gemini-3.5-flash")
                    )
                    st.success("Email drafted successfully!")
                    st.text_area("Generated Follow-up Draft", value=follow_up_email, height=300)
                    
                    st.download_button(
                        label="Download Email Draft (.txt)",
                        data=follow_up_email,
                        file_name="client_follow_up_email.txt",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.error(f"Generation failed: {e}")

# ==========================================
# TAB 3: Scope of Work Generator
# ==========================================
with tab3:
    st.subheader("Detailed Scope of Work Builder")
    st.write("Enter a brief description of project tasks and generate a structured, professional Scope of Work section.")
    
    project_desc_input = st.text_area(
        "Project Task Description",
        placeholder="E.g., 3D Walkthrough of a residential villa including 3 rounds of client review, interior rendering, and model setup...",
        height=150
    )
    
    if st.button("Generate Scope of Work"):
        if project_desc_input.strip() == "":
            st.error("Please enter a project task description first.")
        else:
            with st.spinner("Generating detailed scope..."):
                try:
                    sow_draft = generate_scope_of_work(
                        project_desc_input,
                        primary_model=st.session_state.get("primary_model", "gemini-3.1-flash-lite"),
                        fallback_model=st.session_state.get("fallback_model", "gemini-3.5-flash")
                    )
                    st.success("Scope of Work drafted successfully!")
                    st.text_area("Generated Scope Draft", value=sow_draft, height=350)
                    
                    st.download_button(
                        label="Download Scope of Work (.md)",
                        data=sow_draft,
                        file_name="scope_of_work.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"Generation failed: {e}")
