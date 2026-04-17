import gradio as gr
import os
import shutil
from dotenv import load_dotenv
from src.ingestion.pdf_parser import parse_document
from src.ingestion.image_describer import describe_all_images
from src.embeddings.vector_store import upsert_chunks, clear_index
from src.retrieval.rag_chain import RAGChain

load_dotenv()

rag = RAGChain()
current_doc = {"name": None}


def upload_and_process(file):
    if file is None:
        return "No document loaded"
    filename = os.path.basename(file)
    dest_path = f"data/uploads/{filename}"
    shutil.copy(file, dest_path)
    try:
        result = parse_document(dest_path)
        text_chunks = result["text_chunks"]
        image_records = result["image_records"]
        image_chunks = describe_all_images(image_records, text_chunks)
        all_chunks = text_chunks + image_chunks
        clear_index()
        upsert_chunks(all_chunks)
        rag.clear_history()
        current_doc["name"] = filename
        return f"✓ {filename}"
    except Exception as e:
        return f"Error: {str(e)}"


def chat(message, history):
    if not message.strip():
        return "", history
    history = history or []
    if current_doc["name"] is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Please upload a PDF document first using the panel on the left."})
        return "", history
    try:
        result = rag.ask(message)
        answer = result["answer"]
        sources = result["sources"][:2]
        if sources:
            src = " · ".join([f"Page {s['page']}" for s in sources])
            answer += f"\n\n`Source: {src}`"
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})
    except Exception as e:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Something went wrong. Please try again."})
    return "", history


def new_chat():
    rag.clear_history()
    return [{"role": "assistant", "content": "New session started. Ask me anything about your document."}]


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

body, .gradio-container, .gradio-container * {
    font-family: 'Inter', sans-serif !important;
    background: #f3faff !important;
    color: #071e27 !important;
}

.gradio-container {
    max-width: 100% !important;
    padding: 0 !important;
}

/* Hide gradio junk */
footer, .built-with, .share-button, .copy-btn { display: none !important; }

/* Top header bar */
#header-bar {
    background: rgba(243,250,255,0.85) !important;
    backdrop-filter: blur(20px);
    border-bottom: 1px solid rgba(194,198,216,0.15);
    padding: 14px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
}

/* Sidebar */
#sidebar {
    background: #e6f6ff !important;
    min-height: 100vh;
    padding: 24px 16px;
    border-right: none !important;
}

/* Chat area */
#chat-area {
    background: #f3faff !important;
    flex: 1;
}

/* Chatbot messages */
#chatbot {
    background: transparent !important;
    border: none !important;
}

#chatbot .message-wrap {
    padding: 8px 0 !important;
}

#chatbot .user {
    background: #e6f6ff !important;
    border-radius: 12px 12px 0 12px !important;
    border: none !important;
    color: #071e27 !important;
    font-size: 14px !important;
    padding: 14px 18px !important;
    max-width: 75% !important;
    margin-left: auto !important;
}

#chatbot .bot {
    background: #ffffff !important;
    border-radius: 12px 12px 12px 0 !important;
    border-left: 3px solid #00636f !important;
    color: #071e27 !important;
    font-size: 14px !important;
    padding: 18px 20px !important;
    max-width: 85% !important;
    box-shadow: 0 4px 24px rgba(7,30,39,0.06) !important;
}

/* Input box */
#msg-input textarea {
    background: #ffffff !important;
    border: none !important;
    border-left: 2px solid #00636f !important;
    border-radius: 12px !important;
    font-size: 14px !important;
    padding: 14px 18px !important;
    color: #071e27 !important;
    box-shadow: 0 4px 24px rgba(7,30,39,0.06) !important;
    resize: none !important;
}

#msg-input textarea:focus {
    outline: none !important;
    border-left: 2px solid #00daf3 !important;
}

/* Buttons */
#send-btn, #upload-btn, #new-chat-btn {
    background: linear-gradient(135deg, #00636f 0%, #007e8c 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    letter-spacing: 0.05em !important;
    transition: opacity 0.2s !important;
}

#send-btn:hover, #upload-btn:hover, #new-chat-btn:hover {
    opacity: 0.88 !important;
}

#new-chat-btn {
    background: transparent !important;
    border: 1px solid rgba(0,99,111,0.3) !important;
    color: #00636f !important;
    width: 100% !important;
    margin-bottom: 8px !important;
}

/* File upload */
#file-upload {
    background: #dbf1fe !important;
    border: 2px dashed rgba(0,99,111,0.25) !important;
    border-radius: 12px !important;
    color: #00636f !important;
}

#file-upload:hover {
    border-color: #00636f !important;
}

/* Status box */
#doc-status textarea {
    background: #cfe6f2 !important;
    border: none !important;
    border-radius: 8px !important;
    color: #00636f !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

/* Sidebar nav items */
.nav-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 11px 14px;
    border-radius: 10px;
    cursor: pointer;
    font-family: 'Manrope', sans-serif;
    font-weight: 600;
    font-size: 14px;
    color: rgba(7,30,39,0.6);
    transition: all 0.15s;
    margin-bottom: 4px;
}

.nav-item:hover {
    background: rgba(219,241,254,0.7);
    color: #00636f;
}

.nav-item.active {
    background: #dbf1fe;
    color: #00636f;
}

.feature-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    background: rgba(219,241,254,0.6);
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 600;
    color: #00636f;
    margin: 3px;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 10px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: rgba(7,30,39,0.4);
    margin: 16px 0 8px 4px;
}
"""

HEADER_HTML = """
<div style="display:flex;align-items:center;justify-content:space-between;background:rgba(243,250,255,0.85);backdrop-filter:blur(20px);padding:14px 28px;border-bottom:1px solid rgba(194,198,216,0.15);position:sticky;top:0;z-index:100;">
    <div style="display:flex;align-items:center;gap:12px;">
        <div style="width:36px;height:36px;background:linear-gradient(135deg,#00636f,#007e8c);border-radius:10px;display:flex;align-items:center;justify-content:center;">
            <span style="color:white;font-size:18px;font-family:'Material Symbols Outlined'">auto_awesome</span>
        </div>
        <div>
            <h1 style="font-family:'Manrope',sans-serif;font-size:18px;font-weight:900;color:#071e27;letter-spacing:-0.5px;text-transform:uppercase;line-height:1;">Digital Curator</h1>
            <p style="font-size:10px;color:#00636f;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;">AI Document Intelligence</p>
        </div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;">
        <span style="background:#dbf1fe;color:#00636f;font-size:10px;font-weight:700;padding:4px 10px;border-radius:9999px;letter-spacing:0.06em;text-transform:uppercase;">Pro</span>
        <div style="width:32px;height:32px;border-radius:50%;background:#cfe6f2;display:flex;align-items:center;justify-content:center;font-family:'Material Symbols Outlined';color:#00636f;font-size:20px;">account_circle</div>
    </div>
</div>
"""

SIDEBAR_HTML = """
<div style="padding:8px 0;">
    <p class="section-title">Navigation</p>
    <div class="nav-item active">
        <span style="font-family:'Material Symbols Outlined';font-size:20px;">chat_bubble</span>
        Chat
    </div>
    <div class="nav-item">
        <span style="font-family:'Material Symbols Outlined';font-size:20px;">history</span>
        Recent Chats
    </div>
    <div class="nav-item">
        <span style="font-family:'Material Symbols Outlined';font-size:20px;">grade</span>
        Starred Docs
    </div>
    <div class="nav-item">
        <span style="font-family:'Material Symbols Outlined';font-size:20px;">settings</span>
        Settings
    </div>

    <p class="section-title" style="margin-top:24px;">Capabilities</p>
    <div style="padding:4px 0;">
        <span class="feature-chip"><span style="width:6px;height:6px;border-radius:50%;background:#00636f;display:inline-block;"></span>Multi-modal Vision</span>
        <span class="feature-chip"><span style="width:6px;height:6px;border-radius:50%;background:#4c56af;display:inline-block;"></span>Image Understanding</span>
        <span class="feature-chip"><span style="width:6px;height:6px;border-radius:50%;background:#632ce5;display:inline-block;"></span>Table Q&A</span>
        <span class="feature-chip"><span style="width:6px;height:6px;border-radius:50%;background:#00636f;display:inline-block;"></span>Cited Answers</span>
        <span class="feature-chip"><span style="width:6px;height:6px;border-radius:50%;background:#4c56af;display:inline-block;"></span>Memory</span>
    </div>

    <p class="section-title" style="margin-top:24px;">Storage</p>
    <div style="background:#dbf1fe;border-radius:12px;padding:14px;">
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
            <span style="font-size:11px;font-weight:600;color:#071e27;">Cloud Storage</span>
            <span style="font-size:11px;color:#00636f;font-weight:700;">Free</span>
        </div>
        <div style="height:4px;background:rgba(194,198,216,0.4);border-radius:9999px;overflow:hidden;">
            <div style="height:100%;width:35%;background:linear-gradient(90deg,#00636f,#007e8c);border-radius:9999px;"></div>
        </div>
        <p style="font-size:10px;color:rgba(7,30,39,0.5);margin-top:6px;">0.7 GB of 2 GB used</p>
    </div>
</div>
"""

WELCOME_HTML = """
<div style="text-align:center;padding:48px 24px;">
    <div style="width:72px;height:72px;background:linear-gradient(135deg,#00636f,#007e8c);border-radius:20px;display:flex;align-items:center;justify-content:center;margin:0 auto 24px;">
        <span style="font-family:'Material Symbols Outlined';color:white;font-size:36px;">auto_awesome</span>
    </div>
    <h2 style="font-family:'Manrope',sans-serif;font-size:32px;font-weight:900;color:#071e27;letter-spacing:-1px;margin-bottom:12px;">Intelligent <span style="color:#00636f;font-style:italic;">Synthesis.</span></h2>
    <p style="font-size:15px;color:rgba(7,30,39,0.55);max-width:420px;margin:0 auto;line-height:1.7;">Upload a PDF and transform complex documents into structured insights with surgical precision.</p>
</div>
"""

with gr.Blocks(css=CSS, title="Digital Curator") as demo:

    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=True):

        # SIDEBAR
        with gr.Column(scale=1, elem_id="sidebar", min_width=280):
            gr.HTML(SIDEBAR_HTML)

            gr.HTML('<p class="section-title">Document</p>')
            file_input = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                elem_id="file-upload"
            )
            upload_btn = gr.Button("Analyze Document", elem_id="upload-btn")
            doc_status = gr.Textbox(
                value="No document loaded",
                label="",
                interactive=False,
                elem_id="doc-status",
                lines=1,
                show_label=False
            )
            new_chat_btn = gr.Button("+ New Chat", elem_id="new-chat-btn")

        # MAIN CHAT
        with gr.Column(scale=4, elem_id="chat-area"):
            chatbot = gr.Chatbot(
                height=560,
                value=[{"role": "assistant", "content": "Hello! I am your Digital Curator. Upload a PDF on the left — I will help you extract insights from its text, images, and tables."}],
                label="",
                elem_id="chatbot",
                show_label=False
            )

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask your digital curator anything about the document...",
                    label="",
                    lines=1,
                    scale=5,
                    container=False,
                    elem_id="msg-input"
                )
                send_btn = gr.Button("Send", scale=1, elem_id="send-btn")

    # Events
    upload_btn.click(fn=upload_and_process, inputs=[file_input], outputs=[doc_status])
    send_btn.click(fn=chat, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
    msg_input.submit(fn=chat, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
    new_chat_btn.click(fn=new_chat, inputs=[], outputs=[chatbot])

if __name__ == "__main__":
    demo.launch(share=False)