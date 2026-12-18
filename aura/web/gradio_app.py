"""Alternative Gradio interface (needs gradio 4.x).

Run ``python -m aura.web.gradio_app`` and open http://127.0.0.1:7861/.
"""

import traceback

import gradio as gr
from PIL import Image

from aura.pipeline import MAIRSystem

# Initialize the system
print("=" * 60)
print("Project AURA - Agentic Image Restoration Ecosystem")
print("=" * 60)

system = MAIRSystem()

# CSS for modern premium glassmorphic theme
CUSTOM_CSS = """
body {
    background-color: #0b0f19 !important;
    color: #f1f5f9 !important;
}
.gradio-container {
    max-width: 1280px !important;
    margin: 40px auto !important;
    background: rgba(15, 23, 42, 0.65) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 20px !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6) !important;
    padding: 30px !important;
}
.header {
    text-align: center;
    padding: 35px;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%) !important;
    color: white !important;
    border-radius: 16px !important;
    margin-bottom: 30px !important;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.35) !important;
}
.header h1 {
    margin: 0 !important;
    font-size: 2.6em !important;
    font-weight: 850 !important;
    letter-spacing: -0.03em !important;
    text-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
}
.header p {
    margin: 8px 0 0 0 !important;
    font-size: 1.15em !important;
    opacity: 0.95 !important;
    font-weight: 400 !important;
}
.chatbot-style {
    background: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 12px !important;
    min-height: 420px !important;
}
.stage-indicator {
    padding: 12px 16px !important;
    border-radius: 8px !important;
    margin: 8px 0 !important;
    font-size: 0.92em !important;
    font-weight: 500 !important;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stage-indicator:hover {
    transform: translateX(6px) !important;
}
.stage-1 {
    background: rgba(234, 179, 8, 0.1) !important;
    border-left: 4px solid #eab308 !important;
    color: #fef08a !important;
}
.stage-2 {
    background: rgba(59, 130, 246, 0.1) !important;
    border-left: 4px solid #3b82f6 !important;
    color: #dbeafe !important;
}
.stage-3 {
    background: rgba(34, 197, 94, 0.1) !important;
    border-left: 4px solid #22c55e !important;
    color: #dcfce7 !important;
}
.stage-done {
    background: rgba(148, 163, 184, 0.1) !important;
    border-left: 4px solid #94a3b8 !important;
    color: #f8fafc !important;
}
.status-box {
    padding: 16px !important;
    border-radius: 10px !important;
    background: #090d16 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    font-family: 'Fira Code', 'Courier New', monospace !important;
    font-size: 0.88em !important;
    color: #38bdf8 !important;
    max-height: 280px !important;
    overflow-y: auto !important;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.8) !important;
}
.glass-panel {
    background: rgba(30, 41, 59, 0.2) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
    padding: 15px !important;
}
"""

SYSTEM_WELCOME = """# 👋 Welcome to **Project AURA**
### API-Driven Universal Restoration Agent Ecosystem

I'm your conversational multi-agent image restoration assistant. I coordinate a team of specialized local experts to repair and enhance your images.

**How to get started:**
1. **Upload an image** on the left.
2. **Type your request** in the chat box (e.g., *"clean up this noisy and blurry photo"*, *"brighten the dark sky"*).
3. If you want localized changes, mention the target region (*"brighten the face region"*, *"remove the watermark"*).
4. After my reply, feel free to give conversational feedback (*"still too dark"*, *"more sharpening"*). I will refine the result iteratively!
"""


def process_chat(
    message: str,
    chat_history: list,
    input_image: Image.Image,
    restored_canvas_state: Image.Image,
    progress=gr.Progress()
):
    """
    Core conversational loop. Interprets initial prompts and refinement feedback,
    and runs the multi-agent execution pipeline.
    """
    if not message.strip():
        return chat_history, restored_canvas_state, None, ""

    if input_image is None:
        chat_history = chat_history + [[message, "⚠️ Please upload an image first to begin restoration."]]
        return chat_history, restored_canvas_state, None, ""

    try:
        progress(0, desc="AURA Agents assembling...")

        def progress_cb(msg):
            progress(None, desc=msg)

        # Multi-turn check: If we already have a restored canvas, this is feedback refinement
        if restored_canvas_state is not None:
            progress_cb("Refining previous restoration based on feedback...")
            restored, response, debug = system.refine_result(
                original_image=input_image,
                current_result=restored_canvas_state,
                feedback=message,
                progress_callback=progress_cb
            )
        else:
            # First-time restoration run
            progress_cb("Analyzing request and building restoration trajectory...")
            restored, response, debug = system.process_image(
                image=input_image,
                user_message=message,
                progress_callback=progress_cb
            )

        # Build status log
        log_html = _build_status_html(debug.get("log", []))

        # Append to chat history (tuples format for gradio 4.x)
        chat_history = chat_history + [[message, response]]

        progress(1.0, desc="Done!")
        return chat_history, restored, restored, log_html

    except Exception as e:
        traceback.print_exc()
        chat_history = chat_history + [[message, f"❌ An error occurred: {str(e)}"]]
        return chat_history, restored_canvas_state, None, ""


def handle_image_upload(image):
    """Fires when a new image is uploaded: resets session state."""
    if image is None:
        return [], None, None, ""

    # Return a welcome prompt and reset states
    welcome_chat = [[None, "📷 **New Image Uploaded!** Describe what you want me to restore or type *'fix everything'* to run the auto-perceptions."]]
    return welcome_chat, None, None, ""


def handle_clear():
    """Reset session state completely."""
    return [], None, None, ""


def _build_status_html(log: list) -> str:
    """Build an HTML status display from execution log."""
    if not log:
        return ""

    html_parts = ['<div class="status-box">']
    html_parts.append('<strong>📋 AURA Execution Log & Trajectory</strong><br>')

    for entry in log:
        step = entry.get("step", "")

        if step == "Planning":
            degs = entry.get("degradations_detected", [])
            html_parts.append(f'<br>🔍 <strong>Detected:</strong> {", ".join(degs)}')
            html_parts.append(f'<br>💭 <em>{entry.get("thought", "")}</em>')

        elif step.startswith("Stage"):
            stage_class = {
                "Stage 1": "stage-1",
                "Stage 2": "stage-2",
                "Stage 3": "stage-3"
            }.get(step.split(":")[0], "stage-done")

            html_parts.append(f'<br><div class="stage-indicator {stage_class}">')
            html_parts.append(f'<strong>{step}</strong><br>')
            for action in entry.get("actions", []):
                html_parts.append(f'  {action}<br>')
            html_parts.append('</div>')

        elif step == "Spatial Refiner":
            html_parts.append('<br><div class="stage-indicator stage-3">')
            html_parts.append('<strong>🎯 Spatial Refinement Blending</strong><br>')
            for action in entry.get("actions", []):
                html_parts.append(f'  {action}<br>')
            html_parts.append('</div>')

        elif step == "Refine":
            html_parts.append(f'<br>🔄 <strong>Refinement:</strong> {entry.get("note", "")}')

        elif step == "Quality Assessment":
            m = entry.get("metrics", {})
            score = m.get("overall_score", 0)
            html_parts.append(f'<br>📊 <strong>Critique Assessment Score:</strong> {score:.3f}')
            html_parts.append(f'<br>  Exposure (Luminance Mean): {m.get("mean_brightness", 0):.1f}')
            html_parts.append(f'<br>  Sharpness (Laplacian Var): {m.get("laplacian_var", 0):.1f}')
            if m.get("niqe") is not None:
                html_parts.append(f' | NIQE: {m["niqe"]:.2f}')
            if m.get("brisque") is not None:
                html_parts.append(f' | BRISQUE: {m["brisque"]:.2f}')

        elif step == "Complete":
            html_parts.append(f'<br>⏱️ <strong>Data Plane Execution Time:</strong> {entry.get("elapsed_seconds", 0)}s')

    html_parts.append('</div>')
    return "\n".join(html_parts)


# === Build Gradio Blocks Interface ===

with gr.Blocks(
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(),
    title="Project AURA - Agentic Image Restoration"
) as demo:

    # State management
    restored_canvas_state = gr.State(None)

    gr.HTML("""
    <div class="header">
        <h1>🖼️ Project AURA</h1>
        <p>Unified Multi-Agent Image Restoration & Conversational Ecosystem | Based on IJCV & IEEE TIP 2026</p>
    </div>
    """)

    with gr.Row():
        # Left Panel: Visual Canvas & Comparisons
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 📷 Visual Canvas")
            input_image = gr.Image(
                label="Original Degraded Image",
                type="pil",
                height=300
            )

            output_image = gr.Image(
                label="Restored Output Canvas (Latest)",
                type="pil",
                interactive=False,
                height=300
            )

            gr.Markdown("### 🛠️ Interactive Shortcuts")
            with gr.Row():
                fix_all_btn = gr.Button("🔧 Auto Fix", variant="primary")
                clear_btn = gr.Button("🗑️ Clear Canvas", variant="stop")

        # Right Panel: Conversational Dialogue Loops & Logs
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 💬 Conversational Dialogue Panel")
            chatbot = gr.Chatbot(
                value=[[None, SYSTEM_WELCOME]],
                elem_classes=["chatbot-style"],
                show_label=False
            )

            with gr.Row():
                chat_input = gr.Textbox(
                    placeholder="Type your restoration request or feedback here...",
                    show_label=False,
                    scale=4,
                    container=False
                )
                send_btn = gr.Button("⚡ Send", variant="secondary", scale=1)

            with gr.Accordion("📋 System Status & Agent Trajectory Logs", open=True):
                status_html = gr.HTML(label="Status HTML")

    # Wire up events

    # Send button triggers chat loop
    send_btn.click(
        fn=process_chat,
        inputs=[chat_input, chatbot, input_image, restored_canvas_state],
        outputs=[chatbot, output_image, restored_canvas_state, status_html]
    )

    # Pressing Enter in Textbox triggers chat loop
    chat_input.submit(
        fn=process_chat,
        inputs=[chat_input, chatbot, input_image, restored_canvas_state],
        outputs=[chatbot, output_image, restored_canvas_state, status_html]
    )

    # Uploading a new image triggers upload event (resets conversational states)
    input_image.change(
        fn=handle_image_upload,
        inputs=[input_image],
        outputs=[chatbot, output_image, restored_canvas_state, status_html]
    )

    # Clear button resets everything
    clear_btn.click(
        fn=handle_clear,
        outputs=[chatbot, output_image, restored_canvas_state, status_html]
    )

    # Auto Fix button runs initial "fix everything" automatically
    def run_auto_fix(image, chat_hist, canvas, progress=gr.Progress()):
        return process_chat("Fix all degradations in this image automatically.", chat_hist, image, canvas, progress)

    fix_all_btn.click(
        fn=run_auto_fix,
        inputs=[input_image, chatbot, restored_canvas_state],
        outputs=[chatbot, output_image, restored_canvas_state, status_html]
    )

    # Example Prompt Suggestions
    gr.Examples(
        examples=[
            ["Fix all degradations in this image automatically."],
            ["Denoise and deblur this image."],
            ["Brighten the shadows region."],
            ["Remove the rain streaks and clear up the haze."],
            ["Fix JPEG compression artifacts."],
            ["Upscale and sharpen the blurry parts."],
            ["Brighten the face region only."]
        ],
        inputs=[chat_input],
        label="Conversational Prompt Suggestions"
    )

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Starting Project AURA conversational interface...")
    print("Open http://localhost:7861 in your browser")
    print("=" * 60 + "\n")

    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        show_error=True
    )
