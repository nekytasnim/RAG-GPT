"""
This module uses Gradio to create an interactive web application for a chatbot with various features.

The application interface is organized into three rows:
1. The first row contains a Chatbot component that simulates a conversation with a language model, along with a hidden reference bar initially. The reference bar can be toggled using a button. 

2. The second row consists of a textbox for user input. Users can enter text or uplaod PDF/doc files.

3. The thrid row includes button for submitting text, toggling the reference bar visibility, uploading PDF/doc files, adjustiong temperature for GPT responses, selecting the document type and clearing the input.

The application processes user interactions:
- Uploaded files trigger the processing of the files, updating the input and chatbot components.
- Submitting text triggers the chatbot to respond, considering the selected document type and temperature settings.
The response is displayed in the Textbox and Chatbot components, and the reference bar maybe updated.

The application can be run as a standalone script, launching the Gradio interface for users to interact with the chatbot.
"""
import gradio as gr
from utils.ui_settings import UISettings
from utils.upload_file import UploadFile
from utils.chatbot import Chatbot

with gr.Blocks() as demo:
  with gr.Row() as row_one:
    with gr.Column(visible=False) as reference_bar:
      ref_output = gr.Markdown()

    with gr.Column() as chatbot_output:
      chatbot = gr.Chatbot(
        [],
        elem_id="chatbot",
        height=500,
        avatar_images=("images/user.png", "images/chatbot.png")
      )

  with gr.Row() as row_two:
    input_txt = gr.Textbox(
      lines=4,
      scale=8,
      placeholder="Enter text and press enter, or upload PDF/doc files",
      container=False
    )

  with gr.Row() as row_three:
    text_submit_btn = gr.Button(value="Submit text")
    sidebar_state = gr.State(False)
    btn_toggle_sidebar = gr.Button(value="References")
    btn_toggle_sidebar.click(
      UISettings.toggle_sidebar,
      [sidebar_state],
      [reference_bar, sidebar_state]
    )
    upload_btn = gr.UploadButton(
      "📁 Upload PDF or doc files",
      file_types=[".pdf", ".doc"],
      file_count="multiple"
    )
    temperature_bar = gr.Slider(minimum=0, maximum=1, value=0, step=0.1, label="Temperature", info="Choose between 0 and 1")
    rag_with_dropdown = gr.Dropdown(
      label="RAG with",
      choices=["Preprocessed doc", "Upload doc: Process for RAG", "Upload doc: Give full summary"],
      value="Preprocessed doc"
    )
    response_mode = gr.Radio(
      choices=["Detailed", "Concise"],
      value="Detailed",
      label="Response Mode"
    )
    clear_btn = gr.ClearButton([input_txt, chatbot])

  uploaded_vectordb_state = gr.State(value=None)
  file_msg = upload_btn.upload(
    fn=UploadFile.process_uploaded_files,
    inputs=[upload_btn, chatbot, rag_with_dropdown],
    outputs=[input_txt, chatbot, uploaded_vectordb_state],
    queue=False
  )
  txt_msg = input_txt.submit(
    fn=Chatbot.respond,
    inputs=[chatbot, input_txt, rag_with_dropdown, temperature_bar, response_mode, uploaded_vectordb_state],
    outputs=[input_txt, chatbot, ref_output],
    queue=False
  ).then(lambda: gr.update(interactive=True), None, [input_txt], queue=False)

  txt_msg = text_submit_btn.click(
    fn=Chatbot.respond,
    inputs=[chatbot, input_txt, rag_with_dropdown, temperature_bar, response_mode, uploaded_vectordb_state],
    outputs=[input_txt, chatbot, ref_output],
    queue=False
  ).then(lambda: gr.update(interactive=True), None, [input_txt], queue=False)

if __name__ == "__main__":
  demo.launch(allowed_paths=["images"])
