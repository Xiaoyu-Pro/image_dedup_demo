import os
import gradio as gr
from dedup import dedup_images, IMAGE_DIR


# =========================
# 样式：压缩顶部工具栏
# =========================
CUSTOM_CSS = """
/* ===== 顶部工具栏整体 ===== */
.toolbar {
    margin-bottom: 8px;
}

/* Textbox 压缩 */
.toolbar .gr-textbox input,
.toolbar .gr-textbox textarea {
    height: 32px !important;
    min-height: 32px !important;
    padding: 4px 8px !important;
    font-size: 13px;
}

/* Button 压缩 */
.toolbar .gr-button {
    height: 32px !important;
    padding: 4px 12px !important;
    font-size: 13px;
}

/* Files 压成按钮高度 */
.toolbar .gr-file {
    min-height: 32px !important;
    padding: 2px 6px !important;
}

.toolbar .gr-file > div {
    padding: 2px 6px !important;
}
"""


# =========================
# 逻辑部分
# =========================
def list_images_in_dir(dir_path):
    if not dir_path or not os.path.isdir(dir_path):
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp")
    return [
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.lower().endswith(exts)
    ]


def run_dedup(dir_path, uploaded_files):
    image_paths = []

    if uploaded_files:
        image_paths = [
            f.name if hasattr(f, "name") else f
            for f in uploaded_files
        ]
    elif dir_path:
        image_paths = list_images_in_dir(dir_path)

    if not image_paths:
        return [], []

    before = image_paths
    after = [p for p, _ in dedup_images(image_paths)]

    return before, after


# =========================
# UI
# =========================
with gr.Blocks(css=CUSTOM_CSS) as demo:
    gr.Markdown("## 🖼️ 图片相似去重（pHash + CLIP）")

    # ===== 工具栏（压缩）=====
    with gr.Row(elem_classes=["toolbar"]):
        dir_input = gr.Textbox(
            value=IMAGE_DIR,
            placeholder="图片文件夹路径",
            show_label=False,
            scale=4
        )

        upload_input = gr.Files(
            file_types=["image"],
            show_label=False,
            scale=2
        )

        dedup_btn = gr.Button(
            "去重",
            variant="primary",
            scale=1
        )

    # ===== 图片展示区 =====
    with gr.Row(equal_height=True):

        with gr.Column(scale=1):
            gr.Markdown("### 去重前")
            before_gallery = gr.Gallery(
                show_label=False,
                columns=7,
                height=520,
                object_fit="contain"
            )

        with gr.Column(scale=1):
            gr.Markdown("### 去重后")
            after_gallery = gr.Gallery(
                show_label=False,
                columns=7,
                height=520,
                object_fit="contain"
            )

    dedup_btn.click(
        run_dedup,
        inputs=[dir_input, upload_input],
        outputs=[before_gallery, after_gallery]
    )


demo.launch(server_name="0.0.0.0", server_port=7860)
