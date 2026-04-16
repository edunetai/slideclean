#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import os
import io
import zipfile
import shutil
import tempfile
import time
from datetime import datetime

import fitz
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class WatermarkConfig:
    search_margin_x: int = 300
    search_margin_y: int = 65
    watermark_padding: int = 8
    pixel_threshold: int = 30
    pdf_dpi_scale: float = 3.0
    inpaint_radius: int = 5
    min_watermark_components: int = 1
    min_watermark_area: int = 800
    min_component_area: int = 200


class WatermarkRemover:
    WATERMARK_TEXT = "NotebookLM"

    def __init__(self, config: WatermarkConfig = WatermarkConfig()):
        self.config = config

    def _build_watermark_mask(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = roi_bgr.shape[:2]
        if h < 5 or w < 5:
            return None

        ksize = max(11, min(31, (min(h, w) // 6) | 1))
        background = cv2.medianBlur(roi_bgr, ksize)
        diff_gray = cv2.cvtColor(cv2.absdiff(roi_bgr, background), cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(diff_gray, self.config.pixel_threshold, 255, cv2.THRESH_BINARY)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        wm_labels: List[int] = []
        for i in range(1, num_labels):
            cx, cy, cw, ch, area = stats[i]
            if area < self.config.min_component_area:
                continue
            if cx + cw / 2 < w * 0.5:
                continue
            if cy + ch / 2 < h * 0.5:
                continue
            if cw > w * 0.7 or ch > h * 0.8:
                continue
            wm_labels.append(i)

        if len(wm_labels) < self.config.min_watermark_components:
            return None

        total_area = sum(int(stats[i][4]) for i in wm_labels)
        if total_area < self.config.min_watermark_area:
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        for lid in wm_labels:
            mask[labels == lid] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=3)

        return mask if cv2.countNonZero(mask) > 0 else None

    def _clean_watermark_in_roi(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        mask = self._build_watermark_mask(roi_bgr)
        if mask is None:
            return None
        return cv2.inpaint(roi_bgr, mask, self.config.inpaint_radius, cv2.INPAINT_TELEA)

    def _clean_roi_scaled(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        scale = self.config.pdf_dpi_scale
        h, w = roi_bgr.shape[:2]
        roi_hr = cv2.resize(roi_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        cleaned_hr = self._clean_watermark_in_roi(roi_hr)
        if cleaned_hr is None:
            return None
        return cv2.resize(cleaned_hr, (w, h), interpolation=cv2.INTER_LINEAR)

    def process_image(self, img_array: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        try:
            img = img_array.copy()
            h, w = img.shape[:2]
            has_alpha = len(img.shape) == 3 and img.shape[2] == 4

            if has_alpha:
                channels = cv2.split(img)
                img_bgr = cv2.merge(channels[:3])
                alpha = channels[3]
            else:
                img_bgr = img.copy()
                alpha = None

            mx, my = self.config.search_margin_x, self.config.search_margin_y
            y0 = max(0, h - my)
            x0 = max(0, w - mx)

            roi = img_bgr[y0:h, x0:w].copy()
            cleaned_roi = self._clean_roi_scaled(roi)

            if cleaned_roi is None:
                return None, "No watermark detected"

            img_bgr[y0:h, x0:w] = cleaned_roi

            if has_alpha:
                img_final = cv2.merge([*cv2.split(img_bgr), alpha])
            else:
                img_final = img_bgr

            return img_final, "success"
        except Exception as e:
            return None, str(e)

    def process_pdf(self, pdf_bytes: bytes) -> Tuple[Optional[bytes], str]:
        try:
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_in:
                tmp_in.write(pdf_bytes)
                tmp_in_path = tmp_in.name

            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_out:
                tmp_out_path = tmp_out.name

            doc = fitz.open(tmp_in_path)
            patched = skipped = 0

            for page in doc:
                w, h = page.rect.width, page.rect.height

                corner = fitz.Rect(
                    max(0, w - self.config.search_margin_x),
                    max(0, h - self.config.search_margin_y), w, h
                )
                if self._patch_pdf_rect(page, corner, precision=True):
                    patched += 1
                else:
                    skipped += 1

            os.unlink(tmp_in_path)

            doc.save(tmp_out_path, garbage=3, deflate=True, clean=True)
            doc.close()

            with open(tmp_out_path, 'rb') as f:
                result = f.read()
            os.unlink(tmp_out_path)

            return result, f"success ({patched} patched, {skipped} skipped)"
        except Exception as e:
            return None, str(e)

    def _patch_pdf_rect(self, page, rect, precision=True) -> bool:
        mat = fitz.Matrix(self.config.pdf_dpi_scale, self.config.pdf_dpi_scale)
        pix = page.get_pixmap(clip=rect, matrix=mat)
        
        data = np.frombuffer(pix.samples, dtype=np.uint8)
        if pix.n == 4:
            roi_bgr = cv2.cvtColor(data.reshape(pix.h, pix.w, 4), cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            roi_bgr = cv2.cvtColor(data.reshape(pix.h, pix.w, 3), cv2.COLOR_RGB2BGR)
        else:
            return False

        if precision:
            cleaned = self._clean_watermark_in_roi(roi_bgr)
            if cleaned is None:
                return False
        else:
            cleaned = roi_bgr

        cleaned_rgb = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(cleaned_rgb).save(buf, format='PNG')
        page.insert_image(rect, stream=buf.getvalue())
        return True

    def process_pptx(self, pptx_bytes: bytes) -> Tuple[Optional[bytes], str]:
        try:
            with tempfile.NamedTemporaryFile(suffix='.pptx', delete=False) as tmp_in:
                tmp_in.write(pptx_bytes)
                tmp_in_path = tmp_in.name

            with tempfile.NamedTemporaryFile(suffix='.pptx', delete=False) as tmp_out:
                tmp_out_path = tmp_out.name

            tmpdir = tempfile.mkdtemp()
            with zipfile.ZipFile(tmp_in_path, 'r') as zin:
                zin.extractall(tmpdir)

            media_dir = os.path.join(tmpdir, 'ppt', 'media')
            if not os.path.isdir(media_dir):
                shutil.rmtree(tmpdir)
                return None, "No media directory found"

            image_exts = ('.png', '.jpg', '.jpeg', '.webp')
            images = sorted([f for f in os.listdir(media_dir) if f.lower().endswith(image_exts)])

            if not images:
                shutil.rmtree(tmpdir)
                return None, "No images found"

            patched = 0
            for img_name in images:
                img_path = os.path.join(media_dir, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue

                h, w = img.shape[:2]
                has_alpha = len(img.shape) == 3 and img.shape[2] == 4

                if has_alpha:
                    channels = cv2.split(img)
                    img_bgr = cv2.merge(channels[:3])
                else:
                    img_bgr = img.copy()

                mx, my = self.config.search_margin_x, self.config.search_margin_y
                y0, x0 = max(0, h - my), max(0, w - mx)
                roi = img_bgr[y0:h, x0:w].copy()
                cleaned_roi = self._clean_roi_scaled(roi)
                if cleaned_roi is not None:
                    img_bgr[y0:h, x0:w] = cleaned_roi
                    if has_alpha:
                        img_final = cv2.merge([*cv2.split(img_bgr), channels[3]])
                    else:
                        img_final = img_bgr
                    cv2.imwrite(img_path, img_final)
                    patched += 1

            with zipfile.ZipFile(tmp_out_path, 'w', zipfile.ZIP_DEFLATED) as zout:
                for root, _, files in os.walk(tmpdir):
                    for fname in files:
                        full_path = os.path.join(root, fname)
                        arcname = os.path.relpath(full_path, tmpdir)
                        zout.write(full_path, arcname)

            shutil.rmtree(tmpdir)

            with open(tmp_out_path, 'rb') as f:
                result = f.read()
            os.unlink(tmp_in_path)
            os.unlink(tmp_out_path)

            return result, f"success ({patched}/{len(images)} images patched)"
        except Exception as e:
            return None, str(e)

    def process_file(self, file_bytes: bytes, ext: str, preview: bool = False) -> Tuple[Optional[bytes], str]:
        if ext in ['.pdf']:
            return self.process_pdf(file_bytes)
        elif ext in ['.pptx']:
            return self.process_pptx(file_bytes)
        elif ext in ['.png', '.jpg', '.jpeg', '.webp']:
            img = cv2.imread(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                return None, "Could not decode image"
            result, status = self.process_image(img)
            if result is None:
                return None, status
            ok, encoded = cv2.imencode('.png', result)
            if ok:
                return encoded.tobytes(), status
            return None, "Could not encode result"
        return None, "Unsupported format"


SUPPORTED_EXTENSIONS = ['.pdf', '.pptx', '.png', '.jpg', '.jpeg', '.webp']


def get_file_icon(ext: str) -> str:
    icons = {
        '.pdf': '📄',
        '.pptx': '📊',
        '.png': '🖼️',
        '.jpg': '🖼️',
        '.jpeg': '🖼️',
        '.webp': '🖼️',
    }
    return icons.get(ext.lower(), '📁')


def main():
    import base64
    
    with open("public/images/favicon.ico", "rb") as f:
        favicon_b64 = base64.b64encode(f.read()).decode()
    
    st.set_page_config(
        page_title="NotebookLM Watermark Remover",
        page_icon="🧹",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(
        f'<link rel="icon" href="data:image/x-icon;base64,{favicon_b64}" type="image/x-icon">',
        unsafe_allow_html=True
    )

    st.markdown("""
    <style>
    .stApp {
        background-color: #0F172A;
    }
    .main-header {
        font-size: 28px;
        font-weight: bold;
        color: #F1F5F9;
        margin-bottom: 8px;
    }
    .main-subheader {
        font-size: 14px;
        color: #94A3B8;
        margin-bottom: 24px;
    }
    .result-card {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .success-text {
        color: #22C55E;
    }
    .error-text {
        color: #EF4444;
    }
    .warning-text {
        color: #F59E0B;
    }
    .stSidebar {
        background-color: #1E293B;
    }
    div[data-testid="stSidebarContent"] {
        background-color: #1E293B;
    }
    div[data-testid="stFileUploader"] {
        background-color: #1E293B;
        padding: 16px;
        border-radius: 8px;
    }
    .stButton button {
        background-color: #2563EB;
        color: white;
        border: none;
    }
    .stButton button:hover {
        background-color: #1D4ED8;
    }
    .stButton button:disabled {
        background-color: #64748B;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header">🧹 NotebookLM Watermark Remover</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subheader">Upload PDF, PPTX, or image files to remove NotebookLM watermarks</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        search_margin_x = st.slider(
            "Search Margin X (px)",
            min_value=100,
            max_value=500,
            value=300,
            step=10,
            help="Width of search area from right edge"
        )
        
        search_margin_y = st.slider(
            "Search Margin Y (px)",
            min_value=30,
            max_value=150,
            value=65,
            step=5,
            help="Height of search area from bottom edge"
        )
        
        pixel_threshold = st.slider(
            "Pixel Threshold",
            min_value=10,
            max_value=50,
            value=30,
            step=5,
            help="Sensitivity for watermark detection"
        )
        
        pdf_dpi_scale = st.slider(
            "PDF DPI Scale",
            min_value=1.0,
            max_value=5.0,
            value=3.0,
            step=0.5,
            help="Higher = better quality but slower"
        )
        
        inpaint_radius = st.slider(
            "Inpaint Radius",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            help="Radius for inpainting algorithm"
        )
        
        watermark_padding = st.slider(
            "Watermark Padding (px)",
            min_value=0,
            max_value=20,
            value=8,
            step=1,
            help="Extra padding around detected watermark"
        )
        
        min_component_area = st.slider(
            "Min Component Area",
            min_value=100,
            max_value=500,
            value=200,
            step=50,
            help="Minimum area for watermark component"
        )
        
        min_watermark_area = st.slider(
            "Min Watermark Area",
            min_value=400,
            max_value=2000,
            value=800,
            step=100,
            help="Minimum total watermark area"
        )
        
        preview_mode = st.checkbox(
            "Preview Mode",
            value=False,
            help="Process only first page (faster)"
        )
        
        output_format = st.selectbox(
            "Output Format",
            options=["Same as input", "PDF only", "PNG only"],
            index=0,
            help="Output file format"
        )

        st.markdown("---")
        
        reset_defaults = st.button("🔄 Reset to Defaults", type="secondary")
        if reset_defaults:
            st.rerun()

    st.markdown("### 📁 Upload Files")
    st.markdown("Supported: PDF, PPTX, PNG, JPG, JPEG, WEBP")

    uploaded_files = st.file_uploader(
        "Drop files here or click to select",
        type=['pdf', 'pptx', 'png', 'jpg', 'jpeg', 'webp'],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload multiple files at once"
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) uploaded:**")
        
        cols = st.columns(min(len(uploaded_files), 4))
        for i, f in enumerate(uploaded_files):
            ext = os.path.splitext(f.name)[1].lower()
            icon = get_file_icon(ext)
            with cols[i % 4]:
                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size: 24px; text-align: center;">{icon}</div>
                    <div style="font-size: 12px; color: #94A3B8; text-align: center; word-break: break-all;">{f.name}</div>
                    <div style="font-size: 11px; color: #64748B; text-align: center;">{f.size / 1024:.1f} KB</div>
                </div>
                """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        process_button = st.button(
            "🚀 Process Files",
            disabled=len(uploaded_files) == 0,
            type="primary",
            use_container_width=True
        )

    with col2:
        clear_button = st.button(
            "🗑️ Clear All",
            disabled=len(uploaded_files) == 0,
            type="secondary",
            use_container_width=True
        )

    if clear_button:
        st.rerun()

    results = []
    progress_bar = None
    status_text = None

    if process_button and uploaded_files:
        config = WatermarkConfig(
            search_margin_x=search_margin_x,
            search_margin_y=search_margin_y,
            pixel_threshold=pixel_threshold,
            pdf_dpi_scale=pdf_dpi_scale,
            inpaint_radius=inpaint_radius,
            watermark_padding=watermark_padding,
            min_component_area=min_component_area,
            min_watermark_area=min_watermark_area,
        )
        remover = WatermarkRemover(config)

        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, uploaded_file in enumerate(uploaded_files):
            ext = os.path.splitext(uploaded_file.name)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                results.append({
                    'name': uploaded_file.name,
                    'status': 'error',
                    'message': 'Unsupported file type',
                    'data': None,
                })
                continue

            status_text.markdown(f"**Processing {i+1}/{len(uploaded_files)}:** `{uploaded_file.name}`")
            progress_bar.progress((i) / len(uploaded_files))

            try:
                file_bytes = uploaded_file.read()
                output_ext = ext
                if output_format == "PDF only" and ext in ['.pdf', '.pptx']:
                    output_ext = '.pdf'
                elif output_format == "PNG only":
                    output_ext = '.png'

                result_bytes, status_msg = remover.process_file(file_bytes, ext, preview_mode)

                if result_bytes is not None:
                    base_name = os.path.splitext(uploaded_file.name)[0]
                    output_name = f"{base_name}_cleaned{output_ext}"
                    results.append({
                        'name': output_name,
                        'original_name': uploaded_file.name,
                        'status': 'success',
                        'message': status_msg,
                        'data': result_bytes,
                        'ext': output_ext,
                    })
                else:
                    results.append({
                        'name': uploaded_file.name,
                        'original_name': uploaded_file.name,
                        'status': 'error',
                        'message': status_msg,
                        'data': None,
                    })

            except Exception as e:
                results.append({
                    'name': uploaded_file.name,
                    'original_name': uploaded_file.name,
                    'status': 'error',
                    'message': str(e),
                    'data': None,
                })

        progress_bar.progress(100)
        status_text.markdown("✅ **Processing complete!**")

    st.markdown("---")
    st.markdown("### 📋 Results")

    if not results:
        st.info("Upload files and click 'Process Files' to see results here.")
    else:
        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = sum(1 for r in results if r['status'] == 'error')
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Files", len(results))
        with col2:
            st.metric("✅ Successful", success_count)
        with col3:
            st.metric("❌ Failed", error_count)

        st.markdown("")

        for result in results:
            if result['status'] == 'success':
                ext = result.get('ext', os.path.splitext(result['name'])[1].lower())
                icon = get_file_icon(ext)
                
                c1, c2, c3 = st.columns([3, 2, 1])
                with c1:
                    st.markdown(f"**{icon} {result['name']}**")
                with c2:
                    st.markdown(f"<span class='success-text'>✓ {result['message']}</span>", unsafe_allow_html=True)
                with c3:
                    st.download_button(
                        "📥 Download",
                        data=result['data'],
                        file_name=result['name'],
                        mime='application/octet-stream',
                        key=f"dl_{result['name']}",
                        use_container_width=True
                    )
            else:
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**⚠️ {result['name']}**")
                with c2:
                    st.markdown(f"<span class='error-text'>✗ {result['message']}</span>", unsafe_allow_html=True)
            st.markdown("")

        if success_count > 0:
            with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_zip:
                with zipfile.ZipFile(tmp_zip.name, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for r in results:
                        if r['status'] == 'success' and r.get('data'):
                            zf.writestr(r['name'], r['data'])
                tmp_zip_path = tmp_zip.name

            with open(tmp_zip_path, 'rb') as f:
                zip_data = f.read()
            os.unlink(tmp_zip_path)

            st.download_button(
                "📦 Download All as ZIP",
                data=zip_data,
                file_name=f"cleaned_files_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime='application/zip',
                type="primary"
            )

    with st.expander("📖 Instructions"):
        st.markdown("""
        ### How to Use
        
        1. **Upload Files**: Drag and drop or click to select PDF, PPTX, or image files
        2. **Configure Options**: Adjust search area, thresholds, and other settings in the sidebar
        3. **Process**: Click "Process Files" to remove watermarks
        4. **Download**: Download individually or all as ZIP
        
        ### Configuration Tips
        
        - **Search Margin**: Increase if watermark is not detected (larger search area)
        - **Pixel Threshold**: Decrease for fainter watermarks, increase for noisy backgrounds
        - **Preview Mode**: Check for faster testing before processing all pages
        
        ### Supported Formats
        
        - PDF (.pdf)
        - PowerPoint (.pptx)
        - Images (.png, .jpg, .jpeg, .webp)
        """)

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #64748B; font-size: 12px;'>"
        "NotebookLM Watermark Remover | Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()