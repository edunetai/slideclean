# NotebookLM Watermark Remover - Streamlit Application

## 1. Project Overview

- **Project name**: NotebookLM Watermark Remover Web UI
- **Type**: Streamlit web application
- **Core functionality**: Upload multiple files (PDF, PPTX, images), configure watermark removal options, process files, and download cleaned results
- **Target users**: Users who want to remove NotebookLM watermarks from their documents and presentations

## 2. UI/UX Specification

### Layout Structure

- **Page config**: Wide mode, titled "NotebookLM Watermark Remover"
- **Sections**:
  1. **Header**: App title with brief description and supported formats
  2. **File Upload Section**: Multi-file uploader
  3. **Configuration Panel**: Sidebar with processing options
  4. **Process Section**: Action button with progress indicator
  5. **Results Section**: Processed files with preview and download buttons

### Responsive Design
- Single column layout for all screen sizes
- Cards for each uploaded file
- Sticky configuration panel in sidebar

### Visual Design

**Color Palette**:
- Primary: `#2563EB` (blue-600)
- Secondary: `#64748B` (slate-500)
- Background: `#0F172A` (slate-900)
- Card background: `#1E293B` (slate-800)
- Text primary: `#F1F5F9` (slate-100)
- Text secondary: `#94A3B8` (slate-400)
- Success: `#22C55E` (green-500)
- Error: `#EF4444` (red-500)
- Warning: `#F59E0B` (amber-500)

**Typography**:
- Font: System default (sans-serif)
- Title: 28px, bold
- Section headers: 20px, semibold
- Body: 14px, regular
- Small text: 12px

**Spacing**:
- Section padding: 20px
- Card padding: 16px
- Element gap: 12px

### Components

1. **File Uploader**
   - Multiple file selection enabled
   - Accepts: .pdf, .pptx, .png, .jpg, .jpeg, .webp
   - Shows file count after upload

2. **Configuration Widgets (Sidebar)**
   - Search Margin X (slider): 100-500, default 300
   - Search Margin Y (slider): 30-150, default 65
   - Pixel Threshold (slider): 10-50, default 30
   - PDF DPI Scale (slider): 1.0-5.0, step 0.5, default 3.0
   - Inpaint Radius (slider): 1-10, default 5
   - Watermark Padding (slider): 0-20, default 8
   - Min Component Area (slider): 100-500, default 200
   - Min Watermark Area (slider): 400-2000, default 800
   - Preview Mode (checkbox): Process only first page
   - Output Format (dropdown): Same as input, PDF only, PNG only

3. **Process Button**
   - Primary blue button
   - Disabled when no files uploaded

4. **Progress Indicator**
   - Progress bar during processing
   - Status text showing current file

5. **Results Cards**
   - File name, status (success/failed), preview thumbnail
   - Download button for each processed file
   - Error message for failed files

6. **Instructions**
   - Collapsible expander with usage guide

## 3. Functionality Specification

### Core Features

1. **Multi-file Upload**
   - Accept drag-drop or click to select
   - Validate file types on upload
   - Show file list with icons by type
   - Allow removing individual files

2. **Configuration**
   - All options adjustable via sidebar
   - Real-time config display (compact)
   - Reset to defaults button

3. **Processing**
   - Process all uploaded files sequentially
   - Show individual file progress
   - Handle errors gracefully per file
   - Generate unique output filenames

4. **Results Display**
   - Show success/failure per file
   - Image preview for image outputs
   - Individual download buttons
   - Download all as ZIP option

### User Interactions

- Upload files → See file list → Configure options → Click Process → View progress → Download results

### Error Handling

- Invalid file type: Show warning, skip file
- Processing failure: Show error message, allow retry
- Empty output: Show warning, suggest adjusting config

## 4. Acceptance Criteria

- [ ] Can upload multiple PDF, PPTX, and image files at once
- [ ] Configuration widgets work (sliders, checkboxes, dropdown)
- [ ] Progress indicator shows during processing
- [ ] Results show success/failure for each file
- [ ] Each processed file can be downloaded individually
- [ ] Errors are displayed clearly without crashing
- [ ] UI is clean, responsive, and user-friendly
- [ ] Instructions are clear and accessible