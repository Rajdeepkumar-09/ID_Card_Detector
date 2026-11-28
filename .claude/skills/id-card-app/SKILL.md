---
name: id-card-app
description: Work on app.py, the Streamlit UI for ID card verification (upload card, fill form, view bounding boxes, confidences, comparison table and JSON report). Use when running, changing, styling, debugging or testing the Streamlit app for Aadhaar, PAN or driving licence verification.
---

# ID card verification app (`app.py`)

A Streamlit front end for `verification.py`. All detection, OCR, rules and decisions live in
`verification.py` (see the `id-card-verification` skill). Keep `app.py` to UI only: don't duplicate
rules here; import them.

## Run

```powershell
.\venv-gpu\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501. The first Verify takes 10–20 s while YOLO and EasyOCR load. After
that the `IDCardVerifier` is cached by `@st.cache_resource` (`load_verifier(conf)`), with one
instance per confidence threshold.

In VS Code, select the interpreter `C:\id_card\venv-gpu\python.exe`, then run the command above in
the terminal. For F5, use a `debugpy` launch config with `"module": "streamlit"` and `"args": ["run", "app.py"]`.

## Layout

- **Sidebar:** detection confidence slider (default 0.35), "Show rejected boxes" toggle, "Auto-fix
  orientation" toggle (default on), model info, and a "Field rules" expander.
- **Document type** (`st.segmented_control`, key `doc_type`): Aadhaar / PAN / Driving licence. It
  switches which form is shown (`FORM_FIELDS[doc]`).
- **Left column:** file uploader, "Rotate before checking" (key `manual_rotation`; 0/90/180/270
  clockwise, the manual fallback) and a rotated preview.
- **Right column:** `st.form("form_<doc>")` with one widget per field (`form_input`):
  - text inputs with `max_chars` for names and IDs
  - selectboxes for gender, blood group and state
  - a multiselect for vehicle classes
  - a text area for the address

  Widget keys are `<doc>_<field>`.
- **On Verify:** `verifier.process(bytes, form, expected_doc_type=doc, auto_orient=..., manual_rotation=...)`.
  The result is stored in `st.session_state["result"]` as `{"report", "image", "name"}`, so it survives reruns.
- **Results:**
  - decision banner (`DECISION_UI`), with warnings below it ("Orientation auto-fixed …" is shown as info)
  - metrics row
  - annotated image (on the orientation-corrected image, with a caption of the fixes applied), plus a hint to use manual rotation when the orientation is uncertain, and a PNG download
  - "Form vs card" table
  - "Extracted fields" table (raw OCR, corrections, rule errors)
  - "All detections" table (class, confidence, xyxy box, used / rejected reason)
  - JSON report with a download button

Box colours (`IDCardVerifier.annotate`): green = match, orange = partial / low confidence,
red = mismatch / invalid, grey = rejected box, dark blue = card box, purple = graphic (photo, logo, emblem), light blue = text field not compared with the form.

## Conventions

- Follow the bundled Streamlit guidance (`venv-gpu/Lib/site-packages/streamlit/.agents/skills/developing-with-streamlit/`):
  - `width="stretch"`, never `use_container_width`
  - Material icons
  - `alt=` on images and dataframes
  - `title=` on alerts
  - sentence-case labels
- Use native widgets; no custom CSS/HTML unless asked.
- Heavy work only happens on submit (inside the `if submitted:` block); the result views just render `session_state`.

## Testing a change

1. **Headless + agent API**, for widgets and the no-image path:
   ```powershell
   .\venv-gpu\Scripts\streamlit.exe run app.py --server.headless=true --server.address=127.0.0.1 --server.port=8765 --server.enableAgentApi=true
   ```
   POST JSON to `http://127.0.0.1:8765/_stcore/agent/interact`:
   - `{}` creates a session.
   - Then send `{"session_id": ..., "widget_state": {"doc_type": "Driving licence"}}`; values are the displayed labels.
   - Submit with `{"trigger": {"key": "FormSubmitter:form_dl-Verify"}}`.
   - Send non-ASCII labels such as `180° clockwise` from Python (`urllib`) as UTF-8, not from bash `curl`.
   - The agent API cannot upload files.
2. **AppTest**, for the results view: run `verifier.process(...)` on a real image, put the result into
   `at.session_state["result"]`, then `at.run()`. Check for no `at.exception`, and inspect `at.success` / `at.warning` / `at.info`, `at.metric` and `at.dataframe`. Use `AppTest.from_file(r"C:/id_card/app.py", default_timeout=120)`.
3. Check the server console for deprecation warnings, then stop the server (on Windows: find the PID listening on the port and `Stop-Process` it).
4. File upload and the drawn boxes can only be checked in a real browser.
