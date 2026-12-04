# 🔍 Milestone 07: Gemini Defect Labelling

This milestone covers the backend step that sends each detected rooftop to Google's Gemini model and records the defects it sees. It runs from the CLI as `label-defects` (`backend/src/defects.py`) and its results reach the dashboard through the imported GeoJSON file.

---

## 🔒 1. Privacy: roof crops leave your machine

`label-defects` uploads image crops to Google's Gemini API. Nothing else in this workspace sends imagery off the machine. For that reason the step:

*   runs only when you invoke it, never as part of `predict` or training;
*   sends at most `--max_roofs` crops per run (default 25), largest roofs first, and prints how many it will send and which model it will use before the first request;
*   reads the key from the environment or `backend/.env` only, never prints or logs it, never writes it to an output file, and stops before building any crop when it is missing. `backend/.env` is ignored by git; `backend/.env.example` shows the two variable names.

Do not run it on imagery you are not allowed to share with a third party.

---

## 🌊 2. Pipeline

```
predict output (GeoJSON with pixel_ring) ──┐
                                           ├─> [ pick roofs ] ─> [ crop + upscale ] ─> [ Gemini ] ─> [ validate ] ─> GeoJSON with defects
source image ──────────────────────────────┘
```

1.  **Read and check the input.** The GeoJSON must carry `rooftop_meta` and a `pixel_ring` on every roof, which `predict` writes. The source image must have the same width and height as `rooftop_meta`, so crops always come from the image the roofs were traced on.
2.  **Pick roofs.** A roof's properties decide what a run does with it:

    | State in properties | Meaning | Run without `--force` |
    |---|---|---|
    | no `defects` key | never sent | sent, if within the cap |
    | `defects` list present | labelled | skipped |
    | `defect_status: failed` | the call or the answer check failed | sent again |
    | `defect_status: too_small` | shorter than 32 pixels on a side | skipped |

    Roofs are taken largest `area_px` first. `--force` sends every roof again.
3.  **Crop.** Each roof is cut out with a margin of 25% of its longer side around its bounding box, then enlarged so the short side is at least 512 pixels. At 7.5 cm per pixel a house roof is about 150 pixels across, so the enlargement is what gives the model enough detail to look at.
4.  **Ask Gemini.** The call goes through the `google-genai` SDK with a JSON response schema. The model comes from `--model`, then `GEMINI_MODEL`, then the built-in default; model names change, so check Google's models page when a name stops working.
5.  **Check the answer.** A defect whose category is outside the configured list, or whose severity is not low, medium or high, makes that roof `failed`. A failure on one roof is recorded and the run moves on.
6.  **Save as it goes.** The output file is rewritten after every roof, so an interrupted run keeps its progress. The write goes to a temporary file that then replaces the output, so an interruption never leaves a half-written file. To resume, run the command again with the output file as `--geojson`: roofs that already have labels are skipped and failed roofs are sent again.

---

## 🏷️ 3. Categories and result fields

Default categories: `cracked_or_broken`, `missing_section`, `rust_or_corrosion`, `moss_or_vegetation`, `staining_or_ponding`, `debris`, `tarp_or_patch`, `none`. `--categories a,b,c` replaces the list.

On success a roof gains:

*   `defects`: a list of `{category, severity, note}`, empty when Gemini sees none;
*   `defect_summary`: one sentence from the model;
*   `defect_model`: the model name that answered.

On failure or skip it gains `defect_status` (`failed` or `too_small`) instead.

---

## ⌨️ 4. Usage

```bash
cd backend
cp .env.example .env        # then put your own key after GEMINI_API_KEY=
uv run src/main.py label-defects --geojson output/output_boundaries.geojson --image_path <image that predict ran on> --max_roofs 3
```

The labelled file is written next to the input as `<name>_defects.geojson` unless `--output` says otherwise. Open it in the dashboard with **Import GeoJSON from backend**; the selected-roof panel lists each roof's defects and the statistics show how many roofs have any.
