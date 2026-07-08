"""
hawker_assistant.py — a tiny local AI assistant for hawkers, powered by Gemma 4 (via Ollama)
Now with voice input (speech-to-text via faster-whisper), a live sales table,
AND 4 quick-select menu items with fixed prices for one-tap sale logging.

WHAT IT DOES
  Quick way (recommended for your regular items):
    Go to the "🔢 Quick Sale" tab, pick one of your 4 menu items, set the
    quantity, and tap "Add Sale" — price is filled in automatically.

  Flexible way (for anything not on your fixed menu):
    Type OR speak a sentence describing a sale, e.g.:
      "sold 3 laksa at 5 ringgit each"
    Gemma 4 extracts the item, quantity, and price, saves it to sales.csv.
    If the item name matches one of your 4 menu items, the set price is
    used automatically even if you didn't mention a price.

  Either way, everything shows up in the live-updating table + running total.

RUN IT
  1) ollama pull gemma4:e2b
  2) pip install gradio ollama faster-whisper
  3) MENU is already set to: Nasi Lemak RM5, Laksa RM6, Chicken Rice RM8, Mee Goreng RM7.
     Edit the MENU dict below any time your items or prices change.
  4) python hawker_assistant.py
  5) open the local URL it prints (usually http://127.0.0.1:7862)
"""

import csv
import json
from datetime import date
from pathlib import Path

import gradio as gr
import ollama
from faster_whisper import WhisperModel

MODEL = "gemma4:e2b"            # swap for gemma4:e4b / 12b / 26b if your machine can handle it
WHISPER_MODEL = "base"          # tiny / base / small — base is a good balance of speed vs accuracy
CSV_PATH = Path("sales.csv")

# ── Your 4 set menu items and their fixed prices (edit these to match your stall) ──
MENU = {
    "Nasi Lemak": 5.00,
    "Laksa": 6.00,
    "Chicken Rice": 8.00,
    "Mee Goreng": 7.00,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_sale",
            "description": "Record a hawker sale with item name, quantity sold, and price per unit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item": {"type": "string", "description": "Name of the food/item sold"},
                    "quantity": {"type": "number", "description": "How many units were sold"},
                    "unit_price": {"type": "number", "description": "Price per unit in MYR, if mentioned"},
                },
                "required": ["item", "quantity"],
            },
        },
    }
]

_menu_lines = "\n".join(f"- {name}: RM{price:.2f} each" for name, price in MENU.items())
SYSTEM_PROMPT = (
    "You are a helpful assistant for a Malaysian hawker stall. "
    "When the user describes a sale, call the record_sale tool with the item, "
    "quantity, and unit price if given. Be concise.\n\n"
    "This stall has a fixed menu of these items with set prices:\n"
    f"{_menu_lines}\n"
    "If the user's item matches one of these (even loosely, e.g. plural forms "
    "or minor spelling differences), use that exact menu item name and you may "
    "omit unit_price since the set price will be applied automatically."
)

# ── Load Whisper once at startup ──────────────────────────────────────────────
print("Loading speech-to-text model (first run downloads it, later runs are instant)...")
_whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
print("Speech-to-text ready.")


def _ensure_csv() -> None:
    if not CSV_PATH.exists():
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["date", "item", "quantity", "unit_price", "total"])


def _match_menu_item(item_name: str) -> str | None:
    """Case-insensitive fuzzy-ish match of a free-text item name to a MENU key."""
    if not item_name:
        return None
    name_lower = item_name.strip().lower()
    for menu_name in MENU:
        if menu_name.lower() == name_lower:
            return menu_name
    # loose match: menu name contained in item, or vice versa (handles plurals etc.)
    for menu_name in MENU:
        if menu_name.lower() in name_lower or name_lower in menu_name.lower():
            return menu_name
    return None


def _append_sale(item: str, quantity: float, unit_price: float | None) -> float | None:
    total = round(quantity * unit_price, 2) if unit_price is not None else None
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([date.today().isoformat(), item, quantity, unit_price, total])
    return total


def _today_rows() -> list[dict]:
    """All of today's rows from the CSV, most recent last."""
    if not CSV_PATH.exists():
        return []
    today = date.today().isoformat()
    with CSV_PATH.open(encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["date"] == today]


def _today_total() -> float:
    return sum(float(r["total"]) for r in _today_rows() if r["total"])


def _sales_table_data() -> list[list]:
    """Rows formatted for the gr.Dataframe: Item, Qty, Unit Price, Total."""
    rows = _today_rows()
    return [
        [
            r["item"],
            float(r["quantity"]),
            f"RM{float(r['unit_price']):.2f}" if r["unit_price"] else "—",
            f"RM{float(r['total']):.2f}" if r["total"] else "—",
        ]
        for r in reversed(rows)   # newest first
    ]


def transcribe_audio(audio_path: str | None) -> str:
    """Convert a recorded/uploaded audio clip into text using Whisper."""
    if not audio_path:
        return ""
    try:
        segments, _info = _whisper.transcribe(audio_path, beam_size=5, vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception as exc:
        print(f"[STT ERROR] {exc}")
        return ""


def quick_sale(item_name: str, quantity: float):
    """One-tap sale logging for a fixed MENU item — no AI call needed."""
    if not item_name:
        return "Please choose a menu item.", "", _sales_table_data()
    if quantity is None or quantity <= 0:
        return "Please enter a quantity greater than 0.", "", _sales_table_data()

    unit_price = MENU[item_name]
    total = _append_sale(item_name, float(quantity), unit_price)

    confirmation = f"✅ Recorded: {quantity:g} × {item_name} (RM{unit_price:.2f} each) → RM{total:.2f}"
    summary = f"📊 Today's total so far: RM{_today_total():.2f}"
    return confirmation, summary, _sales_table_data()


def process_sale(text: str):
    """Returns: (result_message, running_total_message, sales_table_rows)"""
    if not text or not text.strip():
        return "Please type or say what you sold.", "", _sales_table_data()

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            tools=TOOLS,
        )
    except Exception as exc:
        return f"⚠️ Could not reach Ollama: {exc}", "", _sales_table_data()

    msg = response.get("message", {})
    tool_calls = msg.get("tool_calls") or []

    if not tool_calls:
        reply = (msg.get("content") or "").strip()
        return f"Didn't catch a sale in that. Gemma said: {reply}", "", _sales_table_data()

    args = tool_calls[0].get("function", {}).get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}

    item = args.get("item", "item")
    quantity = float(args.get("quantity", 1))
    unit_price = args.get("unit_price")
    unit_price = float(unit_price) if unit_price is not None else None

    # If Gemma didn't give (or slightly renamed) an item, snap to a set menu
    # item + its fixed price whenever we can find a match.
    menu_match = _match_menu_item(item)
    if menu_match:
        item = menu_match
        if unit_price is None:
            unit_price = MENU[menu_match]

    total = _append_sale(item, quantity, unit_price)

    price_str = f"RM{unit_price:.2f} each" if unit_price is not None else "no price given"
    line_str = f"RM{total:.2f}" if total is not None else "—"
    confirmation = f"Recorded: {quantity:g} × {item} ({price_str}) → {line_str}"
    summary = f"Today's total so far: RM{_today_total():.2f}"

    return confirmation, summary, _sales_table_data()


def process_voice_sale(audio_path: str | None):
    """Transcribe the recording, then run it through the same sale pipeline as text."""
    transcript = transcribe_audio(audio_path)
    if not transcript:
        return "", "⚠️ Could not understand the recording. Try again.", "", _sales_table_data()
    confirmation, summary, table = process_sale(transcript)
    return transcript, confirmation, summary, table


def build_ui() -> gr.Blocks:
    menu_names = list(MENU.keys())

    with gr.Blocks(title="HawkerTracker") as demo:
        gr.Markdown(
            "## Hawker Sales Assistant\n"
            "Use **Quick Sale** for your 4 set menu items (fastest, one tap), "
            "or **Type/Voice** for anything else — Gemma will figure out the item, "
            "quantity, and price for you."
        )

        with gr.Tab("🔢 Quick Sale"):
            gr.Markdown("### Set Menu Items")
            menu_display = "\n".join(f"- **{name}** — RM{price:.2f}" for name, price in MENU.items())
            gr.Markdown(menu_display)

            quick_item = gr.Radio(choices=menu_names, label="Item", value=menu_names[0])
            quick_qty = gr.Number(label="Quantity", value=1, precision=0, minimum=1)
            quick_btn = gr.Button("Add Sale", variant="primary")
            quick_out = gr.Textbox(label="Result", interactive=False)
            quick_total_box = gr.Textbox(label="Running Total", interactive=False)

        with gr.Tab("⌨️ Type"):
            inp = gr.Textbox(label="What did you sell?", placeholder="e.g. sold 3 laksa at 5 ringgit each")
            btn = gr.Button("Record Sale", variant="primary")
            out = gr.Textbox(label="Result", interactive=False)
            total_box = gr.Textbox(label="Running Total", interactive=False)

        with gr.Tab("🎤 Voice"):
            gr.Markdown("Tap to record, say your sale, then tap **Process Voice**.")
            audio_in = gr.Audio(label="Record", sources=["microphone", "upload"], type="filepath")
            voice_btn = gr.Button("Process Voice", variant="primary")
            voice_transcript = gr.Textbox(label="What you said", interactive=False)
            voice_out = gr.Textbox(label="Result", interactive=False)
            voice_total_box = gr.Textbox(label="Running Total", interactive=False)

        gr.Markdown("### Today's Sales")
        sales_table = gr.Dataframe(
            headers=["Item", "Qty", "Unit Price", "Total"],
            datatype=["str", "number", "str", "str"],
            interactive=False,
            wrap=True,
        )

        # ── Wiring: every action also refreshes the shared live sales table ──
        quick_btn.click(
            fn=quick_sale,
            inputs=[quick_item, quick_qty],
            outputs=[quick_out, quick_total_box, sales_table],
        )

        btn.click(fn=process_sale, inputs=inp, outputs=[out, total_box, sales_table])
        inp.submit(fn=process_sale, inputs=inp, outputs=[out, total_box, sales_table])

        voice_btn.click(
            fn=process_voice_sale,
            inputs=audio_in,
            outputs=[voice_transcript, voice_out, voice_total_box, sales_table],
        )

        # Populate the table as soon as the page loads (in case sales already exist)
        demo.load(fn=_sales_table_data, inputs=None, outputs=sales_table)

    return demo


if __name__ == "__main__":
    _ensure_csv()
    build_ui().launch(server_name="0.0.0.0", server_port=7863)