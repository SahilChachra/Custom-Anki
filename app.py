import os
import json
import uuid
import re
import logging
from datetime import datetime, timedelta, timezone

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import openai as openai_lib
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

SECTIONS_FILE = os.path.join(DATA_DIR, 'sections.json')

# Provider defaults: default model and env-var name per provider
PROVIDER_DEFAULTS = {
    'anthropic':  {'model': 'claude-opus-4-6',           'env_key': 'ANTHROPIC_API_KEY'},
    'openai':     {'model': 'gpt-4.1-mini',                    'env_key': 'OPENAI_API_KEY'},
    'openrouter': {'model': 'qwen/qwen3.5-flash-02-23', 'env_key': 'OPENROUTER_API_KEY'},
}

_runtime_config = {'provider': '', 'api_key': '', 'model': ''}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_llm_config():
    provider = _runtime_config['provider'] or 'anthropic'
    api_key  = _runtime_config['api_key']
    model    = _runtime_config['model']
    defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS['openai'])
    if not api_key:
        api_key = os.environ.get(defaults['env_key'], '')
    if not model:
        model = defaults['model']
    return provider, api_key, model


def call_llm(messages, max_tokens=4096):
    """Unified LLM call — routes to the configured provider."""
    provider, api_key, model = get_llm_config()
    if not api_key:
        raise RuntimeError("No API key configured. Open Settings (\u2699) to add one.")

    logging.info(f"LLM call → provider={provider} model={model} max_tokens={max_tokens}")

    if provider == 'anthropic':
        if not ANTHROPIC_AVAILABLE:
            raise RuntimeError("anthropic package not installed. Run: pip install anthropic")
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(model=model, max_tokens=max_tokens, messages=messages)
        result = resp.content[0].text.strip()

    elif provider in ('openai', 'openrouter'):
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed. Run: pip install openai")
        kwargs = {'api_key': api_key}
        if provider == 'openrouter':
            kwargs['base_url'] = 'https://openrouter.ai/api/v1'
            kwargs['default_headers'] = {'Authorization': f'Bearer {api_key}'}
        client = openai_lib.OpenAI(**kwargs)
        resp = client.chat.completions.create(model=model, max_tokens=max_tokens, messages=messages)
        result = resp.choices[0].message.content.strip()

    else:
        raise RuntimeError(f"Unknown provider: {provider}")

    logging.info(f"LLM response received ({len(result)} chars)")
    return result


# ─── Data helpers ──────────────────────────────────────────────────────────────

def load_sections():
    if os.path.exists(SECTIONS_FILE):
        with open(SECTIONS_FILE, 'r') as f:
            return json.load(f)
    return []


def save_sections(sections):
    with open(SECTIONS_FILE, 'w') as f:
        json.dump(sections, f, indent=2)


def get_cards_file(section_id):
    return os.path.join(DATA_DIR, f'{section_id}_cards.json')


def load_cards(section_id):
    path = get_cards_file(section_id)
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return []


def save_cards(section_id, cards):
    path = get_cards_file(section_id)
    with open(path, 'w') as f:
        json.dump(cards, f, indent=2)


# ─── SM-2 ──────────────────────────────────────────────────────────────────────

def sm2(card, quality):
    """SM-2 spaced repetition. quality: 0=again, 1=hard, 2=good, 3=easy"""
    ease     = card.get('ease_factor', 2.5)
    interval = card.get('interval', 1)
    reps     = card.get('repetitions', 0)

    if quality >= 2:
        if reps == 0:
            interval = 1
        elif reps == 1:
            interval = 6
        else:
            interval = round(interval * ease)
        reps += 1
        ease = ease + (0.1 - (3 - quality) * (0.08 + (3 - quality) * 0.02))
        ease = max(1.3, ease)
    else:
        reps = 0
        interval = 1

    next_review = (datetime.now(timezone.utc) + timedelta(days=interval)).isoformat()

    return {
        **card,
        'ease_factor':   round(ease, 2),
        'interval':      interval,
        'repetitions':   reps,
        'next_review':   next_review,
        'last_reviewed': utcnow(),
    }


# ─── LLM helpers ───────────────────────────────────────────────────────────────

PAGES_PER_CHUNK = 5   # pages grouped per LLM call


def extract_pages_from_pdf(pdf_path):
    """Return list of (page_num, text) tuples, one per page."""
    if not PYMUPDF_AVAILABLE:
        raise RuntimeError("PyMuPDF not installed. Run: pip install PyMuPDF")
    doc = fitz.open(pdf_path)
    pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]
    doc.close()
    logging.info(f"PDF has {len(pages)} pages")
    return pages


def _parse_json_cards(raw: str) -> list:
    """Extract and parse a JSON array from LLM output, tolerating common issues."""
    # Strip <think>...</think> blocks (Qwen3 and other reasoning models)
    cleaned = re.sub(r'<think>[\s\S]*?</think>', '', raw, flags=re.IGNORECASE).strip()
    # Strip markdown code fences
    cleaned = re.sub(r'```(?:json)?\s*', '', cleaned).strip()
    match = re.search(r'\[[\s\S]*\]', cleaned)
    text = match.group() if match else cleaned
    # Remove trailing commas before ] or } (common LLM mistake)
    text = re.sub(r',\s*([\]}])', r'\1', text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        logging.error(f"JSON parse failed: {e}\nCleaned output (first 500 chars):\n{text[:500]}")
        raise ValueError(f"LLM returned invalid JSON: {e}") from e


def _flashcard_prompt(chunk_text: str, section_name: str, page_range: str) -> str:
    return f"""You are creating study flashcards for the topic: "{section_name}" (pages {page_range}).

Based on the following content, generate high-quality flashcards covering all key ideas. Focus on:
- Key concepts and definitions
- Important relationships and mechanisms
- Facts worth memorizing
- Cause-and-effect relationships
- Code if present

For each flashcard answer:
- Write a DETAILED answer that fully explains the concept — enough to revise from without needing the source material
- Include the why/how, not just the what
- Add relevant examples, numbers, formulas, or comparisons from the content where applicable
- Use bullet points or short paragraphs if the concept has multiple parts
- Aim for 3–8 sentences or equivalent structured content per answer

Content:
{chunk_text}

Return ONLY a valid JSON array. Each object must have "question" and "answer" fields. No markdown, no explanation, just the JSON array.

Example format:
[
  {{"question": "What is X?", "answer": "X is ... [detailed explanation with context, examples, and key details]"}},
  {{"question": "How does Y work?", "answer": "Y works by ... [step-by-step or structured explanation]"}}
]"""


def generate_flashcards_from_pdf(pdf_path: str, section_name: str) -> list:
    """Process PDF page-by-page in chunks, generate cards per chunk, return combined list."""
    pages = extract_pages_from_pdf(pdf_path)
    total_pages = len(pages)
    all_cards = []
    chunk_errors = []

    for chunk_start in range(0, total_pages, PAGES_PER_CHUNK):
        chunk_pages = pages[chunk_start: chunk_start + PAGES_PER_CHUNK]
        page_nums = [p[0] for p in chunk_pages]
        page_range = f"{page_nums[0]}–{page_nums[-1]}"

        chunk_text = "\n\n".join(
            f"[Page {num}]\n{text.strip()}" for num, text in chunk_pages if text.strip()
        )
        if not chunk_text.strip():
            logging.info(f"Chunk pages {page_range}: empty, skipping")
            continue

        # Cap chunk size to avoid token overflow
        if len(chunk_text) > 12000:
            chunk_text = chunk_text[:12000] + "\n\n[Truncated...]"

        logging.info(f"Processing chunk pages {page_range} ({len(chunk_text)} chars)")
        try:
            content = call_llm(
                [{"role": "user", "content": _flashcard_prompt(chunk_text, section_name, page_range)}],
                max_tokens=8912,
            )
            cards = _parse_json_cards(content)
            logging.info(f"  → {len(cards)} cards from pages {page_range}")
            all_cards.extend(cards)
        except Exception as e:
            logging.error(f"Chunk pages {page_range} failed: {e}")
            chunk_errors.append(f"pages {page_range}: {e}")

    logging.info(f"Total cards generated: {len(all_cards)} from {total_pages} pages "
                 f"({len(chunk_errors)} chunk(s) failed)")

    if not all_cards and chunk_errors:
        # All chunks failed — surface the first error so the user knows why
        raise RuntimeError(f"All chunks failed. First error — {chunk_errors[0]}")

    return all_cards


def generate_answer_for_question(question, section_name):
    return call_llm([{
        "role": "user",
        "content": (
            f"Topic: {section_name}\n\n"
            f"Write a detailed flashcard answer for this question:\n\n"
            f"Q: {question}\n\n"
            f"Requirements:\n"
            f"- Fully explain the concept — enough to revise from without needing other material\n"
            f"- Include the why/how, not just the what\n"
            f"- Add examples, numbers, or comparisons where relevant\n"
            f"- Use bullet points or short paragraphs if the answer has multiple parts\n"
            f"- Aim for 3–8 sentences or equivalent structured content\n"
            f"Return only the answer text, no preamble."
        )
    }], max_tokens=1024)


def make_card(question, answer, source='custom'):
    now = utcnow()
    return {
        'id':            str(uuid.uuid4()),
        'question':      question,
        'answer':        answer,
        'source':        source,
        'created_at':    now,
        'ease_factor':   2.5,
        'interval':      1,
        'repetitions':   0,
        'next_review':   now,
        'last_reviewed': None,
    }


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory(os.path.join(BASE_DIR, 'templates'), 'index.html')


@app.route('/api/status')
def status():
    provider, api_key, model = get_llm_config()
    return jsonify({
        'has_api_key': bool(api_key),
        'provider':    provider,
        'model':       model,
        'pymupdf':     PYMUPDF_AVAILABLE,
        'anthropic':   ANTHROPIC_AVAILABLE,
        'openai':      OPENAI_AVAILABLE,
    })


@app.route('/api/config', methods=['POST'])
def set_config():
    global _runtime_config
    data = request.json or {}
    _runtime_config['provider'] = data.get('provider', '').strip()
    _runtime_config['api_key']  = data.get('api_key', '').strip()
    _runtime_config['model']    = data.get('model', '').strip()
    _, api_key, _ = get_llm_config()
    return jsonify({'success': True, 'has_api_key': bool(api_key)})


@app.route('/api/sections', methods=['GET'])
def get_sections():
    sections = load_sections()
    now = utcnow()
    result = []
    for s in sections:
        cards = load_cards(s['id'])
        due = [c for c in cards if c.get('next_review', now) <= now]
        result.append({**s, 'card_count': len(cards), 'due_count': len(due)})
    return jsonify(result)


@app.route('/api/sections', methods=['POST'])
def create_section():
    data = request.json or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'error': 'Name is required'}), 400

    sections = load_sections()
    section = {'id': str(uuid.uuid4()), 'name': name, 'created_at': utcnow()}
    sections.append(section)
    save_sections(sections)
    return jsonify({**section, 'card_count': 0, 'due_count': 0}), 201


@app.route('/api/sections/<section_id>', methods=['PUT'])
def update_section(section_id):
    data = request.json or {}
    sections = load_sections()
    for i, s in enumerate(sections):
        if s['id'] == section_id:
            sections[i]['name'] = data.get('name', s['name']).strip()
            save_sections(sections)
            return jsonify(sections[i])
    return jsonify({'error': 'Not found'}), 404


@app.route('/api/sections/<section_id>', methods=['DELETE'])
def delete_section(section_id):
    sections = load_sections()
    sections = [s for s in sections if s['id'] != section_id]
    save_sections(sections)
    cards_file = get_cards_file(section_id)
    if os.path.exists(cards_file):
        os.remove(cards_file)
    return jsonify({'success': True})


@app.route('/api/sections/<section_id>/upload', methods=['POST'])
def upload_pdf(section_id):
    _, api_key, _ = get_llm_config()
    if not api_key:
        return jsonify({'error': 'No API key configured. Open Settings (\u2699) to add one.'}), 400

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are supported'}), 400

    sections = load_sections()
    section = next((s for s in sections if s['id'] == section_id), None)
    section_name = section['name'] if section else 'General'

    pdf_path = os.path.join(UPLOADS_DIR, f'{section_id}_{uuid.uuid4()}.pdf')
    file.save(pdf_path)
    logging.info(f"PDF saved: {file.filename} → {pdf_path}")

    try:
        flashcard_data = generate_flashcards_from_pdf(pdf_path, section_name)
        if not flashcard_data:
            return jsonify({'error': 'No cards generated. PDF may be image-based or have no extractable text.'}), 400

        existing = load_cards(section_id)
        new_cards = [make_card(item['question'], item['answer'], 'pdf') for item in flashcard_data]
        save_cards(section_id, existing + new_cards)
        return jsonify({'cards_added': len(new_cards), 'cards': new_cards})
    except Exception as e:
        logging.exception(f"PDF upload failed: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
            logging.info(f"Cleaned up temp PDF: {pdf_path}")


@app.route('/api/sections/<section_id>/cards', methods=['GET'])
def get_cards(section_id):
    return jsonify(load_cards(section_id))


@app.route('/api/sections/<section_id>/cards', methods=['POST'])
def add_card(section_id):
    data = request.json or {}
    question = data.get('question', '').strip()
    answer   = data.get('answer', '').strip()
    generate = data.get('generate_answer', False)

    if not question:
        return jsonify({'error': 'Question is required'}), 400

    if generate and not answer:
        _, api_key, _ = get_llm_config()
        if not api_key:
            return jsonify({'error': 'No API key configured. Open Settings (\u2699) to add one.'}), 400
        sections = load_sections()
        section = next((s for s in sections if s['id'] == section_id), None)
        section_name = section['name'] if section else 'General'
        try:
            answer = generate_answer_for_question(question, section_name)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    card = make_card(question, answer)
    cards = load_cards(section_id)
    cards.append(card)
    save_cards(section_id, cards)
    return jsonify(card), 201


@app.route('/api/sections/<section_id>/cards/<card_id>', methods=['PUT'])
def update_card(section_id, card_id):
    data = request.json or {}
    cards = load_cards(section_id)
    for i, card in enumerate(cards):
        if card['id'] == card_id:
            if 'question' in data:
                cards[i]['question'] = data['question'].strip()
            if 'answer' in data:
                cards[i]['answer'] = data['answer'].strip()
            save_cards(section_id, cards)
            return jsonify(cards[i])
    return jsonify({'error': 'Card not found'}), 404


@app.route('/api/sections/<section_id>/cards/<card_id>', methods=['DELETE'])
def delete_card(section_id, card_id):
    cards = load_cards(section_id)
    cards = [c for c in cards if c['id'] != card_id]
    save_cards(section_id, cards)
    return jsonify({'success': True})


@app.route('/api/sections/<section_id>/cards/<card_id>/review', methods=['POST'])
def review_card(section_id, card_id):
    data = request.json or {}
    quality = max(0, min(3, int(data.get('quality', 2))))

    cards = load_cards(section_id)
    for i, card in enumerate(cards):
        if card['id'] == card_id:
            cards[i] = sm2(card, quality)
            save_cards(section_id, cards)
            return jsonify(cards[i])
    return jsonify({'error': 'Card not found'}), 404


@app.route('/api/sections/<section_id>/cards/reset', methods=['POST'])
def reset_cards(section_id):
    now = utcnow()
    cards = load_cards(section_id)
    for card in cards:
        card['ease_factor']   = 2.5
        card['interval']      = 1
        card['repetitions']   = 0
        card['next_review']   = now
        card['last_reviewed'] = None
    save_cards(section_id, cards)
    return jsonify({'success': True, 'count': len(cards)})


if __name__ == '__main__':
    print("Starting FlashAI on http://localhost:5550")
    _, api_key, _ = get_llm_config()
    if api_key:
        print("API key loaded from environment")
    else:
        print("No API key set — configure it in the app Settings (\u2699)")
    app.run(port=5550, debug=True)
