import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from meeting_assistant.config import Settings
from meeting_assistant.minutes import MinutesWriter, OllamaError, transcript_lines
from tests.test_export import meeting

REQUESTS = []
REPLY = {"title": "Network upgrade", "summary": "s", "key_points": [], "decisions": ["d"],
         "action_items": [{"task": "t", "owner": "Ahmed", "deadline": "Not set"}],
         "open_questions": [], "next_meeting": ""}


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "qwen3:8b"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(req)
        self._send({"message": {"role": "assistant", "content": json.dumps(REPLY)}})


@pytest.fixture
def ollama():
    REQUESTS.clear()
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_minutes_single_call(ollama):
    s = Settings(ollama_url=ollama)
    m = meeting()
    m.segments = m.segments[:4]
    out = MinutesWriter(s).write(m)
    assert out["decisions"] == ["d"] and out["model"] == "qwen3:8b"
    req = REQUESTS[0]
    assert req["format"]["required"] and req["think"] is False and req["stream"] is False
    user = req["messages"][1]["content"]
    assert "2026-12-20 (Sunday)" in user and "Ahmed" in user and "=> We must upgrade" in user
    assert "budget approval" in user


def test_minutes_long_meeting_map_reduce(ollama):
    s = Settings(ollama_url=ollama)
    m = meeting()
    m.segments = m.segments * 20  # ~1200 lines
    MinutesWriter(s).write(m)
    assert len(REQUESTS) >= 3
    assert "Merge them" in REQUESTS[-1]["messages"][1]["content"]


def test_missing_model_message(ollama):
    s = Settings(ollama_url=ollama, llm_model="gemma3:12b")
    with pytest.raises(OllamaError, match="ollama pull gemma3:12b"):
        MinutesWriter(s).write(meeting())


def test_ollama_not_running():
    s = Settings(ollama_url="http://127.0.0.1:9")
    with pytest.raises(OllamaError, match="not running"):
        MinutesWriter(s).write(meeting())


def test_transcript_lines():
    lines = transcript_lines(meeting())
    assert lines[0].startswith("[00:00:00] Ahmed: لازم") and "=>" in lines[0]
    assert "=>" not in lines[1]


def test_minutes_prompt_includes_calendar(ollama):
    m = meeting()
    m.segments = m.segments[:2]
    m.calendar = {"subject": "Firewall upgrade review", "organizer": "Ahmed Al-Qahtani",
                  "attendees": [{"name": "Sara Khan"}, {"name": "Faisal", "declined": True}]}
    MinutesWriter(Settings(ollama_url=ollama)).write(m)
    user = REQUESTS[-1]["messages"][1]["content"]
    assert "Invited: Ahmed Al-Qahtani, Sara Khan." in user and "Faisal" not in user
