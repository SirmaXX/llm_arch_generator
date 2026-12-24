"""Flask sunucusunun uc noktalari ve port secimi.

Calistir: python3 -m pytest tests/test_server.py -v
"""
import json
import os
import socket
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python_core"))

try:
    import server
except ImportError:
    server = None


@unittest.skipIf(server is None, "flask gerekli")
class TestServer(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()

    def run_code(self, code, dataset="names.txt"):
        body = self.client.post("/api/run", json={"code": code, "dataset": dataset}).get_data(as_text=True)
        return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]

    def test_page_and_scripts_are_served(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        for path in ("js/arch_spec.js", "js/tokenizer_sources.js", "js/codegen.js"):
            self.assertIn(path, page.get_data(as_text=True))
            self.assertEqual(self.client.get("/" + path).status_code, 200)

    def test_dataset_content_is_served_for_the_browser(self):
        names = [d["filename"] for d in json.loads(self.client.get("/api/datasets").get_data())]
        self.assertIn("names.txt", names)
        self.assertTrue(self.client.get("/api/datasets/names.txt").get_data(as_text=True).startswith("emma"))
        self.assertEqual(self.client.get("/api/datasets/yok.txt").status_code, 404)

    def test_code_runs_with_the_selected_dataset(self):
        events = self.run_code("import os; print('veri', os.environ['LLM_DATASET'])", dataset="shakespeare.txt")
        self.assertEqual([e["type"] for e in events], ["start", "stdout", "exit"])
        self.assertEqual((events[1]["data"], events[2]["code"]), ("veri shakespeare.txt\n", 0))

    def test_trained_model_answers_prompts_until_stopped(self):
        code = ("def generate(prompt='', max_tokens=30, temperature=0.8):\n    if temperature > 5: raise ValueError('sicak')\n"
                "    print('gunluk')\n    return prompt + '!' * max_tokens\nprint('egitildi')")
        events = self.run_code(code)
        self.assertEqual([e["type"] for e in events], ["start", "stdout", "exit"])
        url = f"/api/generate/{events[0]['pid']}"
        ask = lambda **kw: json.loads(self.client.post(url, json={"prompt": "ça", "max_tokens": 2, "temperature": 1.0, **kw}).get_data())
        self.assertEqual(ask(), {"text": "ça!!"})
        self.assertIn("sicak", ask(temperature=9)["error"])
        self.assertEqual(ask(prompt="b"), {"text": "b!!"})
        self.run_code("print('yeni calistirma eskisini kapatir')")
        self.assertEqual(self.client.post(url, json={"prompt": ""}).status_code, 404)

    def test_failing_code_reports_its_error_and_exit_code(self):
        events = self.run_code("raise SystemExit('PyTorch kurulu degil')")
        self.assertIn("PyTorch kurulu degil", events[1]["data"])
        self.assertEqual(events[-1], {"type": "exit", "code": 1, "ready": False})

    def test_other_sites_are_not_allowed_to_run_code(self):
        r = self.client.options("/api/run", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        self.assertNotIn("Access-Control-Allow-Origin", r.headers)

    def test_busy_port_falls_forward_to_a_free_one(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            self.assertGreater(server.find_free_port("127.0.0.1", port), port)


if __name__ == "__main__":
    unittest.main()
