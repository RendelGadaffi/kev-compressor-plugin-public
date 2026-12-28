import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('kev_test_plugin', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)


class DecisionHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health' and self.server.redirect:
            self.send_response(302)
            self.send_header('Location', '/redirected')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        self.reply(200 if self.path in {'/health', '/redirected'} else 404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path != '/v1/systemone':
            self.reply(404, {})
            return
        self.server.requests.append(body)
        answers = {k: {'noul': float(v['criteria']['true'])} for k, v in reversed(list(body['questions'].items()))}
        if self.server.invalid:
            answers.pop(next(iter(answers)))
        self.reply(200, {'answers': answers})


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), DecisionHandler)
        self.server.requests = []
        self.server.invalid = False
        self.server.redirect = False
        self.worker = Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.03})
        self.worker.start()
        self.scorer = plugin.Scorer(f'http://127.0.0.1:{self.server.server_port}/v1/systemone')

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()

    def test_scoring_preserves_order_across_batches(self):
        with patch.object(self.scorer, 'BATCH_SIZE', 2, create=True):
            self.assertEqual(self.scorer.score('synthetic task', ['0.2', '0.9', '0.4']), [0.2, 0.9, 0.4])
        self.assertEqual([len(x['questions']) for x in self.server.requests], [2, 1])
        self.assertTrue(all('synthetic task' in x['state'] for x in self.server.requests))

    def test_incomplete_response_does_not_partially_score(self):
        self.server.invalid = True
        self.assertEqual(self.scorer.score('test', ['0.9', '0.1']), [])
        self.assertEqual(len(self.server.requests), 1)

    def test_health_is_on_server_root(self):
        self.assertTrue(self.scorer.alive())

    def test_scorer_does_not_follow_redirects(self):
        self.server.redirect = True
        self.assertFalse(self.scorer.alive())

    def test_unreachable_scorer_returns_no_scores(self):
        self.server.shutdown()
        self.server.server_close()
        self.assertEqual(self.scorer.score('test', ['0.9', '0.1']), [])

    def test_protected_tool_result_keeps_its_call(self):
        engine = plugin.KevEngine()
        messages = [{'role': 'user', 'content': 'synthetic task'}]
        messages.extend({'role': 'assistant', 'content': 'old response'} for _ in range(10))
        call = {'role': 'assistant', 'tool_calls': [{'id': 'probe', 'function': {'name': 'probe'}}]}
        result = {'role': 'tool', 'tool_call_id': 'probe', 'content': 'preserve this result'}
        messages.extend([call, result])
        messages.extend({'role': 'assistant', 'content': 'recent response'} for _ in range(7))
        with patch.object(engine.scorer, 'alive', return_value=True), patch.object(
            engine.scorer, 'score', side_effect=lambda state, texts: [0.1] * len(texts)
        ):
            output = engine.compress(messages)
        self.assertIn(call, output)
        self.assertIn(result, output)

    def test_bound_host_receives_fallback(self):
        from agent.context_engine.contract import EngineHost

        class Stock:
            def compress(self, messages, **kwargs):
                return messages + [{'role': 'system', 'content': kwargs['focus_topic']}]

        engine = plugin.KevEngine()
        engine.bind_host(EngineHost(lambda: None, Stock, None))
        with patch.object(engine.scorer, 'alive', return_value=False):
            self.assertEqual(engine.compress([], focus_topic='synthetic task', force=True), [{'role': 'system', 'content': 'synthetic task'}])


if __name__ == '__main__':
    unittest.main()
