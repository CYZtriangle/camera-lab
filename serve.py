"""啟動本機網頁伺服器並開啟瀏覽器。只接受本機連線。用法：python serve.py"""
import functools, http.server, pathlib, webbrowser

class Handler(http.server.SimpleHTTPRequestHandler):
    # 明確指定類型：部分 Windows 的登錄檔會把 .js 設錯，導致模組無法載入
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}
    def log_message(self, *args): pass

root = pathlib.Path(__file__).resolve().parent
server = http.server.ThreadingHTTPServer(("127.0.0.1", 8000), functools.partial(Handler, directory=str(root)))
print("無人機即時影像實驗室：http://localhost:8000 （按 Ctrl+C 結束）")
webbrowser.open("http://localhost:8000")
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
