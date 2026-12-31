# A desktop shell for InferFlux

For a C application that reuses the existing dashboard, start with
[webview/webview](https://github.com/webview/webview/tree/0.12.0).
It exposes a C API over WebView2 on Windows, WebKitGTK on Linux and
WKWebView on macOS. The implementation uses C++. It provides a browser
window and a bridge API. The application owns packaging, updates and
process management.

| Application goal | Suggested toolkit | Integration |
| --- | --- | --- |
| Existing HTML and JavaScript UI with a C entry point | [webview](https://github.com/webview/webview) | Navigate to the existing loopback dashboard |
| Native widgets in C | [GTK 4](https://docs.gtk.org/gtk4/) | Build a client against the HTTP API |
| Native C++ desktop application | [Qt Quick and QML](https://doc.qt.io/qt-6/qtquick-index.html) | Use a C++ model for status and streaming chat |
| TypeScript frontend with a Rust host | [Tauri 2](https://v2.tauri.app/start/) | Bundle a managed server process or connect to an existing one |

## Recommended process boundary

Build the server with `-DENABLE_WEBUI=ON`. The option is off by default.
Use a desktop-specific configuration with `server.host: 127.0.0.1` and
`server.http_port: 8080`. The repository's general server configuration
listens on all interfaces, so change the bind address for desktop use.

1. Start the configured `inferfluxd` or connect to an explicitly selected
   running instance. Check `/healthz` for liveness and `/readyz` for readiness.
   If starting a child, check that it bound the port before navigating.
2. Open `http://127.0.0.1:8080/ui` in a native window. The dashboard
   is implemented in `webui/ui_bundle.cpp` and served by the HTTP server.
   The shell loads without a credential. The user authenticates inside the
   dashboard for protected operations. Keep credentials out of URLs, command
   lines, browser storage and injected JavaScript.
3. Keep the renderer separate from inference. A dedicated native client
   can use `/v1/models`, streaming `/v1/chat/completions` and `/metrics`.
   Use a worker for HTTP and post incremental updates to the UI thread.
   Give users a stop action and distinguish model loading, queued work
   and generation. Show actual device placement when available.
4. Close only a server process that the desktop application started.
   Keep external navigation out of privileged webviews and avoid generic
   filesystem or command bindings.

On a Windows desktop with inference inside WSL, verify localhost forwarding
first. A Windows process cannot directly link a Linux static archive.
InferFlux builds `inferflux_core` as a C++ library. An in-process C client
would need a supported C ABI for handles, request lifetimes, cancellation,
stream callbacks and shutdown. No such ABI is required for this design.

## Minimal C window for an already running server

Save this example as `desktop.c`. It assumes the server is already ready.
The program connects to a fixed loopback URL and installs no native bindings.

```c
#include <stdlib.h>
#include <webview/webview.h>

int main(void) {
  webview_t view = webview_create(0, NULL);
  if (!view)
    return EXIT_FAILURE;

  // GTK in webview 0.12.0 can report an error after applying the size.
  (void)webview_set_size(view, 1180, 800, WEBVIEW_HINT_NONE);
  int ok = webview_set_title(view, "InferFlux") == WEBVIEW_ERROR_OK &&
           webview_navigate(view, "http://127.0.0.1:8080/ui") == WEBVIEW_ERROR_OK &&
           webview_run(view) == WEBVIEW_ERROR_OK;
  return webview_destroy(view) == WEBVIEW_ERROR_OK && ok ? EXIT_SUCCESS
                                                         : EXIT_FAILURE;
}
```

Linux example using a local checkout of webview 0.12.0 and the GTK 3
and WebKitGTK 4.1 development packages. Set `WEBVIEW` to the checkout root.

```sh
cc -std=c11 -DWEBVIEW_STATIC -I"$WEBVIEW/core/include" -c desktop.c -o desktop.o
c++ -std=c++17 -DWEBVIEW_STATIC -I"$WEBVIEW/core/include/webview" \
  "$WEBVIEW/core/src/webview.cc" desktop.o \
  $(pkg-config --cflags --libs gtk+-3.0 webkit2gtk-4.1) -o desktop
./desktop
```

Use the toolkit's platform-specific build and distribution instructions
for Windows and macOS. The example does not bundle the server, model
weights or platform webview runtime.
