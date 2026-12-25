// 用系统 WebKit（Safari 的内核）打开一个网址，按步骤执行几段 JS、截图，然后退出。
// 用法：swift webkit_check.swift <网址> <截图前缀> <总超时秒>
import Cocoa
import WebKit

final class Runner: NSObject, NSApplicationDelegate, WKScriptMessageHandler {
    let fileURL: URL
    let prefix: String
    let limit: Double
    var window: NSWindow!
    var web: WKWebView!
    var steps: [(wait: Double, js: String?, shot: String?)] = []

    init(fileURL: URL, prefix: String, limit: Double) {
        self.fileURL = fileURL; self.prefix = prefix; self.limit = limit
    }

    func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
        print("[page] \(m.body)")
    }

    func applicationDidFinishLaunching(_ n: Notification) {
        let cfg = WKWebViewConfiguration()
        let hook = """
        window.addEventListener('error', e => webkit.messageHandlers.log.postMessage('ERROR ' + e.message + ' @' + e.lineno));
        window.addEventListener('unhandledrejection', e => webkit.messageHandlers.log.postMessage('REJECT ' + (e.reason && e.reason.message || e.reason)));
        (function () { const o = console.error; console.error = function () { webkit.messageHandlers.log.postMessage('console.error ' + Array.from(arguments).map(a => (a && a.message) || String(a)).join(' ')); o.apply(console, arguments); }; })();
        """
        cfg.userContentController.addUserScript(WKUserScript(source: hook, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        cfg.userContentController.add(self, name: "log")
        let frame = NSRect(x: 60, y: 60, width: 1200, height: 760)
        web = WKWebView(frame: NSRect(origin: .zero, size: frame.size), configuration: cfg)
        window = NSWindow(contentRect: frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.title = "WebKit 兼容性检查（自动关闭）"
        window.contentView = web
        window.orderFrontRegardless()
        web.load(URLRequest(url: fileURL))
        DispatchQueue.main.asyncAfter(deadline: .now() + limit) { print("TIMEOUT 超过 \(Int(self.limit)) 秒，强制退出"); exit(2) }
        run(0)
    }

    func run(_ i: Int) {
        if i >= steps.count { print("DONE 全部步骤完成"); exit(0) }
        let s = steps[i]
        DispatchQueue.main.asyncAfter(deadline: .now() + s.wait) {
            let afterJS = {
                if let name = s.shot {
                    self.web.takeSnapshot(with: nil) { img, err in
                        if let img = img, let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
                           let png = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.85]) {
                            let path = self.prefix + name + ".jpg"
                            try? png.write(to: URL(fileURLWithPath: path))
                            print("[shot] \(path) \(rep.pixelsWide)x\(rep.pixelsHigh)")
                        } else { print("[shot] 失败 \(String(describing: err))") }
                        self.run(i + 1)
                    }
                } else { self.run(i + 1) }
            }
            if let js = s.js {
                self.web.evaluateJavaScript(js) { r, e in
                    if let e = e { print("[js error] \(e.localizedDescription)") } else { print("[js] \(r ?? "nil")") }
                    afterJS()
                }
            } else { afterJS() }
        }
    }
}

let args = CommandLine.arguments
guard args.count >= 4, let url = URL(string: args[1]) else { print("FAILED 参数不够"); exit(1) }
let runner = Runner(fileURL: url, prefix: args[2], limit: Double(args[3]) ?? 60)
let info = "JSON.stringify({scene: !!window.scene, splash: (document.getElementById('splash') || {}).textContent || null, stats: window.scene && scene.stats, net: window.scene && scene.net, dem: window.scene && scene.dem.ready, img: window.scene && scene.img.ready, wanted: window.scene && scene.wanted.size, canvas: window.scene && [scene.gl.canvas.width, scene.gl.canvas.height], labels: document.querySelectorAll('.lb[style*=block]').length, glErr: window.scene && scene.gl.getError()})"
let fps = "JSON.stringify({t: Math.round(scene.flight.t), fps: scene.stats.fps, nodes: scene.stats.nodes, ms: scene.stats.ms, wanted: scene.wanted.size, cap: document.getElementById('flightCap').textContent})"
runner.steps = [
    (wait: 4, js: info, shot: nil), (wait: 6, js: info, shot: "1_start"),
    (wait: 0.2, js: "(function () { var v = scene.VIEWS.find(function (v) { return v.name === '冰舌近景'; }); scene.setCam(v.p, v.l); return 'view ' + v.name; })()", shot: nil),
    (wait: 8, js: info, shot: "2_tongue"),
    (wait: 0.2, js: "document.getElementById('btnFlight').click(); '播放航线'", shot: nil),
    (wait: 8, js: fps, shot: "3_flight"), (wait: 14, js: fps, shot: "4_flight"),
]
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.delegate = runner
app.run()
