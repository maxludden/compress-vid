import AppKit
import SwiftUI

/// Borderless panel that can take clicks and hover without activating the app.
final class FloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let options: Options
    private let model: RunModel
    private var panel: FloatingPanel!
    private var timer: Timer?
    private var sources: [DispatchSourceSignal] = []

    init(options: Options) {
        self.options = options
        self.model = RunModel(options: options)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        if let name = options.appearance {
            NSApp.appearance = NSAppearance(named: name == "dark" ? .darkAqua : .aqua)
        }
        let size = PanelView.designSize
        panel = FloatingPanel(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.borderless, .nonactivatingPanel, .resizable],
            backing: .buffered, defer: false)
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.isMovableByWindowBackground = true
        panel.contentAspectRatio = size
        panel.contentMinSize = NSSize(width: size.width * 0.8, height: size.height * 0.8)
        panel.contentMaxSize = NSSize(width: size.width * 1.5, height: size.height * 1.5)
        panel.contentView = NSHostingView(rootView: PanelView(model: model, autoRipple: options.ripple))

        if let screen = NSScreen.main {
            let f = screen.visibleFrame
            let origin = NSPoint(x: f.maxX - size.width - 16, y: f.maxY - size.height - 16)
            panel.setFrameOrigin(NSPoint(x: origin.x, y: origin.y + 24))
            panel.alphaValue = 0
            panel.orderFrontRegardless()
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.35
                panel.animator().alphaValue = 1
                panel.animator().setFrameOrigin(origin)
            }
        } else {
            panel.orderFrontRegardless()
        }

        model.start()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.checkClose() }
        }
        if let path = options.snapshot {
            DispatchQueue.main.asyncAfter(deadline: .now() + 2.4) { [weak self] in
                MainActor.assumeIsolated { self?.writeSnapshot(to: path) }
            }
        }
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            src.setEventHandler { [weak self] in
                MainActor.assumeIsolated { self?.model.releaseOnExit() }
                exit(0)
            }
            src.resume()
            sources.append(src)
        }
    }

    /// Render the panel's own view to a PNG (no screen-recording permission needed).
    private func writeSnapshot(to path: String) {
        guard let view = panel.contentView,
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
        view.cacheDisplay(in: view.bounds, to: rep)
        if let data = rep.representation(using: .png, properties: [:]) {
            try? data.write(to: URL(fileURLWithPath: path))
        }
        exit(0)
    }

    /// Fade the panel away a few seconds after the run ends.
    private func checkClose() {
        guard !options.demo, let done = model.finishedAt, Date().timeIntervalSince(done) > 10 else { return }
        timer?.invalidate()
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.6
            panel.animator().alphaValue = 0
        }, completionHandler: { NSApp.terminate(nil) })
    }

    func applicationWillTerminate(_ notification: Notification) {
        model.releaseOnExit()
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = AppDelegate(options: Options(arguments: CommandLine.arguments))
    app.delegate = delegate
    app.run()
}
