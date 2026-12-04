import AppKit
import ImageIO
import QuartzCore

struct Turn: Decodable {
    let question: String
    let answer: String
}

private struct EngineerProcessResult {
    let status: Int32
    let text: String

    func checkedText() throws -> String {
        guard status == 0 else {
            throw NSError(domain: "Engineer", code: Int(status), userInfo: [
                NSLocalizedDescriptionKey: text.isEmpty ? "Engineer could not complete the request." : text
            ])
        }
        return text
    }
}

private func engineerProcess(_ args: [String]) throws -> EngineerProcessResult {
    let process = Process()
    process.executableURL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".local/bin/engineer")
    process.arguments = args
    let output = Pipe()
    process.standardOutput = output
    process.standardError = output
    try process.run()
    let bytes = output.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    let text = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    return EngineerProcessResult(status: process.terminationStatus, text: text)
}

func engineer(_ args: [String]) throws -> String {
    try engineerProcess(args).checkedText()
}

enum Mood: String, CaseIterable {
    case idle, thinking, searching, coding, checking, planning, done, failed

    var caption: String {
        switch self {
        case .idle: return "Engineer"
        case .thinking: return "Thinking"
        case .searching: return "Reading code"
        case .coding: return "Writing patch"
        case .checking: return "Running checks"
        case .planning: return "Coordinating"
        case .done: return "Finished"
        case .failed: return "Needs attention"
        }
    }
}

private enum SnoopyArt: String, CaseIterable {
    case asleep, thinking, reading, typing, planning, celebrating, concerned

    init(_ mood: Mood) {
        switch mood {
        case .idle: self = .asleep
        case .thinking: self = .thinking
        case .searching, .checking: self = .reading
        case .coding: self = .typing
        case .planning: self = .planning
        case .done: self = .celebrating
        case .failed: self = .concerned
        }
    }

    var facesRight: Bool { self == .reading || self == .planning }

    private var symbolName: String {
        switch self {
        case .asleep: return "moon.stars"
        case .thinking: return "ellipsis.bubble"
        case .reading: return "book"
        case .typing: return "laptopcomputer"
        case .planning: return "person.3"
        case .celebrating: return "checkmark.circle"
        case .concerned: return "exclamationmark.circle"
        }
    }

    static let symbols: [SnoopyArt: NSImage] = {
        let configuration = NSImage.SymbolConfiguration(pointSize: 27, weight: .medium)
            .applying(.init(paletteColors: [.white]))
        return allCases.reduce(into: [:]) { images, pose in
            images[pose] = NSImage(systemSymbolName: pose.symbolName, accessibilityDescription: nil)?
                .withSymbolConfiguration(configuration)
        }
    }()

    static let sprites: [SnoopyArt: NSImage] = {
        let override = ProcessInfo.processInfo.environment["ENGINEER_SPRITE_DIR"]
        guard let directory = override.map({ URL(fileURLWithPath: $0, isDirectory: true) })
            ?? Bundle.main.resourceURL?.appendingPathComponent("Snoopy", isDirectory: true) else { return [:] }
        var images: [SnoopyArt: NSImage] = [:]
        for pose in allCases {
            let file = directory.appendingPathComponent(pose.rawValue + ".png")
            guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
                  let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                    kCGImageSourceThumbnailMaxPixelSize: 448,
                    kCGImageSourceCreateThumbnailFromImageAlways: true
                  ] as CFDictionary) else { continue }
            let cropped = trim(image)
            images[pose] = NSImage(cgImage: cropped, size: NSSize(width: cropped.width, height: cropped.height))
        }
        return images
    }()

    private static func trim(_ image: CGImage) -> CGImage {
        let width = image.width
        let height = image.height
        let flags = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: flags),
              let data = context.data else { return image }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let bytes = data.assumingMemoryBound(to: UInt8.self)
        var left = width, top = height, right = 0, bottom = 0
        for y in 0..<height {
            for x in 0..<width where bytes[(y * width + x) * 4 + 3] >= 64 {
                left = min(left, x)
                right = max(right, x)
                top = min(top, y)
                bottom = max(bottom, y)
            }
        }
        guard left <= right, top <= bottom else { return image }
        let bounds = CGRect(x: left, y: top, width: right - left + 1, height: bottom - top + 1)
        let padded = bounds.insetBy(dx: -2, dy: -2)
        return image.cropping(to: padded.intersection(CGRect(x: 0, y: 0, width: width, height: height))) ?? image
    }
}

final class DeskCompanion: NSView {
    static let size = NSSize(width: 108, height: 112)

    var mood: Mood = .idle {
        didSet {
            guard oldValue != mood else { return }
            let from = SnoopyArt(oldValue)
            let to = SnoopyArt(mood)
            if from != to {
                let now = ProcessInfo.processInfo.systemUptime
                origin = weights(toward: from, at: now)
                changed = now
            }
            setAccessibilityLabel(mood.caption + ". Open Engineer chat.")
            needsDisplay = true
        }
    }

    var onTap: (() -> Void)?
    var onQuit: (() -> Void)?
    private var changed = ProcessInfo.processInfo.systemUptime
    private var origin: [SnoopyArt: CGFloat] = [.asleep: 1]
    private let started = ProcessInfo.processInfo.systemUptime
    private var display: CADisplayLink?
    private var pressed = false
    private var hover = false

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.button)
        setAccessibilityLabel("Open Engineer chat")
    }
    required init?(coder: NSCoder) { fatalError("DeskCompanion is created in code") }
    override func accessibilityPerformPress() -> Bool { onTap?(); return true }
    override var mouseDownCanMoveWindow: Bool { false }
    override func mouseDown(with event: NSEvent) { pressed = true; needsDisplay = true }
    override func mouseUp(with event: NSEvent) {
        pressed = false
        needsDisplay = true
        if bounds.contains(convert(event.locationInWindow, from: nil)) { onTap?() }
    }
    override func mouseEntered(with event: NSEvent) { hover = true; needsDisplay = true }
    override func mouseExited(with event: NSEvent) { hover = false; needsDisplay = true }
    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas { removeTrackingArea(area) }
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self))
    }
    override func menu(for event: NSEvent) -> NSMenu? {
        let menu = NSMenu()
        let item = NSMenuItem(title: "Quit Engineer Mini", action: #selector(quit), keyEquivalent: "")
        item.target = self
        menu.addItem(item)
        return menu
    }
    @objc private func quit() { onQuit?() }
    @objc private func redraw(_ link: CADisplayLink) {
        if !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { needsDisplay = true }
    }
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        display?.invalidate()
        guard window != nil else { return }
        let link = displayLink(target: self, selector: #selector(redraw(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 120, preferred: 60)
        link.add(to: .main, forMode: .common)
        display = link
    }

    private func weights(toward pose: SnoopyArt, at now: TimeInterval) -> [SnoopyArt: CGFloat] {
        let x = max(0, CGFloat((now - changed) / 0.36))
        if x >= 1 || NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { return [pose: 1] }
        let eased = x * x * (3 - 2 * x)
        var blend = origin.mapValues { $0 * (1 - eased) }
        blend[pose, default: 0] += eased
        return blend.filter { $0.value > 0.002 }
    }

    private func drawSprite(_ pose: SnoopyArt, alpha: CGFloat, time: CGFloat,
                            operation: NSCompositingOperation) {
        let artwork = SnoopyArt.sprites[pose]
        guard let sprite = artwork ?? SnoopyArt.symbols[pose] else { return }
        let width = bounds.width - 12
        let height = bounds.height - 28
        let fit = artwork == nil ? 1 : min(width / sprite.size.width, height / sprite.size.height)
        let size = NSSize(width: sprite.size.width * fit, height: sprite.size.height * fit)
        var lift: CGFloat = 0
        var tilt: CGFloat = 0
        var breathing: CGFloat = 1
        switch pose {
        case .asleep: breathing += 0.028 * sin(time * 1.9)
        case .thinking: tilt = 0.023 * sin(time * 2.4)
        case .reading: tilt = 0.014 * sin(time * 2.1)
        case .typing: lift = 0.65 * (1 - cos(time * 9.5))
        case .planning: tilt = 0.02 * sin(time * 3)
        case .celebrating:
            lift = 3.5 * (1 - cos(time * 6.3))
            tilt = 0.055 * sin(time * 6.3)
        case .concerned: breathing += 0.015 * sin(time * 2)
        }
        let pressScale: CGFloat = pressed ? 0.96 : 1
        NSGraphicsContext.saveGraphicsState()
        let transform = NSAffineTransform()
        transform.translateX(by: bounds.midX, yBy: bounds.minY + 16 + lift)
        transform.rotate(byRadians: tilt)
        transform.scaleX(by: artwork != nil && pose.facesRight ? -pressScale : pressScale,
                         yBy: breathing * pressScale)
        transform.concat()
        let y: CGFloat
        if artwork == nil {
            NSColor(srgbRed: 0.13, green: 0.15, blue: 0.20, alpha: alpha * 0.96).setFill()
            NSBezierPath(ovalIn: NSRect(x: -25, y: 0, width: 50, height: 50)).fill()
            y = (50 - size.height) / 2
        } else {
            y = 0
        }
        sprite.draw(in: NSRect(x: -size.width / 2, y: y, width: size.width, height: size.height),
                    from: .zero, operation: operation, fraction: alpha)
        NSGraphicsContext.restoreGraphicsState()
    }

    private func drawCaption() {
        let color = NSColor(srgbRed: 0.12, green: 0.12, blue: 0.14, alpha: 0.91)
        let label = mood.caption as NSString
        let attributes: [NSAttributedString.Key: Any] = [
            .foregroundColor: NSColor.white,
            .font: NSFont.systemFont(ofSize: 9, weight: .medium)
        ]
        let size = label.size(withAttributes: attributes)
        let box = NSRect(x: bounds.midX - (size.width + 12) / 2, y: bounds.minY,
                         width: size.width + 12, height: size.height + 4)
        color.setFill()
        NSBezierPath(roundedRect: box, xRadius: 7, yRadius: 7).fill()
        label.draw(at: NSPoint(x: box.minX + 6, y: box.minY + 2), withAttributes: attributes)
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let context = NSGraphicsContext.current else { return }
        context.imageInterpolation = .high
        let now = ProcessInfo.processInfo.systemUptime
        let time = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? 0 : CGFloat(now - started)
        let blend = weights(toward: SnoopyArt(mood), at: now)
        let fading = blend.count > 1
        if fading { context.cgContext.beginTransparencyLayer(auxiliaryInfo: nil) }
        for (pose, alpha) in blend {
            drawSprite(pose, alpha: alpha, time: time, operation: fading ? .plusLighter : .sourceOver)
        }
        if fading { context.cgContext.endTransparencyLayer() }
        if hover || mood != .idle { drawCaption() }
    }

    func preparePreview() {
        changed = ProcessInfo.processInfo.systemUptime - 1
    }
}

private struct TaskSummary: Decodable {
    let id: String
    let project: String
    let objective: String
    let status: String
}

private struct TaskDashboard: Decodable {
    let projects: [String]
    let tasks: [TaskSummary]
}

private struct ProjectAttachment: Decodable { let project: String }

private struct TaskReceipt: Decodable {
    let id: String
    let status: String

    var queueMessage: String {
        switch status {
        case "queued": return "Queued. Run it now or leave it for the worker."
        case "paused": return "This task is already paused. Resume it to put it back in the queue."
        case "running": return "This task is already running."
        default: return "Task status: \(status)."
        }
    }

    var runMessage: String {
        switch status {
        case "verified": return "Configured checks passed. Review the report."
        case "review": return "Patch needs review. Check the report before applying it."
        case "completed": return "Review finished. Results are in the report."
        case "blocked": return "Task is blocked. See the report for the next step."
        case "failed": return "Task failed. See the report for details."
        default: return "Task status: \(status)."
        }
    }
}

private func runReceipt(_ id: String) throws -> TaskReceipt {
    let result = try engineerProcess(["run", id])
    // The CLI emits a receipt on exit 1 for failed/blocked work as well as on success.
    let receipt = try? JSONDecoder().decode(TaskReceipt.self, from: Data(result.text.utf8))
    if let receipt, receipt.id == id, (result.status == 0 || result.status == 1) {
        return receipt
    }
    if result.status == 1 && result.text.isEmpty {
        throw NSError(domain: "Engineer", code: 1, userInfo: [
            NSLocalizedDescriptionKey: "Task did not start. It may be waiting for a prerequisite or no longer queued."
        ])
    }
    _ = try result.checkedText()
    throw NSError(domain: "Engineer", code: 1, userInfo: [
        NSLocalizedDescriptionKey: "Worker returned no task status. Refresh and check the report."
    ])
}

private func engineerJSON<Value: Decodable>(_ command: [String]) throws -> Value {
    let text = try engineer(command)
    return try JSONDecoder().decode(Value.self, from: Data(text.utf8))
}

private final class TaskWindow: NSObject {
    private let panel = NSPanel(
        contentRect: NSRect(x: 0, y: 0, width: 540, height: 490),
        styleMask: [.titled, .closable, .resizable, .utilityWindow], backing: .buffered, defer: false
    )
    private let project = NSPopUpButton()
    private let mode = NSPopUpButton()
    private let objective = NSTextField()
    private let queueButton = NSButton(title: "Queue", target: nil, action: nil)
    private let latest = NSPopUpButton()
    private let runButton = NSButton(title: "Run task", target: nil, action: nil)
    private let pauseButton = NSButton(title: "Pause task", target: nil, action: nil)
    private let cancelButton = NSButton(title: "Cancel task…", target: nil, action: nil)
    private let report = NSTextView()
    private let status = NSTextField(labelWithString: "")
    private var tasks: [TaskSummary] = []
    private var refreshing = false
    private var dashboardGeneration = 0
    private var queuing = false
    private var runningTaskID: String?
    private var transitionTaskID: String?
    private var confirmingCancellation = false
    private var reportID: String?
    private var reportStatus: String?

    override init() {
        super.init()
        panel.title = "Engineer Tasks"
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.minSize = NSSize(width: 480, height: 350)

        let attach = NSButton(title: "Add project…", target: self, action: #selector(attachProject))
        let refresh = NSButton(title: "Refresh", target: self, action: #selector(refreshNow))
        attach.setContentCompressionResistancePriority(.required, for: .horizontal)
        refresh.setContentCompressionResistancePriority(.required, for: .horizontal)

        project.setAccessibilityLabel("Project")
        mode.setAccessibilityLabel("Task type")
        mode.addItems(withTitles: ["Propose patch", "Inspect", "Delegate review"])
        objective.placeholderString = "Describe what Engineer should do"
        objective.target = self
        objective.action = #selector(queueTask)
        queueButton.target = self
        queueButton.action = #selector(queueTask)
        queueButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        queueButton.isEnabled = false

        latest.setAccessibilityLabel("Recent tasks")
        latest.target = self
        latest.action = #selector(selectTask)
        runButton.target = self
        runButton.action = #selector(runTask)
        pauseButton.target = self
        pauseButton.action = #selector(toggleTaskPause)
        cancelButton.target = self
        cancelButton.action = #selector(confirmCancelTask)
        for control in [runButton, pauseButton, cancelButton] {
            control.setContentCompressionResistancePriority(.required, for: .horizontal)
            control.isEnabled = false
        }

        report.isEditable = false
        report.isSelectable = true
        report.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        report.textContainerInset = NSSize(width: 9, height: 8)
        report.isVerticallyResizable = true
        report.autoresizingMask = [.width]
        report.textContainer?.widthTracksTextView = true
        let scroll = NSScrollView()
        scroll.documentView = report
        scroll.borderType = .bezelBorder
        scroll.hasVerticalScroller = true
        status.lineBreakMode = .byTruncatingTail

        let projectRow = NSStackView(views: [project, attach, mode])
        let objectiveRow = NSStackView(views: [objective, queueButton])
        let taskRow = NSStackView(views: [latest, refresh])
        let actionRow = NSStackView(views: [runButton, pauseButton, cancelButton])
        for row in [projectRow, objectiveRow, taskRow, actionRow] {
            row.orientation = .horizontal
            row.distribution = .fill
            row.spacing = 8
        }
        for control in [project, objective, latest] {
            control.setContentHuggingPriority(.defaultLow, for: .horizontal)
            control.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        }
        let stack = NSStackView(views: [projectRow, objectiveRow, taskRow, actionRow, scroll, status])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 10
        stack.translatesAutoresizingMaskIntoConstraints = false
        let content = NSView()
        content.addSubview(stack)
        panel.contentView = content
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            stack.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            stack.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -12),
            scroll.heightAnchor.constraint(greaterThanOrEqualToConstant: 150)
        ])
        for view in [projectRow, objectiveRow, taskRow, scroll, status] {
            view.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        }
    }

    var isVisible: Bool { panel.isVisible }

    func show(beside frame: NSRect) {
        if !isVisible {
            let screen = NSScreen.main?.visibleFrame ?? frame
            panel.setFrameOrigin(NSPoint(x: max(screen.minX + 8, frame.maxX - panel.frame.width),
                                         y: max(screen.minY + 8, min(frame.minY, screen.maxY - panel.frame.height - 8))))
        }
        panel.makeKeyAndOrderFront(nil)
        reload()
    }

    private var selectedTask: TaskSummary? {
        tasks.indices.contains(latest.indexOfSelectedItem) ? tasks[latest.indexOfSelectedItem] : nil
    }

    func reload(preferTask: String? = nil, preferProject: String? = nil) {
        guard !refreshing else {
            if preferTask != nil || preferProject != nil {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                    self.reload(preferTask: preferTask, preferProject: preferProject)
                }
            }
            return
        }
        refreshing = true
        let generation = dashboardGeneration
        DispatchQueue.global(qos: .utility).async {
            let result = Result { try engineerJSON(["dashboard"]) as TaskDashboard }
            DispatchQueue.main.async {
                self.refreshing = false
                guard generation == self.dashboardGeneration else {
                    self.reload(preferTask: preferTask, preferProject: preferProject)
                    return
                }
                switch result {
                case .success(let dashboard):
                    let currentProject = preferProject ?? self.project.titleOfSelectedItem
                    let currentTask = preferTask ?? self.selectedTask?.id
                    self.project.removeAllItems()
                    self.project.addItems(withTitles: dashboard.projects)
                    if let currentProject, dashboard.projects.contains(currentProject) {
                        self.project.selectItem(withTitle: currentProject)
                    }
                    self.project.isEnabled = !dashboard.projects.isEmpty
                    self.queueButton.isEnabled = !self.queuing && !dashboard.projects.isEmpty
                    self.tasks = dashboard.tasks
                    self.latest.removeAllItems()
                    for task in dashboard.tasks {
                        let title = task.objective.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
                        self.latest.addItem(withTitle: "\(task.project) · \(task.status) · \(title) · \(task.id)")
                    }
                    if let index = dashboard.tasks.firstIndex(where: { $0.id == currentTask }) {
                        self.latest.selectItem(at: index)
                    }
                    self.latest.isEnabled = !dashboard.tasks.isEmpty
                    self.updateReport()
                case .failure(let error): self.status.stringValue = error.localizedDescription
                }
            }
        }
    }

    private func updateTaskControls() {
        let task = selectedTask
        let editing = transitionTaskID != nil || confirmingCancellation
        runButton.isEnabled = task?.status == "queued" && runningTaskID == nil && !editing
            && !tasks.contains { $0.status == "running" }
        let canChange = task != nil && task?.id != runningTaskID && !editing
            && (task?.status == "queued" || task?.status == "paused")
        pauseButton.title = task?.status == "paused" ? "Resume task" : "Pause task"
        pauseButton.isEnabled = canChange
        cancelButton.isEnabled = canChange
    }

    // Update the local dashboard immediately after a command acknowledges a new status.
    private func reflect(_ receipt: TaskReceipt) {
        dashboardGeneration += 1
        guard let index = tasks.firstIndex(where: { $0.id == receipt.id }) else {
            updateTaskControls()
            return
        }
        let task = tasks[index]
        tasks[index] = TaskSummary(id: task.id, project: task.project, objective: task.objective,
                                   status: receipt.status)
        let title = task.objective.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        latest.item(at: index)?.title = "\(task.project) · \(receipt.status) · \(title) · \(task.id)"
        updateReport()
    }

    private func updateReport(force: Bool = false) {
        updateTaskControls()
        guard let task = selectedTask else {
            report.string = project.numberOfItems == 0 ? "Add a Git project to get started." : "Queue a task to see it here."
            reportID = nil
            reportStatus = nil
            return
        }
        guard force || reportID != task.id || reportStatus != task.status else { return }
        if reportID != task.id { report.string = "Loading task…" }
        reportID = task.id
        reportStatus = task.status
        DispatchQueue.global(qos: .utility).async {
            let result = Result { try engineer(["review", "--markdown", task.id]) }
            DispatchQueue.main.async {
                guard self.reportID == task.id, self.reportStatus == task.status else { return }
                switch result {
                case .success(let text):
                    if text != self.report.string { self.report.string = text }
                case .failure(let error):
                    self.report.string = error.localizedDescription
                    self.reportStatus = nil
                }
            }
        }
    }

    func selfTestTaskControls() throws {
        for (phase, run, lifecycle) in [
            ("queued", true, true), ("paused", false, true), ("running", false, false),
            ("cancelled", false, false), ("blocked", false, false), ("verified", false, false)
        ] {
            let fixture = TaskSummary(id: "fixture", project: "demo", objective: "Check", status: phase)
            tasks = [fixture]
            latest.removeAllItems()
            latest.addItem(withTitle: phase)
            latest.selectItem(at: 0)
            updateTaskControls()
            if runButton.isEnabled != run || pauseButton.isEnabled != lifecycle
                || cancelButton.isEnabled != lifecycle
                || (pauseButton.title == "Resume task") != (phase == "paused") {
                throw NSError(domain: "Engineer", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "Unexpected Mini task controls for \(phase)."
                ])
            }
        }
    }

    @objc private func refreshNow() { reload(); updateReport(force: true) }
    @objc private func selectTask() { updateReport() }

    @objc private func attachProject() {
        let picker = NSOpenPanel()
        picker.message = "Select a folder in the Git project you want to work on."
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.beginSheetModal(for: panel) { response in
            guard response == .OK, let path = picker.url?.path else { return }
            DispatchQueue.global(qos: .userInitiated).async {
                let result = Result { try engineerJSON(["attach", "--", path]) as ProjectAttachment }
                DispatchQueue.main.async {
                    switch result {
                    case .success(let attachment):
                        self.status.stringValue = "Added \(attachment.project)."
                        self.reload(preferProject: attachment.project)
                    case .failure(let error): self.status.stringValue = error.localizedDescription
                    }
                }
            }
        }
    }

    @objc private func queueTask() {
        let text = objective.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !queuing, let project = project.titleOfSelectedItem, !text.isEmpty else { return }
        queuing = true
        queueButton.isEnabled = false
        let taskMode = ["edit", "inspect", "manage"][mode.indexOfSelectedItem]
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try engineerJSON(["queue", "--mode", taskMode, "--", project, text]) as TaskReceipt }
            DispatchQueue.main.async {
                self.queuing = false
                self.queueButton.isEnabled = self.project.numberOfItems > 0
                switch result {
                case .success(let task):
                    if self.objective.stringValue.trimmingCharacters(in: .whitespacesAndNewlines) == text {
                        self.objective.stringValue = ""
                    }
                    self.status.stringValue = task.queueMessage
                    self.reflect(task)
                    self.reload(preferTask: task.id)
                case .failure(let error): self.status.stringValue = error.localizedDescription
                }
            }
        }
    }

    @objc private func toggleTaskPause() {
        guard let task = selectedTask,
              task.status == "queued" || task.status == "paused" else { return }
        transition(task.status == "paused" ? "resume" : "pause", task: task)
    }

    @objc private func confirmCancelTask() {
        guard cancelButton.isEnabled, let task = selectedTask else { return }
        confirmingCancellation = true
        updateTaskControls()
        let alert = NSAlert()
        alert.messageText = "Cancel this task?"
        alert.informativeText = "The task will stay in your history but will no longer run."
        alert.addButton(withTitle: "Keep task")
        alert.addButton(withTitle: "Cancel task")
        alert.buttons[1].hasDestructiveAction = true
        alert.beginSheetModal(for: panel) { response in
            self.confirmingCancellation = false
            self.updateTaskControls()
            if response == .alertSecondButtonReturn { self.transition("cancel", task: task) }
        }
    }

    private func transition(_ action: String, task: TaskSummary) {
        guard transitionTaskID == nil, runningTaskID != task.id else { return }
        transitionTaskID = task.id
        updateTaskControls()
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try engineerJSON([action, task.id]) as TaskReceipt }
            DispatchQueue.main.async {
                self.transitionTaskID = nil
                switch result {
                case .success(let receipt):
                    switch receipt.status {
                    case "paused": self.status.stringValue = "Task paused."
                    case "queued": self.status.stringValue = "Task resumed and queued."
                    case "cancelled": self.status.stringValue = "Task cancelled."
                    default: self.status.stringValue = "Task status: \(receipt.status)."
                    }
                    self.reflect(receipt)
                case .failure(let error):
                    self.status.stringValue = error.localizedDescription
                    self.updateTaskControls()
                }
                self.reload()
            }
        }
    }

    @objc private func runTask() {
        guard runButton.isEnabled, let task = selectedTask else { return }
        runningTaskID = task.id
        updateTaskControls()
        status.stringValue = "Starting \(task.id)…"
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try runReceipt(task.id) }
            DispatchQueue.main.async {
                self.runningTaskID = nil
                switch result {
                case .success(let receipt):
                    self.status.stringValue = receipt.runMessage
                    self.reflect(receipt)
                case .failure(let error):
                    self.status.stringValue = error.localizedDescription
                    self.updateTaskControls()
                }
                self.reload()
            }
        }
    }
}

final class Mini: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var buttonPanel: NSPanel!
    private var chat: NSPanel!
    private lazy var taskWindow = TaskWindow()
    private let companion = DeskCompanion(frame: NSRect(origin: .zero, size: DeskCompanion.size))
    private let transcript = NSTextView()
    private var chatReactionUntil = Date.distantPast
    private var pollingActivity = false
    private let question = NSTextField()
    private let clipboard = NSButton(checkboxWithTitle: "Attach copied text", target: nil, action: nil)
    private let status = NSTextField(labelWithString: "")
    private let send = NSButton(title: "Send", target: nil, action: nil)
    private var busy = false
    private var refreshing = false
    private var refreshTimer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        let frame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 900, height: 650)
        buttonPanel = NSPanel(
            contentRect: NSRect(origin: companionOrigin(in: frame), size: DeskCompanion.size),
            styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        buttonPanel.level = .floating
        buttonPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        buttonPanel.hidesOnDeactivate = false
        buttonPanel.isOpaque = false
        buttonPanel.backgroundColor = .clear
        buttonPanel.hasShadow = false
        companion.onTap = { [weak self] in self?.toggle() }
        companion.onQuit = { [weak self] in self?.quitMini() }
        buttonPanel.contentView = companion

        chat = NSPanel(contentRect: NSRect(x: frame.maxX - 454, y: frame.minY + 134, width: 442, height: 440),
                       styleMask: [.titled, .closable, .resizable, .utilityWindow],
                       backing: .buffered, defer: false)
        chat.title = "Engineer Chat"
        chat.level = .floating
        chat.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        chat.hidesOnDeactivate = false
        chat.isReleasedWhenClosed = false
        chat.delegate = self
        chat.minSize = NSSize(width: 360, height: 280)

        transcript.isEditable = false
        transcript.isSelectable = true
        transcript.font = .systemFont(ofSize: 14)
        transcript.textContainerInset = NSSize(width: 10, height: 8)
        transcript.isVerticallyResizable = true
        transcript.autoresizingMask = [.width]
        transcript.textContainer?.widthTracksTextView = true
        let scroll = NSScrollView()
        scroll.documentView = transcript
        scroll.hasVerticalScroller = true
        scroll.borderType = .bezelBorder
        question.placeholderString = "Ask Engineer or use Mac Dictation"
        question.target = self
        question.action = #selector(submit)
        send.target = self
        send.action = #selector(submit)
        let quit = NSButton(title: "Quit Mini", target: self, action: #selector(quitMini))
        let controls = NSStackView(views: [question, send])
        controls.orientation = .horizontal
        controls.spacing = 8
        let tasks = NSButton(title: "Tasks", target: self, action: #selector(openTasks))
        let footer = NSStackView(views: [status, tasks, quit])
        footer.orientation = .horizontal
        status.lineBreakMode = .byTruncatingTail
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let stack = NSStackView(views: [scroll, controls, clipboard, footer])
        stack.orientation = .vertical
        stack.spacing = 9
        stack.alignment = .leading
        stack.translatesAutoresizingMaskIntoConstraints = false
        let content = NSView()
        content.addSubview(stack)
        chat.contentView = content
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            stack.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            stack.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -12),
            controls.widthAnchor.constraint(equalTo: stack.widthAnchor),
            footer.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.heightAnchor.constraint(greaterThanOrEqualToConstant: 140)
        ])
        buttonPanel.orderFrontRegardless()
        updateActivity()
        refreshTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.updateActivity()
            if self.chat.isVisible { self.refresh() }
            if self.taskWindow.isVisible { self.taskWindow.reload() }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationDidChangeScreenParameters(_ notification: Notification) {
        guard let frame = NSScreen.main?.visibleFrame else { return }
        buttonPanel.setFrameOrigin(companionOrigin(in: frame))
        if chat.isVisible { positionChat() }
    }

    private func companionOrigin(in frame: NSRect) -> NSPoint {
        NSPoint(x: frame.maxX - DeskCompanion.size.width - 12, y: frame.minY + 10)
    }

    private func positionChat() {
        guard let screen = buttonPanel.screen ?? NSScreen.main else { return }
        let frame = screen.visibleFrame
        let size = chat.frame.size
        let x = max(frame.minX + 8, buttonPanel.frame.maxX - size.width)
        let y = max(frame.minY + 8, min(buttonPanel.frame.maxY + 12, frame.maxY - size.height - 8))
        chat.setFrameOrigin(NSPoint(x: x, y: y))
    }

    @objc private func toggle() {
        if chat.isVisible {
            chat.orderOut(nil)
        } else {
            positionChat()
            NSApp.activate(ignoringOtherApps: true)
            chat.makeKeyAndOrderFront(nil)
            chat.makeFirstResponder(question)
            if !busy { refresh() }
        }
    }

    @objc private func openTasks() { taskWindow.show(beside: chat.frame) }

    @objc private func quitMini() { NSApp.terminate(nil) }

    private func updateActivity() {
        guard !busy, Date() >= chatReactionUntil, !pollingActivity else { return }
        pollingActivity = true
        DispatchQueue.global(qos: .utility).async {
            let stage = (try? engineer(["activity"])).flatMap(Mood.init(rawValue:)) ?? .idle
            DispatchQueue.main.async {
                self.pollingActivity = false
                guard !self.busy, Date() >= self.chatReactionUntil else { return }
                self.companion.mood = stage
            }
        }
    }

    private func refresh() {
        guard !busy, !refreshing else { return }
        refreshing = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { () -> [Turn] in
                let raw = try engineer(["history"])
                return try JSONDecoder().decode([Turn].self, from: Data(raw.utf8))
            }
            DispatchQueue.main.async {
                self.refreshing = false
                guard !self.busy else { return }
                switch result {
                case .success(let turns):
                    let rendered = turns.isEmpty
                        ? "Ask a question to start a conversation."
                        : turns.map { "You\n\($0.question)\n\nEngineer\n\($0.answer)" }.joined(separator: "\n\n")
                    if rendered != self.transcript.string {
                        self.transcript.string = rendered
                        self.transcript.scrollToEndOfDocument(nil)
                    }
                case .failure(let error):
                    self.status.stringValue = error.localizedDescription
                }
            }
        }
    }

    @objc private func submit() {
        let text = question.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !busy else { return }
        let attachClipboard = clipboard.state == .on
        busy = true
        send.isEnabled = false
        clipboard.state = .off
        question.stringValue = ""
        status.stringValue = "Thinking…"
        companion.mood = .thinking
        DispatchQueue.global(qos: .userInitiated).async {
            let command = ["ask"] + (attachClipboard ? ["--clipboard"] : []) + ["--", text]
            let result = Result { try engineer(command) }
            DispatchQueue.main.async {
                self.busy = false
                self.send.isEnabled = true
                switch result {
                case .success:
                    self.status.stringValue = ""
                    self.companion.mood = .done
                    self.chatReactionUntil = Date().addingTimeInterval(5)
                    self.refresh()
                case .failure(let error):
                    self.companion.mood = .failed
                    self.chatReactionUntil = Date().addingTimeInterval(8)
                    self.question.stringValue = text
                    self.status.stringValue = error.localizedDescription
                }
            }
        }
    }
}

if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--render-poses" {
    _ = NSApplication.shared
    let image = NSImage(size: NSSize(width: 448, height: 240))
    image.lockFocus()
    NSColor(srgbRed: 0.16, green: 0.18, blue: 0.21, alpha: 1).setFill()
    NSBezierPath(rect: NSRect(origin: .zero, size: image.size)).fill()
    for (index, mood) in Mood.allCases.enumerated() {
        NSGraphicsContext.saveGraphicsState()
        let place = NSAffineTransform()
        place.translateX(by: CGFloat((index % 4) * 112), yBy: CGFloat((1 - index / 4) * 120))
        place.concat()
        let view = DeskCompanion(frame: NSRect(origin: .zero, size: DeskCompanion.size))
        view.mood = mood
        view.preparePreview()
        view.draw(view.bounds)
        NSGraphicsContext.restoreGraphicsState()
    }
    image.unlockFocus()
    if let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff),
       let png = bitmap.representation(using: .png, properties: [:]) {
        try png.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
    } else {
        exit(1)
    }
} else if CommandLine.arguments.contains("--self-test") {
    _ = NSApplication.shared
    let missing = SnoopyArt.allCases.filter { SnoopyArt.sprites[$0] == nil && SnoopyArt.symbols[$0] == nil }
    if !missing.isEmpty {
        let names = missing.map(\.rawValue).joined(separator: ", ")
        FileHandle.standardError.write(Data("Missing task indicators: \(names)\n".utf8))
        exit(1)
    }
    do {
        try TaskWindow().selfTestTaskControls()
        _ = try engineer(["history"])
        _ = try engineer(["activity"])
        let board: TaskDashboard = try engineerJSON(["dashboard"])
        print("Engineer Mini checked task controls, seven task indicators, and the dashboard (\(board.projects.count) projects).")
    }
    catch { FileHandle.standardError.write(Data(error.localizedDescription.utf8)); exit(1) }
} else {
    let app = NSApplication.shared
    let delegate = Mini()
    app.delegate = delegate
    app.run()
}
