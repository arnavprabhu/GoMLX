// PR 8 — Downloads screen.
//
// Wires the HF downloader endpoints (POST /admin/api/hf/download,
// GET /admin/api/hf/tasks at 2 Hz, cancel / retry / delete, /hf/recommended).
//
// Phase 2 — adds a source selector (HF / ModelScope) at the top. The MS
// branch mirrors the HF flow 1:1 against /admin/api/ms/*. Switching the
// source swaps the form + mirror editor; the task list, recent tasks, and
// suggested-models sections rebind to whichever source is active (their
// underlying DTOs are identical — see MSTaskDTO.swift).

import AppKit
import SwiftUI

/// Active downloader source. Mirrors the HTML admin's `downloaderSource`
/// state at `apps/omlx-web/omlx_web/static/js/dashboard.js:266`.
enum DownloadSource: String, CaseIterable, Hashable, Sendable {
    case recommended, hf, ms

    var label: String {
        switch self {
        case .recommended: return String(localized: "downloads.source.recommended",
                                         defaultValue: "Recommended",
                                         comment: "Source selector option label for hardware-aware recommendations")
        case .hf: return String(localized: "downloads.source.hf",
                                defaultValue: "Hugging Face",
                                comment: "Source selector option label for Hugging Face")
        case .ms: return String(localized: "downloads.source.ms",
                                defaultValue: "ModelScope",
                                comment: "Source selector option label for ModelScope")
        }
    }
}

struct DownloadsScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = DownloadsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ErrorBanner(
                message: vm.displayedError,
                onRetry: { vm.retryLastError(client: services.client) },
                onDismiss: { vm.dismissError() }
            )

            SourceSwitcher(
                source: $vm.source,
                msAvailable: vm.msAvailable
            )

            if vm.source == .hf {
                AddModelSection(
                    sectionTitle: String(localized: "downloads.hf.section.title",
                                         defaultValue: "Add Model from Hugging Face",
                                         comment: "Section heading above the Hugging Face download form"),
                    repoPlaceholder: "mlx-community/Llama-3.2-3B-Instruct-4bit",
                    mirrorPlaceholder: String(localized: "downloads.hf.mirror.placeholder",
                                              defaultValue: "https://hf-mirror.com  (empty = huggingface.co)",
                                              comment: "Placeholder for the HF mirror endpoint input"),
                    sourceLabel: DownloadSource.hf.label,
                    repoText: $vm.repoText,
                    isStarting: vm.isStarting,
                    mirrorHost: vm.mirrorHost,
                    mirrorIsCustom: vm.mirrorIsCustom,
                    isEditingMirror: $vm.isEditingMirror,
                    mirrorDraft: $vm.mirrorDraft,
                    mirrorBusy: vm.mirrorBusy,
                    searchResults: vm.searchResults,
                    searchLoading: vm.searchLoading,
                    searchError: vm.searchError,
                    searchDismissed: vm.searchDismissed,
                    memoryFitBudget: vm.memoryFitBudget,
                    onSubmit: { vm.requestDownload(client: services.client) },
                    onSaveMirror: { vm.saveMirror(client: services.client) },
                    onResetMirror: { vm.resetMirror(client: services.client) },
                    onPickResult: { vm.pickSearchResult($0) },
                    onDismissSearch: { vm.dismissSearch() },
                    onRetrySearch: { vm.retrySearch(client: services.client) },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
                .onChange(of: vm.repoText) { _, newValue in
                    vm.updateSearch(query: newValue, client: services.client)
                }
                .onChange(of: vm.hfModelFormat) { _, _ in
                    vm.updateSearch(query: vm.repoText, client: services.client)
                    Task { await vm.loadRecommended(client: services.client) }
                }
            } else if vm.source == .ms {
                AddModelSection(
                    sectionTitle: String(localized: "downloads.ms.section.title",
                                         defaultValue: "Add Model from ModelScope",
                                         comment: "Section heading above the ModelScope download form"),
                    repoPlaceholder: "mlx-community/Qwen2.5-7B-Instruct-4bit",
                    mirrorPlaceholder: String(localized: "downloads.ms.mirror.placeholder",
                                              defaultValue: "https://modelscope.cn  (empty = ModelScope default)",
                                              comment: "Placeholder for the ModelScope mirror endpoint input"),
                    sourceLabel: DownloadSource.ms.label,
                    repoText: $vm.msRepoText,
                    isStarting: vm.isStarting,
                    mirrorHost: vm.msMirrorHost,
                    mirrorIsCustom: vm.msMirrorIsCustom,
                    isEditingMirror: $vm.isEditingMsMirror,
                    mirrorDraft: $vm.msMirrorDraft,
                    mirrorBusy: vm.msMirrorBusy,
                    searchResults: vm.msSearchResults,
                    searchLoading: vm.msSearchLoading,
                    searchError: vm.msSearchError,
                    searchDismissed: vm.msSearchDismissed,
                    memoryFitBudget: vm.memoryFitBudget,
                    onSubmit: { vm.startDownload(client: services.client) },
                    onSaveMirror: { vm.saveMsMirror(client: services.client) },
                    onResetMirror: { vm.resetMsMirror(client: services.client) },
                    onPickResult: { vm.pickMsSearchResult($0) },
                    onDismissSearch: { vm.dismissMsSearch() },
                    onRetrySearch: { vm.retryMsSearch(client: services.client) },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
                .onChange(of: vm.msRepoText) { _, newValue in
                    vm.updateMsSearch(query: newValue, client: services.client)
                }
            }

            ActiveDownloadsSection(
                tasks: vm.activeTasks,
                onPause: { id in vm.pause(taskId: id, client: services.client) },
                onResume: { id in vm.resume(taskId: id, client: services.client) },
                onCancel: { id in vm.cancel(taskId: id, client: services.client) },
                onRemove: { id in vm.remove(taskId: id, client: services.client) }
            )

            CompletedTasksSection(
                tasks: vm.terminalTasks,
                isHuggingFaceSource: vm.source != .ms,
                onRetry: { id in vm.retry(taskId: id, client: services.client) },
                onRemove: { id in vm.remove(taskId: id, client: services.client) },
                onShowCard: { repo in vm.showModelCard(repoId: repo) },
                onConfigureToken: {
                    services.requestedServerAnchor = .hfToken
                    services.requestedSection = .server
                }
            )

            if vm.source == .recommended {
                HardwareRecommendedSection(
                    recommendations: vm.hardwareRecommendations,
                    isLoading: vm.hardwareRecommendationsLoading,
                    error: vm.hardwareRecommendationsError,
                    isStarting: vm.isStarting,
                    onDownload: { repo in vm.startDownload(repo: repo, client: services.client) },
                    onRefresh: { Task { await vm.loadHardwareRecommendations(client: services.client) } },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
            } else {
                SuggestedSection(
                    models: vm.sortedRecommended,
                    sort: $vm.recommendedSort,
                    format: vm.source == .hf ? $vm.hfModelFormat : nil,
                    isLoading: vm.recommendedLoading,
                    memoryFitBudget: vm.memoryFitBudget,
                    onGet: { repo in vm.requestDownload(repo: repo, client: services.client) },
                    onRefresh: { Task { await vm.loadRecommended(client: services.client) } },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
            }
        }
        .task { await vm.start(client: services.client) }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            vm.handleAppDidBecomeActive()
        }
        .onDisappear { vm.stop() }
        .sheet(item: $vm.modelCardTarget) { target in
            ModelCardSheet(
                target: target,
                client: services.client,
                memoryFitBudget: vm.memoryFitBudget,
                onDownload: { repo, files in
                    // Sheet dismisses itself before this fires; the
                    // download lands in the Active section under
                    // whichever source the sheet was opened from.
                    vm.startDownload(repo: repo, files: files, client: services.client)
                }
            )
        }
    }
}

// MARK: - Source switcher

/// HF / ModelScope tabs pinned at the top of Downloads, rendered as a
/// centered segmented control — the macOS convention for top-of-pane tabs
/// (System Settings › Trackpad, Finder settings). When the server's
/// modelscope SDK isn't installed (`/admin/api/ms/status` returns
/// `available: false`), the MS option is disabled with a note underneath
/// rather than hidden — so a user looking for it can see why it's not
/// usable.
private struct SourceSwitcher: View {
    @Binding var source: DownloadSource
    let msAvailable: Bool

    private var availableSources: [DownloadSource] {
        msAvailable ? DownloadSource.allCases : [.recommended, .hf]
    }

    var body: some View {
        VStack(spacing: 6) {
            Segmented(
                selection: $source,
                options: availableSources.map { ($0, $0.label) }
            )
            // A fixed frame makes the picker split the width into equal
            // tab-sized segments instead of hugging the labels.
            .frame(width: msAvailable ? 360 : 280)
            if !msAvailable {
                Text(String(localized: "downloads.source.ms_unavailable",
                            defaultValue: "ModelScope SDK unavailable in this build",
                            comment: "Note shown under the source switcher when the ModelScope SDK isn't installed"))
                    .font(.omlxText(10.5))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 14)
        .padding(.top, 4)
        .padding(.bottom, 8)
    }
}

// MARK: - Add model

private struct AddModelSection: View {
    let sectionTitle: String
    let repoPlaceholder: String
    let mirrorPlaceholder: String
    let sourceLabel: String
    @Binding var repoText: String
    let isStarting: Bool
    let mirrorHost: String
    let mirrorIsCustom: Bool
    @Binding var isEditingMirror: Bool
    @Binding var mirrorDraft: String
    let mirrorBusy: Bool
    let searchResults: [HFModelInfo]
    let searchLoading: Bool
    let searchError: String?
    let searchDismissed: Bool
    let memoryFitBudget: MemoryFitBudget?
    let onSubmit: () -> Void
    let onSaveMirror: () -> Void
    let onResetMirror: () -> Void
    let onPickResult: (HFModelInfo) -> Void
    let onDismissSearch: () -> Void
    let onRetrySearch: () -> Void
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme
    @FocusState private var mirrorFocused: Bool

    private var showsDropdown: Bool {
        !searchDismissed && (searchLoading || !searchResults.isEmpty || searchError != nil)
    }

    var body: some View {
        SectionHeader(sectionTitle)

        ListGroup {
            FreeRow(isLast: true) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        TextInput(
                            text: $repoText,
                            placeholder: repoPlaceholder,
                            mono: true
                        )
                        .frame(maxWidth: .infinity)
                        .onSubmit(onSubmit)
                        if searchLoading {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.trailing, 2)
                        }
                        Button {
                            onSubmit()
                        } label: {
                            Label(String(localized: "downloads.button.download",
                                         defaultValue: "Download",
                                         comment: "Primary button that starts downloading the entered repo"),
                                  systemImage: "icloud.and.arrow.down")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(repoText.isEmpty || isStarting)
                    }
                    if showsDropdown {
                        SearchDropdown(
                            results: searchResults,
                            isLoading: searchLoading,
                            searchError: searchError,
                            sourceLabel: sourceLabel,
                            memoryFitBudget: memoryFitBudget,
                            onPick: onPickResult,
                            onDismiss: onDismissSearch,
                            onRetry: onRetrySearch,
                            onShowCard: onShowCard
                        )
                    }
                    if isEditingMirror {
                        mirrorEditor
                    } else {
                        mirrorSummary
                    }
                }
            }
        }
    }

    private var mirrorSummary: some View {
        HStack(spacing: 8) {
            Image(systemName: "globe")
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            Text(String(localized: "downloads.mirror.label",
                        defaultValue: "Mirror:",
                        comment: "Inline label preceding the mirror host on the Downloads screen"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textTertiary)
            Text(mirrorHost)
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
            if mirrorIsCustom {
                Text(String(localized: "downloads.mirror.custom",
                            defaultValue: "custom",
                            comment: "Badge shown next to the mirror host when the user has configured a custom endpoint"))
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                    .foregroundStyle(theme.blueDot)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(theme.blueDot.opacity(0.12))
                    .clipShape(Capsule())
            }
            Spacer(minLength: 8)
            Button(String(localized: "downloads.mirror.configure",
                          defaultValue: "Configure mirror…",
                          comment: "Button that opens the inline mirror editor")) {
                mirrorDraft = mirrorIsCustom ? mirrorHost : ""
                isEditingMirror = true
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy)
        }
    }

    private var mirrorEditor: some View {
        HStack(spacing: 8) {
            TextInput(
                text: $mirrorDraft,
                placeholder: mirrorPlaceholder,
                mono: true
            )
            .frame(maxWidth: .infinity)
            .focused($mirrorFocused)
            .onSubmit { onSaveMirror() }
            Button(String(localized: "downloads.mirror.reset",
                          defaultValue: "Reset",
                          comment: "Button that clears the mirror endpoint back to the default")) {
                mirrorDraft = ""
                onResetMirror()
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy || (!mirrorIsCustom && mirrorDraft.isEmpty))
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button")) {
                isEditingMirror = false
                mirrorDraft = ""
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(mirrorBusy)
            Button(String(localized: "common.save",
                          defaultValue: "Save",
                          comment: "Generic save button")) { onSaveMirror() }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(mirrorBusy)
        }
        .onAppear { mirrorFocused = true }
    }
}

// MARK: - Search dropdown

private struct SearchDropdown: View {
    let results: [HFModelInfo]
    let isLoading: Bool
    let searchError: String?
    let sourceLabel: String
    let memoryFitBudget: MemoryFitBudget?
    let onPick: (HFModelInfo) -> Void
    let onDismiss: () -> Void
    let onRetry: () -> Void
    /// Reveal a small `info.circle` action on the hovered row. Skipped
    /// from the always-visible button family because each dropdown row
    /// is itself a Button (`onPick`); a permanent trailing icon would
    /// crowd the dense row and confuse "did the user mean to pick this
    /// or open the card?". Finder-style hover reveal sidesteps both
    /// problems.
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var hoveredId: String?

    /// Cap visible rows at 8 — anything more is noise and the user can keep
    /// typing to narrow further. The HF API returns up to `limit` items
    /// (20 by default in the VM), we just truncate the visible slice.
    private var visible: ArraySlice<HFModelInfo> { results.prefix(8) }

    var body: some View {
        VStack(spacing: 0) {
            if results.isEmpty && isLoading {
                HStack(spacing: 8) {
                    Text(String(localized: "downloads.search.loading",
                                defaultValue: "Searching…",
                                comment: "Placeholder shown inside the autocomplete dropdown while a search is in flight"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                    Spacer()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
            } else if results.isEmpty, let searchError {
                HStack(alignment: .center, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.redDot)
                    Text(String(localized: "downloads.search.error",
                                defaultValue: "Could not reach \(sourceLabel) search. You can still paste a full repo ID to download.",
                                comment: "Inline error message shown inside the autocomplete dropdown when model search fails"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .help(searchError)
                    Spacer(minLength: 8)
                    Button(String(localized: "common.retry",
                                  defaultValue: "Retry",
                                  comment: "Button label to retry a failed operation"),
                           action: onRetry)
                        .buttonStyle(.omlx(.plain, size: .small))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
            } else {
                ForEach(Array(visible.enumerated()), id: \.element.repoId) { idx, m in
                    // Two distinct tap targets in a single HStack:
                    //   1. row Button (left) — selects this result for download
                    //   2. info Button (right, hover-only) — opens the model card
                    // On hover we also hide the downloads count so the icon
                    // slots into the trailing area cleanly instead of overlapping.
                    HStack(spacing: 0) {
                        Button {
                            onPick(m)
                        } label: {
                            row(model: m, isHovered: hoveredId == m.repoId)
                        }
                        .buttonStyle(.plain)
                        .frame(maxWidth: .infinity)
                        if hoveredId == m.repoId {
                            Button {
                                onShowCard(m.repoId)
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 12))
                                    .foregroundStyle(theme.textSecondary)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(String(localized: "downloads.button.show_card",
                                         defaultValue: "View model card",
                                         comment: "Tooltip on the info button that opens a model's README sheet"))
                            .transition(.opacity)
                        }
                    }
                    .onHover { hovering in
                        withAnimation(.easeOut(duration: 0.1)) {
                            hoveredId = hovering ? m.repoId : nil
                        }
                    }
                    if idx < visible.count - 1 {
                        Divider().opacity(0.4)
                    }
                }
            }
        }
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .onExitCommand(perform: onDismiss)
    }

    private func row(model m: HFModelInfo, isHovered: Bool) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            VStack(alignment: .leading, spacing: 1) {
                Text(m.repoId)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let detail = secondaryLine(m) {
                    Text(detail)
                        .font(.omlxText(10.5))
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 6)
            let fitAssessment = MemoryFitEvaluator.evaluate(
                sizeBytes: m.size,
                budget: memoryFitBudget
            )
            let showsDownloads = !isHovered && (m.downloads ?? 0) > 0
            if fitAssessment.status != .unknown {
                MemoryFitBadge(assessment: fitAssessment)
                    .padding(.trailing, isHovered ? 4 : (showsDownloads ? 0 : 12))
            }
            // Hide the downloads count on hover so the trailing slot is
            // free for the info button (rendered as a sibling outside
            // this row Button so its tap doesn't fall through to onPick).
            if showsDownloads, let downloads = m.downloads {
                Text(CountFormat.count(downloads))
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.textTertiary)
                    .padding(.trailing, 12)
            }
        }
        .padding(.leading, 12)
        .padding(.vertical, 6)
        .contentShape(Rectangle())
    }

    private func secondaryLine(_ m: HFModelInfo) -> String? {
        var parts: [String] = []
        if let p = m.paramsFormatted, !p.isEmpty { parts.append(p) }
        if let s = m.sizeFormatted, !s.isEmpty { parts.append(s) }
        if let arch = m.architecture { parts.append("GGUF · \(arch)") }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

// MARK: - Active downloads

private struct ActiveDownloadsSection: View {
    let tasks: [HFTaskDTO]
    let onPause: (String) -> Void
    let onResume: (String) -> Void
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "downloads.active.title",
                   defaultValue: "Active Downloads",
                   comment: "Section heading for the list of in-progress downloads"),
            subtitle: tasks.isEmpty
                ? String(localized: "downloads.active.subtitle.empty",
                         defaultValue: "No active tasks",
                         comment: "Subtitle for Active Downloads when there are none")
                : String(localized: "downloads.active.subtitle.running",
                         defaultValue: "\(tasks.count) running",
                         comment: "Subtitle for Active Downloads; placeholder is the count of running tasks")
        )

        if !tasks.isEmpty {
            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Image(systemName: "icloud.and.arrow.down")
                                    .font(.system(size: 12))
                                    .foregroundStyle(task.statusEnum == .paused ? theme.amberDot : theme.blueDot)
                                Text(task.ggufFilesText.map { "\(task.repoId) · \($0)" } ?? task.repoId)
                                    .font(.omlxMono(DesignTokens.FontSize.callout))
                                    .foregroundStyle(theme.text)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Spacer(minLength: 4)
                                if task.statusEnum != .paused, let speed = task.speedText {
                                    Text(speed)
                                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.blueDot)
                                }
                                Text(String(localized: "downloads.progress.bytes",
                                            defaultValue: "\(Int(task.progress))% · \(ByteFormat.binary(task.downloadedSize)) of \(ByteFormat.binary(task.totalSize))",
                                            comment: "Per-row progress line during downloads. Placeholders: percent, bytes downloaded, total bytes"))
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textSecondary)
                                if task.statusEnum != .paused, let eta = task.etaText {
                                    Text(String(localized: "downloads.progress.eta",
                                                defaultValue: "\(eta) left",
                                                comment: "Remaining download time after the progress line. Placeholder: duration such as 2h 30m"))
                                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                if task.statusEnum == .pending || task.statusEnum == .downloading {
                                    Button {
                                        onPause(task.taskId)
                                    } label: {
                                        Image(systemName: "pause.fill")
                                            .font(.system(size: 11))
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "downloads.pause.help",
                                                 defaultValue: "Pause",
                                                 comment: "Tooltip on the Pause button for an active or queued download"))
                                } else if task.statusEnum == .paused {
                                    Button {
                                        onResume(task.taskId)
                                    } label: {
                                        Image(systemName: "play.fill")
                                            .font(.system(size: 11))
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "downloads.resume.help",
                                                 defaultValue: "Resume",
                                                 comment: "Tooltip on the Resume button for a paused download"))
                                }
                                if task.statusEnum == .pending || task.statusEnum == .downloading || task.statusEnum == .paused {
                                    Button {
                                        onCancel(task.taskId)
                                    } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 11))
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "downloads.cancel.help",
                                                 defaultValue: "Cancel",
                                                 comment: "Tooltip on the X button that cancels a download task"))
                                }
                                if task.statusEnum == .paused || (task.statusEnum != .pending && task.statusEnum != .downloading) {
                                    Button {
                                        onRemove(task.taskId)
                                    } label: {
                                        Image(systemName: "trash")
                                            .font(.system(size: 11))
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "downloads.remove.help",
                                                 defaultValue: "Remove",
                                                 comment: "Tooltip on the trash button that removes a download task from the list"))
                                }
                            }
                            ProgressBar(
                                progress: task.progress / 100,
                                colors: task.statusEnum == .paused
                                    ? [theme.amberDot, theme.amberDot]
                                    : [Color(rgb24: 0x0A84FF), Color(rgb24: 0x5E5CE6)]
                            )
                            HStack(spacing: 12) {
                                StatusChip(task: task)
                                if !task.error.isEmpty {
                                    Text(task.error)
                                        .font(.omlxMono(10.5))
                                        .foregroundStyle(theme.redDot)
                                        .lineLimit(2)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private struct StatusChip: View {
    let task: HFTaskDTO
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch task.statusEnum {
            case .downloading: return (theme.blueDot,
                                       String(localized: "downloads.status.downloading",
                                              defaultValue: "Downloading",
                                              comment: "Status chip label while a download is actively transferring bytes"))
            case .pending:     return (theme.amberDot,
                                       String(localized: "downloads.status.queued",
                                              defaultValue: "Queued",
                                              comment: "Status chip label for a download waiting to start"))
            case .completed:   return (theme.greenDot,
                                       String(localized: "downloads.status.completed",
                                              defaultValue: "Completed",
                                              comment: "Status chip label for a finished download"))
            case .failed:      return (theme.redDot,
                                       String(localized: "downloads.status.failed",
                                              defaultValue: "Failed",
                                              comment: "Status chip label for a download that errored out"))
            case .cancelled:   return (theme.textTertiary,
                                       String(localized: "downloads.status.cancelled",
                                              defaultValue: "Cancelled",
                                              comment: "Status chip label for a download cancelled by the user"))
            case .paused:      return (theme.amberDot,
                                       String(localized: "downloads.status.paused",
                                              defaultValue: "Paused",
                                              comment: "Status chip label for a paused download"))
            case .none:        return (theme.textTertiary, task.status.capitalized)
            }
        }()
        StatusPill(status: .custom(color: cfg.0, label: cfg.1, fillBg: true))
    }
}

// MARK: - Completed / Failed tasks

private struct CompletedTasksSection: View {
    let tasks: [HFTaskDTO]
    let isHuggingFaceSource: Bool
    let onRetry: (String) -> Void
    let onRemove: (String) -> Void
    /// Open the model-card sheet for a row. Source is resolved by the VM
    /// from the active downloader tab.
    let onShowCard: (String) -> Void
    let onConfigureToken: () -> Void

    var body: some View {
        if tasks.isEmpty { EmptyView() } else {
            SectionHeader(String(localized: "downloads.recent.title",
                                  defaultValue: "Recent Tasks",
                                  comment: "Section heading for recently completed or failed downloads"),
                          subtitle: String(localized: "downloads.recent.subtitle",
                                           defaultValue: "Recent: \(tasks.count)",
                                           comment: "Subtitle for Recent Tasks; placeholder is the count of recent terminal tasks"))
            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        RecentTaskRow(
                            task: task,
                            isHuggingFaceSource: isHuggingFaceSource,
                            onRetry: { onRetry(task.taskId) },
                            onRemove: { onRemove(task.taskId) },
                            onShowCard: { onShowCard(task.repoId) },
                            onConfigureToken: onConfigureToken
                        )
                    }
                }
            }
        }
    }
}

private struct RecentTaskRow: View {
    let task: HFTaskDTO
    let isHuggingFaceSource: Bool
    let onRetry: () -> Void
    let onRemove: () -> Void
    let onShowCard: () -> Void
    let onConfigureToken: () -> Void

    @Environment(\.omlxTheme) private var theme

    private var trimmedError: String {
        task.error.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        if trimmedError.isEmpty {
            headerRow
        } else {
            VStack(alignment: .leading, spacing: 8) {
                headerRow
                RecentTaskErrorStrip(
                    rawError: task.error,
                    displayError: trimmedError,
                    showConfigureToken: isHuggingFaceSource && task.isHuggingFaceAuthError,
                    onConfigureToken: onConfigureToken
                )
            }
        }
    }

    private var headerRow: some View {
        let removeTaskHelp = String(localized: "downloads.button.remove_task",
                                    defaultValue: "Remove task",
                                    comment: "Tooltip on the trash button that removes a task from Recent Tasks")
        return HStack(spacing: 8) {
            StatusChip(task: task)
            Text(task.ggufFilesText.map { "\(task.repoId) · \($0)" } ?? task.repoId)
                .font(.omlxMono(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.text)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: 4)
            if task.statusEnum == .failed || task.statusEnum == .cancelled {
                Button(String(localized: "downloads.button.retry",
                              defaultValue: "Retry",
                              comment: "Button label that re-runs a failed or cancelled download"),
                       action: onRetry)
                    .buttonStyle(.omlx(.normal, size: .small))
            }
            Button(action: onShowCard) {
                Image(systemName: "info.circle")
                    .font(.system(size: 11))
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .help(String(localized: "downloads.button.show_card",
                         defaultValue: "View model card",
                         comment: "Tooltip on the info button that opens a model's README sheet"))
            Button(action: onRemove) {
                Image(systemName: "trash")
                    .font(.system(size: 11))
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .help(removeTaskHelp)
            .accessibilityLabel(removeTaskHelp)
        }
    }
}

private struct RecentTaskErrorStrip: View {
    let rawError: String
    let displayError: String
    let showConfigureToken: Bool
    let onConfigureToken: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var isExpanded = false
    @State private var copied = false
    @State private var copyResetTask: Task<Void, Never>?

    private var isLongError: Bool {
        displayError.count > 140 || displayError.contains("\n")
    }

    var body: some View {
        HStack(alignment: isExpanded ? .top : .center, spacing: 10) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: "exclamationmark.triangle")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.redDot)
                    .padding(.top, 1)
                VStack(alignment: .leading, spacing: 4) {
                    Text(displayError)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.text)
                        .lineLimit(isExpanded ? nil : 3)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .help(displayError)
                    if isLongError {
                        Button {
                            withAnimation(.easeOut(duration: 0.15)) {
                                isExpanded.toggle()
                            }
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 9, weight: .semibold))
                                Text(isExpanded
                                     ? String(localized: "downloads.error.show_less",
                                              defaultValue: "Show less",
                                              comment: "Button that collapses an expanded download error message")
                                     : String(localized: "downloads.error.show_more",
                                              defaultValue: "Show more",
                                              comment: "Button that expands a truncated download error message"))
                            }
                            .foregroundStyle(theme.textSecondary)
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                    }
                }
            }
            HStack(spacing: 6) {
                if showConfigureToken {
                    Button(String(localized: "downloads.error.configure_token",
                                  defaultValue: "Configure Token",
                                  comment: "Button on a gated Hugging Face download failure that opens the Server screen token setting"),
                           action: onConfigureToken)
                        .buttonStyle(.omlx(.normal, size: .small))
                }
                Button(action: copyError) {
                    Text(copied
                         ? String(localized: "downloads.error.copied",
                                  defaultValue: "Copied",
                                  comment: "Short confirmation label shown briefly after copying a download error message")
                         : String(localized: "downloads.error.copy",
                                  defaultValue: "Copy Error",
                                  comment: "Button on a failed download row that copies the full error message to the clipboard"))
                }
                .buttonStyle(.omlx(.normal, size: .small))
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(theme.redDot.opacity(theme.isDark ? 0.14 : 0.08))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.redDot.opacity(0.28), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onDisappear { copyResetTask?.cancel() }
    }

    private func copyError() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(rawError, forType: .string)
        copied = true
        copyResetTask?.cancel()
        copyResetTask = Task {
            try? await Task.sleep(for: .milliseconds(1500))
            guard !Task.isCancelled else { return }
            copied = false
        }
    }
}

// MARK: - Hardware-aware recommendations

private struct HardwareRecommendedSection: View {
    let recommendations: HFRecommendationsResponse?
    let isLoading: Bool
    let error: String?
    let isStarting: Bool
    let onDownload: (String) -> Void
    let onRefresh: () -> Void
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if isLoading && recommendations == nil {
            SectionHeader(String(localized: "downloads.recommended.title",
                                  defaultValue: "Recommended for this Mac",
                                  comment: "Section heading for hardware-aware recommendations"))
            ListGroup {
                FreeRow(isLast: true) {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text(String(localized: "downloads.recommended.loading",
                                    defaultValue: "Checking which models fit this Mac…",
                                    comment: "Placeholder shown while hardware-aware recommendations are fetching"))
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 14)
                }
            }
        } else if let error, recommendations == nil {
            SectionHeader(String(localized: "downloads.recommended.title",
                                  defaultValue: "Recommended for this Mac",
                                  comment: "Section heading for hardware-aware recommendations"))
            ListGroup {
                FreeRow(isLast: true) {
                    VStack(spacing: 8) {
                        Text(error)
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textSecondary)
                        Button(String(localized: "downloads.recommended.retry",
                                      defaultValue: "Try again",
                                      comment: "Retry button when loading hardware recommendations fails")) {
                            onRefresh()
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 14)
                }
            }
        } else if let rec = recommendations {
            macSummarySection(rec)

            recommendationGroup(
                title: String(localized: "downloads.recommended.best.title",
                              defaultValue: "Best for your Mac",
                              comment: "Recommended section heading for best-fit models"),
                subtitle: String(localized: "downloads.recommended.best.subtitle",
                                 defaultValue: "Fits current memory limits with room for long chats",
                                 comment: "Subtitle for the Best for your Mac section"),
                items: rec.sections.best,
                emptyMessage: String(localized: "downloads.recommended.best.empty",
                                     defaultValue: "No models fit with the current memory limits.",
                                     comment: "Empty state when no model fits the current Mac budget")
            )

            if !rec.sections.bigger.isEmpty {
                recommendationGroup(
                    title: String(localized: "downloads.recommended.bigger.title",
                                  defaultValue: "Bigger model, fewer bits",
                                  comment: "Recommended section heading for larger lower-bit models"),
                    subtitle: nil,
                    items: rec.sections.bigger,
                    emptyMessage: nil
                )
            }

            if !rec.sections.precise.isEmpty {
                recommendationGroup(
                    title: String(localized: "downloads.recommended.precise.title",
                                  defaultValue: "Same model, more bits",
                                  comment: "Recommended section heading for higher-precision builds"),
                    subtitle: nil,
                    items: rec.sections.precise,
                    emptyMessage: nil
                )
            }

            if !rec.sections.faster.isEmpty {
                recommendationGroup(
                    title: String(localized: "downloads.recommended.faster.title",
                                  defaultValue: "Faster, but less capable",
                                  comment: "Recommended section heading for smaller faster models"),
                    subtitle: nil,
                    items: rec.sections.faster,
                    emptyMessage: nil
                )
            }

            if !rec.sections.unlock.isEmpty {
                recommendationGroup(
                    title: String(localized: "downloads.recommended.unlock.title",
                                  defaultValue: "Unlock bigger models",
                                  comment: "Recommended section heading for models unlocked by raising memory limits"),
                    subtitle: String(localized: "downloads.recommended.unlock.subtitle",
                                     defaultValue: "Fits after raising memory guard or GPU wired limit",
                                     comment: "Subtitle for Unlock bigger models section"),
                    items: rec.sections.unlock,
                    emptyMessage: nil
                )
            }

            if let authors = rec.authors, !authors.isEmpty {
                Text(authors.map { "huggingface.co/\($0)" }.joined(separator: " · "))
                    .font(.omlxText(10.5))
                    .foregroundStyle(theme.textTertiary)
                    .padding(.horizontal, 18)
                    .padding(.top, 10)
                    .padding(.bottom, 4)
            }
        }
    }

    @ViewBuilder
    private func macSummarySection(_ rec: HFRecommendationsResponse) -> some View {
        SectionHeader(
            String(localized: "downloads.recommended.your_mac",
                   defaultValue: "Your Mac",
                   comment: "Section heading for the Mac hardware and memory summary"),
            subtitle: rec.stale == true
                ? String(localized: "downloads.recommended.stale",
                         defaultValue: "Showing cached catalog",
                         comment: "Subtitle when hardware recommendations fell back to cached catalog")
                : nil
        ) {
            Button {
                onRefresh()
            } label: {
                Image(systemName: "arrow.clockwise")
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(isLoading)
        }

        ListGroup {
            FreeRow(isLast: true) {
                HStack(spacing: 12) {
                    ModelIconTile(systemSymbol: "cpu")
                    VStack(alignment: .leading, spacing: 2) {
                        Text(chipLine(rec.device))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                            .foregroundStyle(theme.text)
                        Text(memoryLine(rec))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 8)
                    VStack(alignment: .trailing, spacing: 2) {
                        Text(ByteFormat.binary(rec.memory.scenarios.now.usableBytes))
                            .font(.omlxMono(DesignTokens.FontSize.body, weight: .semibold))
                            .foregroundStyle(theme.text)
                        Text(String(localized: "downloads.recommended.usable",
                                    defaultValue: "usable for models + chat",
                                    comment: "Caption beneath usable memory bytes on Your Mac card"))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textTertiary)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func recommendationGroup(
        title: String,
        subtitle: String?,
        items: [RecommendationItemDTO],
        emptyMessage: String?
    ) -> some View {
        SectionHeader(title, subtitle: subtitle)
        ListGroup {
            if items.isEmpty, let emptyMessage {
                FreeRow(isLast: true) {
                    Text(emptyMessage)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.vertical, 12)
                }
            } else {
                ForEach(Array(items.enumerated()), id: \.element.id) { idx, item in
                    FreeRow(isLast: idx == items.count - 1) {
                        HStack(spacing: 10) {
                            ModelIconTile(systemSymbol: item.isGoMLX ? "bolt.fill" : "cpu")
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(item.name)
                                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                        .foregroundStyle(theme.text)
                                        .lineLimit(1)
                                    quantBadge(item.displayQuantLabel, isGoMLX: item.isGoMLX)
                                    if item.isGoMLX {
                                        quantBadge("GoMLX NAX", isGoMLX: true, accent: theme.blueDot)
                                    }
                                    if item.vision {
                                        quantBadge("Vision", isGoMLX: false)
                                    }
                                    if item.mtp {
                                        quantBadge("MTP", isGoMLX: false)
                                    }
                                }
                                Text(itemDetailLine(item))
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer(minLength: 8)
                            Button {
                                onShowCard(item.repoId)
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help(String(localized: "downloads.button.show_card",
                                         defaultValue: "View model card",
                                         comment: "Tooltip on the info button that opens a model's README sheet"))
                            Button {
                                onDownload(item.repoId)
                            } label: {
                                Label(String(localized: "downloads.suggested.get",
                                             defaultValue: "Get",
                                             comment: "Compact button label that starts downloading a suggested model"),
                                      systemImage: "icloud.and.arrow.down")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                            .disabled(isStarting)
                        }
                    }
                }
            }
        }
    }

    private func quantBadge(_ label: String, isGoMLX: Bool, accent: Color? = nil) -> some View {
        let color = accent ?? (isGoMLX ? theme.greenDot : theme.textSecondary)
        let bg = accent.map { $0.opacity(0.14) }
            ?? (isGoMLX ? theme.greenDot.opacity(0.14) : theme.controlBg)
        return Text(label)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 1.5)
            .background(Capsule().fill(bg))
    }

    private func chipLine(_ device: RecommendationDeviceDTO) -> String {
        if let cores = device.gpuCores {
            return "\(device.chip) · \(cores)-core GPU"
        }
        return device.chip
    }

    private func memoryLine(_ rec: HFRecommendationsResponse) -> String {
        let total = ByteFormat.binary(rec.memory.totalBytes)
        return "\(total) unified · \(rec.device.bandwidthGbps) GB/s · Guard: \(rec.memory.tier)"
    }

    private func formatContext(_ tokens: Int) -> String {
        if tokens >= 1024 {
            return "\(tokens / 1024)K"
        }
        return "\(tokens)"
    }

    private func itemDetailLine(_ item: RecommendationItemDTO) -> String {
        let paramsB = Double(item.totalParams) / 1e9
        let paramsText = paramsB >= 10 ? String(format: "%.0fB", paramsB) : String(format: "%.1fB", paramsB)
        var parts = [
            item.moe ? "MoE \(paramsText)" : "Dense \(paramsText)",
            ByteFormat.binary(item.residentBytes),
            "~\(formatContext(item.maxContext)) ctx",
            String(format: "~%.0f tok/s", item.tokensPerSecond),
        ]
        if item.downloads > 0 {
            parts.append("\(CountFormat.count(item.downloads)) ↓")
        }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Suggested

private struct SuggestedSection: View {
    let models: [HFModelInfo]
    @Binding var sort: SuggestedSort
    /// HF repo format filter; nil hides the picker (ModelScope).
    let format: Binding<HFModelFormat>?
    let isLoading: Bool
    let memoryFitBudget: MemoryFitBudget?
    let onGet: (String) -> Void
    let onRefresh: () -> Void
    /// Open the model-card sheet for a row. Same intent as the equivalent
    /// callback on CompletedTasksSection.
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(String(localized: "downloads.suggested.title",
                              defaultValue: "Suggested Models",
                              comment: "Section heading for the recommended-models section"),
                      subtitle: hint) {
            HStack(spacing: 6) {
                if let format {
                    Popup(
                        "downloads.format.label",
                        selection: format,
                        width: .controlMedium,
                        options: HFModelFormat.allCases.map { ($0, $0.label) }
                    )
                }
                Popup(
                    selection: $sort,
                    width: .controlMedium,
                    options: SuggestedSort.allCases.map { ($0, $0.label) }
                )
                Button {
                    onRefresh()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(isLoading)
            }
        }

        ListGroup {
            if isLoading && models.isEmpty {
                FreeRow(isLast: true) {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text(String(localized: "downloads.suggested.loading",
                                    defaultValue: "Loading recommendations…",
                                    comment: "Placeholder shown while the recommended-models list is fetching"))
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 14)
                }
            } else if models.isEmpty {
                FreeRow(isLast: true) {
                    Text(String(localized: "downloads.suggested.empty",
                                defaultValue: "No suggestions available right now.",
                                comment: "Empty-state message for the Suggested Models section"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.vertical, 14)
                }
            } else {
                ForEach(Array(models.prefix(15).enumerated()), id: \.element.id) { idx, m in
                    let isLast = idx == min(models.count, 15) - 1
                    FreeRow(isLast: isLast) {
                        HStack(spacing: 10) {
                            ModelIconTile(systemSymbol: "cpu")
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.repoId)
                                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                    .foregroundStyle(theme.text)
                                    .lineLimit(1)
                                    .truncationMode(.tail)
                                Text(secondaryLine(for: m))
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer(minLength: 8)
                            MemoryFitBadge(sizeBytes: m.size, budget: memoryFitBudget)
                            Button {
                                onShowCard(m.repoId)
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help(String(localized: "downloads.button.show_card",
                                         defaultValue: "View model card",
                                         comment: "Tooltip on the info button that opens a model's README sheet"))
                            Button {
                                onGet(m.repoId)
                            } label: {
                                Label(String(localized: "downloads.suggested.get",
                                             defaultValue: "Get",
                                             comment: "Compact button label that starts downloading a suggested model"),
                                      systemImage: "icloud.and.arrow.down")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                        }
                    }
                }
            }
        }
    }

    private var hint: String? {
        var parts: [String] = []
        if let usable = memoryFitBudget?.displayUsableMemory {
            parts.append(String(
                localized: "downloads.suggested.hint.usable_memory",
                defaultValue: "\(usable) usable",
                comment: "Usable unified memory budget shown in the Suggested Models header subtitle. Placeholder: formatted memory size such as 24.0 GB"
            ))
        }
        // GGUF repos are sized by the files picked, not filtered by RAM.
        if !models.isEmpty && format?.wrappedValue != .gguf {
            parts.append(String(
                localized: "downloads.suggested.hint.filtered_by_ram",
                defaultValue: "Filtered by free RAM",
                comment: "Subtitle hint on the Suggested Models header explaining the filter"
            ))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private func secondaryLine(for m: HFModelInfo) -> String {
        var bits: [String] = []
        if let p = m.paramsFormatted { bits.append(p) }
        if let s = m.sizeFormatted, !s.isEmpty { bits.append(s) }
        if let arch = m.architecture { bits.append("GGUF · \(arch)") }
        if let dl = m.downloads { bits.append("\(CountFormat.count(dl)) ↓") }
        return bits.isEmpty ? "—" : bits.joined(separator: " · ")
    }
}

// MARK: - Format

extension HFModelFormat {
    var label: String {
        switch self {
        case .mlx:  return String(localized: "downloads.format.mlx",
                                  defaultValue: "MLX only",
                                  comment: "Downloader filter option: show MLX repos only")
        case .gguf: return String(localized: "downloads.format.gguf",
                                  defaultValue: "GGUF only",
                                  comment: "Downloader filter option: show GGUF repos only")
        case .all:  return String(localized: "downloads.format.all",
                                  defaultValue: "All formats",
                                  comment: "Downloader filter option: show repos of every format")
        }
    }
}

// MARK: - Sort

enum SuggestedSort: String, Hashable, CaseIterable {
    case downloads, params, size

    var label: String {
        switch self {
        case .downloads: return String(localized: "downloads.suggested.sort.downloads",
                                       defaultValue: "Most downloaded",
                                       comment: "Sort option: rank suggested models by download count")
        case .params:    return String(localized: "downloads.suggested.sort.params",
                                       defaultValue: "Parameters: high to low",
                                       comment: "Sort option: rank suggested models by parameter count, descending")
        case .size:      return String(localized: "downloads.suggested.sort.size",
                                       defaultValue: "Size: high to low",
                                       comment: "Sort option: rank suggested models by on-disk size, descending")
        }
    }
}
