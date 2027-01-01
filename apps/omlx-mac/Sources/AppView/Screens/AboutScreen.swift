// PR 9 — About.
//
// Build info + license + credits + project links. The Updates section does
// NOT live here — design v2 moved it onto Status (PR 7). This screen is
// intentionally static; opening links bounces to the default browser.

import SwiftUI
import AppKit

struct AboutScreen: View {
    @Environment(AppServices.self) private var services
    @Environment(\.omlxTheme) private var theme
    @State private var isExportingDiagnostics = false
    @State private var exportError: String?

    private var version: String {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.0.0"
    }
    private var build: String {
        Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "—"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ErrorBanner(
                message: exportError,
                onRetry: nil,
                onDismiss: { exportError = nil }
            )
            HeroCard(version: version, build: build)
            ProjectSection(
                isExportingDiagnostics: isExportingDiagnostics,
                onExportDiagnostics: { Task { await exportDiagnostics() } }
            )
            LicenseSection()
            CreditsSection()
        }
    }

    private func exportDiagnostics() async {
        guard !isExportingDiagnostics else { return }
        isExportingDiagnostics = true
        defer { isExportingDiagnostics = false }
        do {
            _ = try await DiagnosticBundleExporter.export(
                client: services.client,
                serverState: services.serverState,
                config: services.config,
                logURL: services.serverLogURL
            )
            exportError = nil
        } catch {
            exportError = error.omlxDescription
        }
    }
}

// MARK: - Hero

private struct HeroCard: View {
    let version: String
    let build: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 16) {
            // Match the ServerHeroCard / StatusScreen hero — same rounded
            // omlx mark as the Dock icon and README hero, light/dark
            // variants ship with the AppLogo imageset.
            //
            // The AppLogo SVG embeds a 10pt transparent margin inside its
            // 160pt viewBox (content occupies 140pt). Frame is scaled by
            // 160/140 so the visible rounded-square reads at the same ~60pt
            // size as the previous Squircle placeholder.
            Image("AppLogo")
                .resizable()
                .interpolation(.high)
                .frame(width: 69, height: 69)
            VStack(alignment: .leading, spacing: 4) {
                Text(DistributionConfig.productName())
                    .font(.omlxText(DesignTokens.FontSize.title1, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(String(localized: "about.hero.tagline",
                            defaultValue: "Local AI, no more waiting on your Mac.",
                            comment: "Tagline shown under the oMLX product name on the About screen hero card"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
                Text(String(localized: "about.hero.version",
                            defaultValue: "Version \(version) · build \(build)",
                            comment: "Version + build line on the About screen hero card; placeholders are the bundle short version string and bundle version"))
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
            }
            Spacer(minLength: 8)
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }
}

// MARK: - Project section

private struct ProjectSection: View {
    let isExportingDiagnostics: Bool
    let onExportDiagnostics: () -> Void

    var body: some View {
        SectionHeader(String(localized: "about.section.project",
                             defaultValue: "Project",
                             comment: "Section header above the project links list on the About screen"))

        ListGroup {
            LinkRow(
                label: String(localized: "about.project.github.label",
                              defaultValue: "GitHub Repository",
                              comment: "About screen link row label pointing to the oMLX GitHub repo"),
                sublabel: String(localized: "about.project.github.sub",
                                 defaultValue: "Source, issues, and roadmap",
                                 comment: "Sublabel under the GitHub Repository link on the About screen"),
                icon: "chevron.left.forwardslash.chevron.right",
                url: DistributionConfig.repositoryURL()
            )
            LinkRow(
                label: String(localized: "about.project.releases.label",
                              defaultValue: "Releases",
                              comment: "About screen link row label pointing to GitHub releases"),
                sublabel: String(localized: "about.project.releases.sub",
                                 defaultValue: "Download the latest CLI and macOS app",
                                 comment: "Sublabel under the Releases link on the About screen"),
                icon: "shippingbox",
                url: DistributionConfig.releasesPageURL()
            )
            LinkRow(
                label: String(localized: "about.project.docs.label",
                              defaultValue: "Documentation",
                              comment: "About screen link row label pointing to product documentation"),
                sublabel: String(localized: "about.project.docs.sub",
                                 defaultValue: "Setup, model management, integrations",
                                 comment: "Sublabel under the Documentation link on the About screen"),
                icon: "book.closed",
                url: DistributionConfig.documentationURL()
            )
            LinkRow(
                label: String(localized: "about.project.issue.label",
                              defaultValue: "Report an Issue",
                              comment: "About screen link row label pointing to the GitHub new-issue form"),
                sublabel: String(localized: "about.project.issue.sub",
                                 defaultValue: "Bugs and feature requests on GitHub",
                                 comment: "Sublabel under the Report an Issue link on the About screen"),
                icon: "exclamationmark.bubble",
                url: DistributionConfig.newIssueURL(),
                isLast: false
            )
            ExportDiagnosticsRow(
                isExporting: isExportingDiagnostics,
                action: onExportDiagnostics
            )
        }
    }
}

private struct ExportDiagnosticsRow: View {
    let isExporting: Bool
    let action: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: "archivebox")
                    .font(.system(size: 14))
                    .frame(width: 20)
                    .foregroundStyle(theme.textSecondary)

                VStack(alignment: .leading, spacing: 2) {
                    Text(String(localized: "about.project.diagnostics.label",
                                defaultValue: "Export Diagnostics",
                                comment: "About screen action row label to export a redacted diagnostic .zip bundle"))
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    Text(String(localized: "about.project.diagnostics.sub",
                                defaultValue: "Save a redacted .zip archive with logs and system info to attach to issues",
                                comment: "Sublabel under the Export Diagnostics action on the About screen"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(2)
                }

                Spacer(minLength: 8)

                if isExporting {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Image(systemName: "square.and.arrow.down")
                        .font(.system(size: 14))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(isExporting)
        .background(hovering ? theme.hoverBg : .clear)
        .onHover { hovering = $0 }
    }
}

// MARK: - License

private struct LicenseSection: View {
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(String(localized: "about.section.license",
                             defaultValue: "License",
                             comment: "Section header above the license block on the About screen"))

        ListGroup {
            FreeRow(isLast: true) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Image(systemName: "scale.3d")
                            .font(.system(size: 13))
                            .foregroundStyle(theme.textSecondary)
                        Text(String(localized: "about.license.name",
                                    defaultValue: "Apache License 2.0",
                                    comment: "Name of the open-source license shown on the About screen"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                    }
                    Text(String(localized: "about.license.notice",
                                defaultValue: "Copyright © \(DistributionConfig.productName()) contributors. Licensed under the Apache License, Version 2.0. See the LICENSE file in the repository for the full text.",
                                comment: "Copyright + license notice paragraph on the About screen"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

// MARK: - Credits

private struct CreditsSection: View {
    @Environment(\.omlxTheme) private var theme

    private struct Credit: Identifiable {
        let id = UUID()
        let name: String
        let role: String
        let url: URL
    }

    private let credits: [Credit] = [
        Credit(
            name: "oMLX (Upstream)",
            role: String(localized: "about.credits.omlx_upstream.role",
                         defaultValue: "Upstream serving engine, admin dashboard, and macOS app",
                         comment: "About screen Credits row: attribution for upstream jundot/omlx"),
            url: URL(string: "https://github.com/jundot/omlx")!
        ),
        Credit(
            name: "MLX",
            role: String(localized: "about.credits.mlx.role",
                         defaultValue: "Apple's array framework — the engine behind every model",
                         comment: "About screen Credits row: role/description for the MLX project"),
            url: URL(string: "https://github.com/ml-explore/mlx")!
        ),
        Credit(
            name: "mlx-lm",
            role: String(localized: "about.credits.mlx_lm.role",
                         defaultValue: "Language-model execution + fine-tuning on MLX",
                         comment: "About screen Credits row: role/description for the mlx-lm project"),
            url: URL(string: "https://github.com/ml-explore/mlx-lm")!
        ),
        Credit(
            name: "mlx-vlm",
            role: String(localized: "about.credits.mlx_vlm.role",
                         defaultValue: "Vision-language models on MLX",
                         comment: "About screen Credits row: role/description for the mlx-vlm project"),
            url: URL(string: "https://github.com/Neywa-Labs/mlx-vlm")!
        ),
        Credit(
            name: "mlx-embeddings",
            role: String(localized: "about.credits.mlx_embeddings.role",
                         defaultValue: "Embedding + reranker models on MLX",
                         comment: "About screen Credits row: role/description for the mlx-embeddings project"),
            url: URL(string: "https://github.com/Blaizzy/mlx-embeddings")!
        ),
        Credit(
            name: "mlx-audio",
            role: String(localized: "about.credits.mlx_audio.role",
                         defaultValue: "Audio (STT / TTS / STS) models on MLX",
                         comment: "About screen Credits row: role/description for the mlx-audio project"),
            url: URL(string: "https://github.com/Neywa-Labs/mlx-audio")!
        ),
    ]

    var body: some View {
        SectionHeader(String(localized: "about.section.built_on",
                             defaultValue: "Built On",
                             comment: "Section header above the credits list on the About screen"))

        ListGroup {
            ForEach(Array(credits.enumerated()), id: \.element.id) { idx, credit in
                LinkRow(
                    label: credit.name,
                    sublabel: credit.role,
                    url: credit.url,
                    isLast: idx == credits.count - 1
                ) {
                    Squircle(systemSymbol: "cpu",
                             size: 26,
                             gradient: SquircleGradient.models)
                }
            }
        }
    }
}
