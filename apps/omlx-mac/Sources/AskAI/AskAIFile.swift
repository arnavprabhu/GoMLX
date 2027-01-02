// Non-image files attached to Ask AI prompts: PDFs, Office documents, plain
// text, Markdown, and source code. Bytes are size-checked before reading and
// sent to the local server as OpenAI `type: "file"` parts so the server's
// MarkItDown pipeline handles extraction.

import AppKit
import Foundation
import UniformTypeIdentifiers

struct AskAIFile: Identifiable, Equatable, Codable, Sendable {
    enum Kind: String, Codable, Equatable, Sendable {
        case document
        case code
        case text
    }

    enum LoadError: LocalizedError, Equatable, Sendable {
        case unsupported(String)
        case tooLarge(filename: String, maxMB: Int)
        case unreadable(String)

        var errorDescription: String? {
            switch self {
            case .unsupported(let name):
                return String(
                    localized: "askai.file.error.unsupported",
                    defaultValue: "\(name) is not a supported file type.",
                    comment: "Shown when an unsupported file is dropped or picked in Ask AI"
                )
            case .tooLarge(let filename, let maxMB):
                return String(
                    localized: "askai.file.error.too_large",
                    defaultValue: "\(filename) exceeds the \(maxMB) MB size limit.",
                    comment: "Shown when an attached file in Ask AI is larger than the per-file cap"
                )
            case .unreadable(let name):
                return String(
                    localized: "askai.file.error.unreadable",
                    defaultValue: "Couldn't read \(name).",
                    comment: "Shown when an attached file in Ask AI cannot be read from disk"
                )
            }
        }
    }

    let id: UUID
    let filename: String
    let mimeType: String
    let data: Data

    /// Per-file size cap enforced before reading or base64 encoding.
    static let maxFileBytes = 10 * 1024 * 1024
    static let maxFileSizeMB = maxFileBytes / (1024 * 1024)
    static let maxCount = 5

    static let docxMimeType = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    static let pptxMimeType = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

    private static let documentExtensions: Set<String> = ["pdf", "docx", "pptx"]
    private static let plainTextExtensions: Set<String> = ["txt", "md", "markdown", "rst", "adoc", "tex", "log"]
    private static let unsupportedSpreadsheetExtensions: Set<String> = ["xls", "xlsx"]

    /// Matches `_EXTENSION_LANGUAGE_MAP` in `omlx/api/markitdown.py`.
    private static let codeExtensions: Set<String> = [
        "py", "pyi", "ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs",
        "json", "jsonl", "yaml", "yml", "csv", "tsv",
        "sh", "bash", "zsh", "fish",
        "rs", "go", "rb", "java", "kt", "kts", "swift",
        "c", "h", "cpp", "cc", "cxx", "hpp", "hh", "cs", "php", "sql",
        "html", "htm", "xml", "css", "scss", "sass", "less",
        "toml", "ini", "cfg", "conf", "env",
        "diff", "patch", "proto", "graphql", "gql",
        "tf", "tfvars", "hcl", "lua", "r", "m", "mm", "pl", "scala",
        "ex", "exs", "erl", "hs", "ml", "mli", "zig", "nim", "dart",
        "vue", "svelte", "astro", "cmake", "gradle", "properties",
    ]

    /// Matches `_FILENAME_LANGUAGE_MAP` in `omlx/api/markitdown.py`.
    private static let namedFiles: Set<String> = [
        "dockerfile", "containerfile", "makefile", "gnumakefile", "justfile",
        "gemfile", "rakefile", "podfile", "fastfile", "vagrantfile",
        "jenkinsfile", "brewfile", ".bashrc", ".zshrc", ".bash_profile",
        ".profile", ".env", ".gitignore", ".dockerignore",
    ]

    init(id: UUID = UUID(), filename: String, mimeType: String, data: Data) {
        self.id = id
        self.filename = filename
        self.mimeType = mimeType
        self.data = data
    }

    var byteCount: Int { data.count }

    var kind: Kind { Self.kind(for: filename) }

    var chatAttachment: ChatFileAttachment {
        ChatFileAttachment(
            filename: filename,
            mimeType: mimeType,
            fileData: data.base64EncodedString()
        )
    }

    static func kind(for filename: String) -> Kind {
        let ext = URL(filePath: filename, directoryHint: .notDirectory).pathExtension.lowercased()
        if documentExtensions.contains(ext) { return .document }
        if plainTextExtensions.contains(ext) { return .text }
        return .code
    }

    static func isSupported(url: URL) -> Bool {
        guard url.isFileURL, !url.hasDirectoryPath else { return false }
        if let values = try? url.resourceValues(forKeys: [.isDirectoryKey]),
           values.isDirectory == true {
            return false
        }
        let name = url.lastPathComponent.lowercased()
        let ext = url.pathExtension.lowercased()
        if unsupportedSpreadsheetExtensions.contains(ext) { return false }
        if let type = UTType(filenameExtension: ext), type.conforms(to: .image) {
            return false
        }
        if documentExtensions.contains(ext) || plainTextExtensions.contains(ext) || codeExtensions.contains(ext) {
            return true
        }
        if namedFiles.contains(name) {
            return true
        }
        if let type = UTType(filenameExtension: ext) {
            return type.conforms(to: .pdf) || type.conforms(to: .plainText) || type.conforms(to: .sourceCode)
        }
        return false
    }

    static func mimeType(for url: URL) -> String {
        let ext = url.pathExtension.lowercased()
        switch ext {
        case "pdf": return "application/pdf"
        case "docx": return docxMimeType
        case "pptx": return pptxMimeType
        case "md", "markdown": return "text/markdown"
        case "txt", "log": return "text/plain"
        case "json", "jsonl": return "application/json"
        case "html", "htm": return "text/html"
        case "xml": return "application/xml"
        case "csv": return "text/csv"
        case "tsv": return "text/tab-separated-values"
        default:
            if let preferred = UTType(filenameExtension: ext)?.preferredMIMEType,
               preferred != "application/octet-stream" {
                return preferred
            }
            return "text/plain"
        }
    }

    /// Supported non-image file URLs copied in Finder or dragged onto the panel.
    static func urls(on pasteboard: NSPasteboard) -> [URL] {
        let options: [NSPasteboard.ReadingOptionKey: Any] = [
            .urlReadingFileURLsOnly: true,
        ]
        guard let urls = pasteboard.readObjects(forClasses: [NSURL.self], options: options) as? [URL] else {
            return []
        }
        return urls.filter(isSupported(url:))
    }

    /// Content types offered by the composer's paperclip file picker (images + documents + code).
    static var allowedPickerContentTypes: [UTType] {
        var types: [UTType] = [
            .image, .pdf, .plainText, .sourceCode, .utf8PlainText,
            .json, .yaml, .xml, .html, .commaSeparatedText, .shellScript,
        ]
        for ext in ["docx", "pptx", "md", "markdown", "toml", "ini", "sql", "css", "scss",
                    "ts", "tsx", "jsx", "py", "rs", "go", "rb", "java", "kt", "swift",
                    "c", "h", "cpp", "hpp", "cs", "php", "tf", "proto", "graphql", "diff", "patch", "log"] {
            if let type = UTType(filenameExtension: ext), !types.contains(type) {
                types.append(type)
            }
        }
        return types
    }

    /// Reads a file off the main actor after enforcing the size cap on disk metadata.
    static func make(from url: URL, maxBytes: Int = maxFileBytes) async -> Result<AskAIFile, LoadError> {
        await Task.detached(priority: .userInitiated) {
            Self.loadSync(from: url, maxBytes: maxBytes)
        }.value
    }

    static func loadSync(from url: URL, maxBytes: Int = maxFileBytes) -> Result<AskAIFile, LoadError> {
        let filename = url.lastPathComponent
        guard isSupported(url: url) else {
            return .failure(.unsupported(filename))
        }
        let maxMB = max(1, maxBytes / (1024 * 1024))
        if let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
           let fileSize = values.fileSize, fileSize > maxBytes {
            return .failure(.tooLarge(filename: filename, maxMB: maxMB))
        }
        guard let data = try? Data(contentsOf: url, options: [.mappedIfSafe]) else {
            return .failure(.unreadable(filename))
        }
        guard data.count <= maxBytes else {
            return .failure(.tooLarge(filename: filename, maxMB: maxMB))
        }
        return .success(AskAIFile(filename: filename, mimeType: mimeType(for: url), data: data))
    }
}
