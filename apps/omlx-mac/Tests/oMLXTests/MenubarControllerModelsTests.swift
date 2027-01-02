import XCTest
@testable import oMLX

final class MenubarControllerModelsTests: XCTestCase {

    // MARK: - toggleState

    func testToggleStateUnloadingTakesPrecedenceOverLoaded() {
        let model = makeModel("a", loaded: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: ["a"], loading: []),
            .unloading
        )
    }

    func testToggleStateUnloadingTakesPrecedenceOverLoading() {
        let model = makeModel("a", isLoading: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: ["a"], loading: ["a"]),
            .unloading
        )
    }

    func testToggleStateLoadingWhenModelIsLoading() {
        let model = makeModel("a", isLoading: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .loading
        )
    }

    func testToggleStateLoadingWhenLoadIsPendingLocally() {
        let model = makeModel("a")
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: ["a"]),
            .loading
        )
    }

    func testToggleStateUnloadWhenLoaded() {
        let model = makeModel("a", loaded: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .unload
        )
    }

    func testToggleStateLoadWhenIdle() {
        let model = makeModel("a")
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .load
        )
    }

    // MARK: - reconcileUnloading

    func testReconcileUnloadingKeepsOnlyStillLoadedIDs() {
        let models = [makeModel("a", loaded: true), makeModel("b", loaded: false)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading(["a", "b"], against: models),
            ["a"]
        )
    }

    func testReconcileUnloadingDropsUnknownIDs() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading(["x"], against: models),
            []
        )
    }

    func testReconcileUnloadingEmptyStaysEmpty() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading([], against: models),
            []
        )
    }

    // MARK: - reconcileLoading

    func testReconcileLoadingKeepsUnacknowledgedIDs() {
        let models = [makeModel("a")]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            ["a"]
        )
    }

    func testReconcileLoadingDropsOnceServerReportsLoading() {
        let models = [makeModel("a", isLoading: true)]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            []
        )
    }

    func testReconcileLoadingDropsOnceLoaded() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            []
        )
    }

    func testReconcileLoadingDropsUnknownIDs() {
        XCTAssertEqual(
            MenubarController.reconcileLoading(["x"], against: [makeModel("a")]),
            []
        )
    }

    // MARK: - reconcileActionErrors & formattedErrorMenuTitle

    func testReconcileActionErrorsKeepsUnresolvedLoadAndUnloadErrors() {
        let models = [
            makeModel("a", loaded: false),
            makeModel("b", loaded: true),
        ]
        let errors: [String: ModelActionError] = [
            "a": ModelActionError(action: .load, message: "Out of memory"),
            "b": ModelActionError(action: .unload, message: "Busy"),
        ]
        XCTAssertEqual(
            MenubarController.reconcileActionErrors(errors, against: models),
            errors
        )
    }

    func testReconcileActionErrorsDropsResolvedAndUnknownModels() {
        let models = [
            makeModel("a", loaded: true),
            makeModel("b", loaded: false),
        ]
        let errors: [String: ModelActionError] = [
            "a": ModelActionError(action: .load, message: "Out of memory"),
            "b": ModelActionError(action: .unload, message: "Busy"),
            "missing": ModelActionError(action: .load, message: "Gone"),
        ]
        XCTAssertEqual(
            MenubarController.reconcileActionErrors(errors, against: models),
            [:]
        )
    }

    func testFormattedErrorMenuTitleNormalizesWhitespaceAndTruncates() {
        let loadErr = ModelActionError(action: .load, message: "Insufficient\n  memory")
        XCTAssertEqual(
            MenubarController.formattedErrorMenuTitle(for: loadErr, maxLength: 64),
            "Load failed: Insufficient memory"
        )

        let unloadErr = ModelActionError(action: .unload, message: String(repeating: "x", count: 80))
        let truncated = MenubarController.formattedErrorMenuTitle(for: unloadErr, maxLength: 24)
        XCTAssertEqual(truncated.count, 24)
        XCTAssertTrue(truncated.hasPrefix("Unload failed: "))
        XCTAssertTrue(truncated.hasSuffix("…"))
    }

    // MARK: - ModelsListState & formattedModelsFetchErrorMenuTitle

    func testModelsListStateFetchFailureAndRetryResetOnEmptyList() {
        var state = MenubarController.ModelsListState()
        XCTAssertTrue(state.models.isEmpty)
        XCTAssertFalse(state.fetched)
        XCTAssertNil(state.fetchError)

        state.recordFailure("HTTP 401: Unauthorized")
        XCTAssertTrue(state.models.isEmpty)
        XCTAssertFalse(state.fetched)
        XCTAssertEqual(state.fetchError, "HTTP 401: Unauthorized")

        // Clicking Retry clears the error so the empty submenu shows Loading… again.
        state.beginRetry()
        XCTAssertTrue(state.models.isEmpty)
        XCTAssertFalse(state.fetched)
        XCTAssertNil(state.fetchError)

        // A successful fetch populates visible models, marks fetched, and keeps error clear.
        state.recordSuccess([
            makeModel("qwen", loaded: true),
            makeModel("markitdown", loaded: true, virtual: true),
        ])
        XCTAssertEqual(state.models.map(\.id), ["qwen"])
        XCTAssertTrue(state.fetched)
        XCTAssertNil(state.fetchError)
    }

    func testModelsListStatePreservesCachedModelsOnLaterRefreshFailure() {
        var state = MenubarController.ModelsListState()
        state.recordSuccess([makeModel("qwen", loaded: true)])
        XCTAssertEqual(state.models.map(\.id), ["qwen"])
        XCTAssertTrue(state.fetched)

        state.recordFailure("The request timed out.")
        XCTAssertEqual(state.models.map(\.id), ["qwen"])
        XCTAssertTrue(state.fetched)
        XCTAssertEqual(state.fetchError, "The request timed out.")

        // Server stop clears cached models, fetched flag, and fetch error.
        state.resetForServerStop()
        XCTAssertTrue(state.models.isEmpty)
        XCTAssertFalse(state.fetched)
        XCTAssertNil(state.fetchError)
    }

    func testFormattedModelsFetchErrorMenuTitleNormalizesAndTruncates() {
        XCTAssertEqual(
            MenubarController.formattedModelsFetchErrorMenuTitle(for: "  HTTP 401\nUnauthorized  "),
            "Failed to load models: HTTP 401 Unauthorized"
        )
        XCTAssertEqual(
            MenubarController.formattedModelsFetchErrorMenuTitle(for: "   \n "),
            "Failed to load models"
        )
        let longMessage = String(repeating: "a", count: 80)
        let truncated = MenubarController.formattedModelsFetchErrorMenuTitle(
            for: longMessage,
            maxLength: 32
        )
        XCTAssertEqual(truncated.count, 32)
        XCTAssertTrue(truncated.hasPrefix("Failed to load models: "))
        XCTAssertTrue(truncated.hasSuffix("…"))
    }

    // MARK: - visibleMenuModels

    func testVisibleMenuModelsDropsVirtualEntries() {
        let models = [
            makeModel("a"),
            makeModel("markitdown", loaded: true, virtual: true),
        ]
        XCTAssertEqual(
            MenubarController.visibleMenuModels(models).map(\.id),
            ["a"]
        )
    }

    // MARK: - partitionForMenu

    func testPartitionForMenuSplitsLoadedFavoritesAndLibrary() {
        let models = [
            makeModel("c"),
            makeModel("b", loaded: true),
            makeModel("a", isFavorite: true),
            makeModel("d", isLoading: true),
        ]
        let (loaded, favorites, library) = MenubarController.partitionForMenu(models)
        XCTAssertEqual(loaded.map(\.id), ["b", "d"])
        XCTAssertEqual(favorites.map(\.id), ["a"])
        XCTAssertEqual(library.map(\.id), ["c"])
    }

    func testPartitionForMenuKeepsLoadedFavoriteOnlyInLoaded() {
        let models = [makeModel("a", loaded: true, isFavorite: true)]
        let (loaded, favorites, library) = MenubarController.partitionForMenu(models)
        XCTAssertEqual(loaded.map(\.id), ["a"])
        XCTAssertTrue(favorites.isEmpty)
        XCTAssertTrue(library.isEmpty)
    }

    // MARK: - modelMenuTitle

    func testModelMenuTitlePrefersDisplayName() {
        XCTAssertEqual(
            MenubarController.modelMenuTitle(for: makeModel("org/model", displayName: "Model")),
            "Model"
        )
    }

    func testModelMenuTitleFallsBackToID() {
        XCTAssertEqual(
            MenubarController.modelMenuTitle(for: makeModel("org/model", loaded: true)),
            "org/model"
        )
    }

    // MARK: - ModelDTO.sizeLabel

    func testSizeLabelWhileLoadingUsesEstimated() {
        let model = makeModel("a", isLoading: true,
                              estimatedSizeFormatted: "10 GB", actualSizeFormatted: "9 GB")
        XCTAssertEqual(model.sizeLabel, "10 GB")
    }

    func testSizeLabelLoadedPrefersActual() {
        let model = makeModel("a", loaded: true,
                              estimatedSizeFormatted: "10 GB", actualSizeFormatted: "9 GB")
        XCTAssertEqual(model.sizeLabel, "9 GB")
    }

    func testSizeLabelLoadedWithoutActualUsesEstimated() {
        let model = makeModel("a", loaded: true, estimatedSizeFormatted: "10 GB")
        XCTAssertEqual(model.sizeLabel, "10 GB")
    }

    func testSizeLabelEmptyWhenNoSizes() {
        XCTAssertEqual(makeModel("a", loaded: true).sizeLabel, "")
    }

    // MARK: - Helpers

    private func makeModel(
        _ id: String,
        displayName: String? = nil,
        loaded: Bool = false,
        isLoading: Bool = false,
        isFavorite: Bool = false,
        virtual: Bool = false,
        estimatedSizeFormatted: String? = nil,
        actualSizeFormatted: String? = nil
    ) -> ModelDTO {
        ModelDTO(
            id: id,
            displayName: displayName,
            modelPath: nil,
            loaded: loaded,
            isLoading: isLoading,
            estimatedSize: 0,
            estimatedSizeFormatted: estimatedSizeFormatted,
            actualSize: nil,
            actualSizeFormatted: actualSizeFormatted,
            pinned: nil,
            isDefault: nil,
            isFavorite: isFavorite,
            engineType: nil,
            modelType: nil,
            configModelType: nil,
            modelContextLength: nil,
            thinkingDefault: nil,
            dflashCompatible: nil,
            dflashCompatibilityReason: nil,
            mtpCompatible: nil,
            mtpCompatibilityReason: nil,
            qwen4PleSsdOffloadSupported: nil,
            qwen4PleSsdOffloadForced: nil,
            qwen4PleResidentBytes: nil,
            qwen4PleMmapBytes: nil,
            virtual: virtual,
            settings: nil
        )
    }
}
