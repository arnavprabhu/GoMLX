/* Numbers follow the UI language. Intl maps unknown tags to the OS locale, so fall back to 'en'. */
function usageLocale() {
    try {
        const lang = document.documentElement.lang;
        return Intl.NumberFormat.supportedLocalesOf(lang).length ? lang : 'en';
    } catch (error) {
        return 'en';
    }
}

/* Local serving history; independent of the high-frequency live stats poll. */
function usageHistory() {
    return {
        range: 'today', model: '', modelIds: [], data: null, error: '', disabled: false, loading: false, peak: 1, displayedQuery: '',
        timer: null, request: null,
        _unsubscribePause: null,
        _unsubscribeRefresh: null,
        activeTrendHour: 0,
        activeRow: 0,
        activeCol: 0,
        inspected: null,
        tooltipDismissed: false,
        isTelemetryPaused() {
            return Boolean(window.omlxCommon?.isTelemetryPaused?.());
        },
        startPolling() {
            this.stopPolling();
            if (this.isTelemetryPaused()) return;
            this.timer = setInterval(() => {
                if (this.isTelemetryPaused()) {
                    this.stopPolling();
                    return;
                }
                if (this.mainTab === 'status' && !document.hidden) {
                    this.load({ background: true });
                }
            }, 15000);
        },
        stopPolling() {
            if (this.timer) {
                clearInterval(this.timer);
                this.timer = null;
            }
        },
        manualRefresh() {
            return this.load();
        },
        init() {
            this.$watch('mainTab', tab => {
                if (tab === 'status' && (!this.isTelemetryPaused() || !this.data)) this.load();
            });
            if (this.mainTab === 'status') this.load();
            this.startPolling();
            if (window.omlxCommon?.onTelemetryPauseChange) {
                this._unsubscribePause = window.omlxCommon.onTelemetryPauseChange((paused) => {
                    if (paused) {
                        this.stopPolling();
                    } else {
                        if (this.mainTab === 'status' && !document.hidden) this.load();
                        this.startPolling();
                    }
                });
            }
            if (window.omlxCommon?.onTelemetryRefresh) {
                this._unsubscribeRefresh = window.omlxCommon.onTelemetryRefresh((scope) => {
                    if (!scope || scope === 'status') {
                        this.load();
                    }
                });
            }
        },
        destroy() {
            this.stopPolling();
            if (this._unsubscribePause) {
                this._unsubscribePause();
                this._unsubscribePause = null;
            }
            if (this._unsubscribeRefresh) {
                this._unsubscribeRefresh();
                this._unsubscribeRefresh = null;
            }
            this.request?.abort();
        },
        resetNavigation() {
            this.activeTrendHour = 0;
            this.activeRow = 0;
            this.activeCol = 0;
            this.inspected = null;
            this.tooltipDismissed = false;
        },
        async load({ background = false } = {}) {
            this.request?.abort();
            const request = new AbortController();
            this.request = request;
            const params = new URLSearchParams({ range: this.range, model: this.model });
            const queryChanged = this.displayedQuery !== params.toString();
            if (!background || !this.data || queryChanged) {
                this.loading = true;
            }
            try {
                if (queryChanged) {
                    this.data = null;
                    this.resetNavigation();
                }
                this.displayedQuery = params.toString();
                const response = await fetch(`/admin/api/usage?${params}`, {
                    signal: request.signal,
                });
                if (request.signal.aborted) return;
                if (response.status === 401) {
                    window.location.href = '/admin';
                    return;
                }
                if (!response.ok) throw new Error('unavailable');
                const data = await response.json();
                if (request.signal.aborted) return;
                // Recording switched off in Settings: a distinct state, not a storage failure.
                this.disabled = data.enabled === false;
                if (this.disabled) {
                    this.data = null;
                    this.modelIds = [];
                    this.error = '';
                    this.resetNavigation();
                    return;
                }
                this.data = data;
                this.peak = Math.max(1, ...data.heatmap.flatMap(day => day.tokens));
                const dayCount = data.heatmap?.length || 0;
                if (dayCount === 0 || this.activeRow >= dayCount) {
                    this.activeRow = 0;
                    this.activeCol = 0;
                    this.inspected = null;
                }
                if (!this.model) this.modelIds = data.models.map(row => row.model_id);
                this.error = data.available && !data.dropped_requests ? '' : window.t('usage.delayed');
            } catch (error) {
                if (error.name === 'AbortError' || request.signal.aborted) return;
                if (queryChanged) {
                    this.data = null;
                    this.resetNavigation();
                }
                this.disabled = false;
                this.error = window.t('usage.unavailable');
            } finally {
                if (this.request === request) this.loading = false;
            }
        },
        heatmapDays() {
            return [...(this.data?.heatmap || [])].reverse();
        },
        // Totals per hour of day across every day in the range.
        hourlyTotals() {
            const totals = new Array(24).fill(0);
            (this.data?.heatmap || []).forEach(day => {
                (day.tokens || []).forEach((tokens, hour) => { totals[hour] += tokens || 0; });
            });
            return totals;
        },
        hourlyPeak() { return Math.max(...this.hourlyTotals()); },
        hourlyBarStyle(total) {
            const peak = this.hourlyPeak();
            const ratio = peak > 0 ? total / peak : 0;
            return total > 0 ? `height: ${Math.max(4, Math.round(ratio * 100))}%;` : 'height: 2px;';
        },
        intensityTier(tokens) {
            if (!tokens || tokens <= 0) return 0;
            const ratio = tokens / Math.max(1, this.peak);
            if (ratio <= 0.25) return 1;
            if (ratio <= 0.5) return 2;
            if (ratio <= 0.75) return 3;
            return 4;
        },
        tierShade(level) {
            if (level <= 0) return 'rgb(var(--palette-mid-gray) / 0.12)';
            const steps = [0, 36, 56, 78, 100];
            const pct = steps[Math.min(4, Math.max(1, level))];
            return `color-mix(in srgb, var(--success-bg-600, rgb(var(--palette-green-600))) ${pct}%, transparent)`;
        },
        shade(tokens) {
            return this.tierShade(this.intensityTier(tokens));
        },
        tierLabel(level) {
            return window.t(`usage.heatmap_tier_${level}`);
        },
        tierLegend() {
            const hasPositive = (this.data?.heatmap || []).some(day => (day.tokens || []).some(t => t > 0));
            const peak = hasPositive ? this.peak : 0;
            const t1 = Math.floor(peak * 0.25);
            const t2 = Math.floor(peak * 0.5);
            const t3 = Math.floor(peak * 0.75);
            const fmt = (n) => this.number(n);
            const range = (low, high) => {
                if (peak <= 0) return '—';
                if (low > high) return '—';
                return low === high ? fmt(low) : `${fmt(low)}–${fmt(high)}`;
            };
            return [
                { level: 0, labelKey: 'usage.heatmap_tier_0', color: this.tierShade(0), rangeText: '0' },
                { level: 1, labelKey: 'usage.heatmap_tier_1', color: this.tierShade(1), rangeText: range(1, t1) },
                { level: 2, labelKey: 'usage.heatmap_tier_2', color: this.tierShade(2), rangeText: range(Math.max(1, t1 + 1), t2) },
                { level: 3, labelKey: 'usage.heatmap_tier_3', color: this.tierShade(3), rangeText: range(Math.max(1, t2 + 1), t3) },
                { level: 4, labelKey: 'usage.heatmap_tier_4', color: this.tierShade(4), rangeText: range(Math.max(1, t3 + 1), peak) },
            ];
        },
        trendLabel(hour, total) {
            return window.t('usage.hourly_bar_label')
                .replace('{hour}', String(hour).padStart(2, '0') + ':00')
                .replace('{tokens}', (total || 0).toLocaleString());
        },
        cellLabel(date, hour, tokens) {
            const tier = this.tierLabel(this.intensityTier(tokens));
            return window.t('usage.heatmap_cell_label')
                .replace('{date}', date)
                .replace('{hour}', String(hour).padStart(2, '0') + ':00')
                .replace('{tokens}', (tokens || 0).toLocaleString())
                .replace('{tier}', tier);
        },
        inspectTrend(hour, total) {
            this.activeTrendHour = hour;
            this.tooltipDismissed = false;
            this.inspected = {
                kind: 'trend',
                hour,
                tokens: total || 0,
                text: `${window.t('usage.trend')} · ${this.trendLabel(hour, total)}`,
            };
        },
        inspectCell(rowIdx, colIdx, date, tokens) {
            this.activeRow = rowIdx;
            this.activeCol = colIdx;
            this.tooltipDismissed = false;
            this.inspected = {
                kind: 'cell',
                row: rowIdx,
                col: colIdx,
                date,
                hour: colIdx,
                tokens: tokens || 0,
                tier: this.intensityTier(tokens),
                text: this.cellLabel(date, colIdx, tokens),
            };
        },
        clearInspected() {
            this.inspected = null;
            this.tooltipDismissed = false;
        },
        dismissInspected() {
            this.inspected = null;
            this.tooltipDismissed = true;
        },
        handleTrendKeydown(event, hour) {
            if (event.key === 'Escape') {
                event.preventDefault();
                this.dismissInspected();
                return;
            }
            let nextHour = null;
            if (event.key === 'ArrowRight') nextHour = Math.min(23, hour + 1);
            else if (event.key === 'ArrowLeft') nextHour = Math.max(0, hour - 1);
            else if (event.key === 'Home') nextHour = 0;
            else if (event.key === 'End') nextHour = 23;
            if (nextHour === null) return;
            event.preventDefault();
            this.activeTrendHour = nextHour;
            this.tooltipDismissed = false;
            const strip = event.currentTarget?.closest?.('.heat-strip');
            const target = strip?.querySelector?.(`[data-trend-hour="${nextHour}"]`);
            if (target && typeof target.focus === 'function') target.focus();
        },
        handleGridKeydown(event, rowIdx, colIdx) {
            if (event.key === 'Escape') {
                event.preventDefault();
                this.dismissInspected();
                return;
            }
            const days = this.heatmapDays();
            if (!days.length) return;
            const maxRow = days.length - 1;
            let nextRow = rowIdx;
            let nextCol = colIdx;
            if (event.key === 'ArrowRight') nextCol = Math.min(23, colIdx + 1);
            else if (event.key === 'ArrowLeft') nextCol = Math.max(0, colIdx - 1);
            else if (event.key === 'ArrowDown') nextRow = Math.min(maxRow, rowIdx + 1);
            else if (event.key === 'ArrowUp') nextRow = Math.max(0, rowIdx - 1);
            else if (event.key === 'Home') {
                nextCol = 0;
                if (event.ctrlKey || event.metaKey) nextRow = 0;
            } else if (event.key === 'End') {
                nextCol = 23;
                if (event.ctrlKey || event.metaKey) nextRow = maxRow;
            } else if (event.key === 'PageDown') {
                nextRow = Math.min(maxRow, rowIdx + 7);
            } else if (event.key === 'PageUp') {
                nextRow = Math.max(0, rowIdx - 7);
            } else {
                return;
            }
            event.preventDefault();
            this.activeRow = nextRow;
            this.activeCol = nextCol;
            this.tooltipDismissed = false;
            const grid = event.currentTarget?.closest?.('[role="grid"]');
            const target = grid?.querySelector?.(`[data-heat-row="${nextRow}"][data-heat-col="${nextCol}"]`);
            if (target && typeof target.focus === 'function') target.focus();
        },
        number(value) {
            const locale = usageLocale();
            // statsNumberScale lives in the parent dashboard() scope.
            if (this.statsNumberScale === 'exact') {
                return window.omlxCount.exact(value, locale);
            }
            const compact = window.omlxCount?.eastAsian?.(value, locale);
            if (compact != null) return compact;
            return new Intl.NumberFormat(locale, {notation: 'compact', maximumFractionDigits: 1}).format(value || 0);
        },
        speed(value) { return value == null ? '—' : value.toFixed(1); },
    };
}
