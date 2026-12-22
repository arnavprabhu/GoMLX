/* SPDX-License-Identifier: Apache-2.0 */
/* Shared browser helpers for the dashboard and chat pages. */
(function () {
    const THEME_STORAGE_KEY = 'omlx-chat-theme';
    const TELEMETRY_PAUSE_STORAGE_KEY = 'omlx-telemetry-paused';
    const TELEMETRY_PAUSE_EVENT = 'omlx:telemetry-pause-change';
    const TELEMETRY_REFRESH_EVENT = 'omlx:telemetry-refresh';

    let telemetryPausedMemory = false;
    let telemetryPausedInitialized = false;
    const telemetryPauseFallbackListeners = new Set();
    const telemetryRefreshFallbackListeners = new Set();

    function readTelemetryPausedStorage() {
        try {
            if (typeof localStorage !== 'undefined' && localStorage && typeof localStorage.getItem === 'function') {
                const raw = localStorage.getItem(TELEMETRY_PAUSE_STORAGE_KEY);
                if (raw === 'true') {
                    telemetryPausedMemory = true;
                    telemetryPausedInitialized = true;
                    return true;
                }
                if (raw === 'false') {
                    telemetryPausedMemory = false;
                    telemetryPausedInitialized = true;
                    return false;
                }
            }
        } catch (err) {
            // Fall back to in-memory state when storage is blocked (e.g. private browsing).
        }
        telemetryPausedInitialized = true;
        return telemetryPausedMemory;
    }

    function isTelemetryPaused() {
        if (!telemetryPausedInitialized) {
            return readTelemetryPausedStorage();
        }
        return readTelemetryPausedStorage();
    }

    function dispatchWindowEvent(eventName, detail, fallbackListeners, ...fallbackArgs) {
        if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
            let evt;
            if (typeof CustomEvent === 'function') {
                evt = new CustomEvent(eventName, { detail });
            } else {
                evt = { type: eventName, detail };
            }
            window.dispatchEvent(evt);
            return;
        }
        fallbackListeners.forEach((fn) => {
            try {
                fn(...fallbackArgs);
            } catch (err) {
                // Ignore subscriber errors so other listeners still run.
            }
        });
    }

    function announceTelemetryMessage(key, fallbackText) {
        if (typeof window !== 'undefined' && typeof window.omlxAnnounce === 'function') {
            const translated = typeof window.t === 'function' ? window.t(key) : key;
            const msg = translated && translated !== key ? translated : fallbackText;
            window.omlxAnnounce(msg, 'polite');
        }
    }

    function setTelemetryPaused(paused, { source = null, announce = true } = {}) {
        const prev = isTelemetryPaused();
        const next = Boolean(paused);
        telemetryPausedMemory = next;
        telemetryPausedInitialized = true;
        try {
            if (typeof localStorage !== 'undefined' && localStorage && typeof localStorage.setItem === 'function') {
                localStorage.setItem(TELEMETRY_PAUSE_STORAGE_KEY, next ? 'true' : 'false');
            }
        } catch (err) {
            // Keep in-memory state when storage writes are blocked.
        }
        if (next !== prev) {
            const detail = { paused: next, source };
            dispatchWindowEvent(
                TELEMETRY_PAUSE_EVENT,
                detail,
                telemetryPauseFallbackListeners,
                next,
                { type: TELEMETRY_PAUSE_EVENT, detail },
            );
            if (announce) {
                announceTelemetryMessage(
                    next ? 'live_updates.announced.paused' : 'live_updates.announced.resumed',
                    next ? 'Live updates paused.' : 'Live updates resumed.',
                );
            }
        }
        return next;
    }

    function toggleTelemetryPaused(options = {}) {
        return setTelemetryPaused(!isTelemetryPaused(), options);
    }

    function onTelemetryPauseChange(listener) {
        if (typeof listener !== 'function') return () => {};
        if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
            const handler = (event) => {
                const paused = Boolean(event?.detail?.paused);
                listener(paused, event);
            };
            window.addEventListener(TELEMETRY_PAUSE_EVENT, handler);
            return () => {
                if (typeof window.removeEventListener === 'function') {
                    window.removeEventListener(TELEMETRY_PAUSE_EVENT, handler);
                }
            };
        }
        telemetryPauseFallbackListeners.add(listener);
        return () => telemetryPauseFallbackListeners.delete(listener);
    }

    function requestTelemetryRefresh(scope = null) {
        const detail = { scope };
        dispatchWindowEvent(
            TELEMETRY_REFRESH_EVENT,
            detail,
            telemetryRefreshFallbackListeners,
            scope,
            { type: TELEMETRY_REFRESH_EVENT, detail },
        );
    }

    function onTelemetryRefresh(listener) {
        if (typeof listener !== 'function') return () => {};
        if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
            const handler = (event) => {
                listener(event?.detail?.scope ?? null, event);
            };
            window.addEventListener(TELEMETRY_REFRESH_EVENT, handler);
            return () => {
                if (typeof window.removeEventListener === 'function') {
                    window.removeEventListener(TELEMETRY_REFRESH_EVENT, handler);
                }
            };
        }
        telemetryRefreshFallbackListeners.add(listener);
        return () => telemetryRefreshFallbackListeners.delete(listener);
    }

    async function checkForUpdate(ctx) {
        try {
            const resp = await fetch('/admin/api/update-check');
            if (resp.ok) {
                const data = await resp.json();
                ctx.updateAvailable = data.update_available;
                ctx.latestVersion = data.latest_version;
                ctx.releaseUrl = data.release_url;
            }
        } catch (e) {
            // Silently ignore - not critical
        }
    }

    function startUpdateCheckTimer(ctx) {
        ctx._updateCheckTimer = setInterval(() => ctx.checkForUpdate(), 3600000);
    }

    function copyFallback(text) {
        const textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.select();
        try {
            document.execCommand('copy');
        } catch (err) {
            console.error('Failed to copy:', err);
            window.omlxToast?.('error', window.t?.('js.error.copy_failed') || 'Failed to copy to clipboard.');
        }
        document.body.removeChild(textarea);
    }

    function copyText(text, { announceKey = null, politeness = 'polite', fallback = null } = {}) {
        const announce = () => {
            if (announceKey && typeof window.omlxAnnounce === 'function') {
                const msg = typeof window.t === 'function' ? window.t(announceKey) : announceKey;
                window.omlxAnnounce(msg, politeness);
            }
        };
        const runFallback = () => {
            if (typeof fallback === 'function') {
                const ok = fallback(text) !== false;
                if (ok) announce();
                return ok;
            }
            copyFallback(text);
            announce();
            return true;
        };
        if (typeof navigator !== 'undefined' && navigator.clipboard
            && typeof navigator.clipboard.writeText === 'function' && window.isSecureContext) {
            return navigator.clipboard.writeText(text).then(() => {
                announce();
                return true;
            }).catch(() => runFallback());
        }
        return Promise.resolve(runFallback());
    }

    function setTheme(ctx, theme, storageKey = THEME_STORAGE_KEY) {
        ctx.theme = theme;
        localStorage.setItem(storageKey, ctx.theme);
        ctx.applyTheme();
    }

    function applyTheme(ctx, onApply) {
        const applyDom = () => {
            document.documentElement.setAttribute('data-theme', ctx.activeTheme);
            if (typeof onApply === 'function') onApply(ctx.activeTheme);
        };

        if (ctx.systemThemeListener) {
            window.matchMedia('(prefers-color-scheme: dark)').removeEventListener('change', ctx.systemThemeListener);
            ctx.systemThemeListener = null;
        }

        if (ctx.theme === 'auto') {
            const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
            ctx.activeTheme = prefersDark ? 'dark' : 'light';

            ctx.systemThemeListener = (e) => {
                ctx.activeTheme = e.matches ? 'dark' : 'light';
                applyDom();
            };
            window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', ctx.systemThemeListener);
        } else {
            ctx.activeTheme = ctx.theme;
        }

        applyDom();
    }

    function makeScrollableRegion(el, label, role = 'region') {
        if (!el || typeof el.setAttribute !== 'function') return null;
        el.setAttribute('tabindex', '0');
        if (role) {
            el.setAttribute('role', role);
        }
        const text = typeof label === 'string' ? label.trim() : '';
        if (text) {
            el.setAttribute('aria-label', text);
        }
        return el;
    }

    function downloadBlob(blob, filename, { revokeDelayMs = 0 } = {}) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        if (document.body && typeof document.body.appendChild === 'function') {
            document.body.appendChild(a);
        }
        a.click();
        if (typeof a.remove === 'function') {
            a.remove();
        } else if (document.body && typeof document.body.removeChild === 'function') {
            document.body.removeChild(a);
        }
        if (revokeDelayMs > 0) {
            setTimeout(() => URL.revokeObjectURL(url), revokeDelayMs);
        } else {
            URL.revokeObjectURL(url);
        }
    }

    function createDebouncedAnnouncer({ delayMs = 350, politeness = 'polite', container = null } = {}) {
        let timer = null;

        function cancel() {
            if (timer !== null) {
                clearTimeout(timer);
                timer = null;
            }
        }

        function emit(message, options = {}) {
            const text = message == null ? '' : String(message).trim();
            if (!text || typeof window === 'undefined' || typeof window.omlxAnnounce !== 'function') {
                return;
            }
            const resolvedPoliteness = (typeof options === 'string' ? options : options?.politeness) || politeness;
            const resolvedContainer = (options && typeof options === 'object' && options.container !== undefined)
                ? options.container
                : container;
            if (resolvedContainer) {
                window.omlxAnnounce(text, { politeness: resolvedPoliteness, container: resolvedContainer });
            } else {
                window.omlxAnnounce(text, resolvedPoliteness);
            }
        }

        function schedule(message, options = {}) {
            cancel();
            const text = message == null ? '' : String(message).trim();
            if (!text) return;
            timer = setTimeout(() => {
                timer = null;
                emit(text, options);
            }, delayMs);
        }

        function announceNow(message, options = {}) {
            cancel();
            emit(message, options);
        }

        return { schedule, announceNow, cancel };
    }

    function restoreFocus(target, { nextTick = null, select = false } = {}) {
        const resolveTarget = () => {
            if (typeof target === 'string') {
                return typeof document !== 'undefined' && typeof document.getElementById === 'function'
                    ? document.getElementById(target)
                    : null;
            }
            if (typeof target === 'function') {
                return target();
            }
            return target || null;
        };
        const focusEl = () => {
            const el = resolveTarget();
            if (!el || typeof el.focus !== 'function') return false;
            el.focus();
            if (select && typeof el.select === 'function') {
                el.select();
            }
            return true;
        };
        if (typeof nextTick === 'function') {
            nextTick(focusEl);
            return;
        }
        if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
            window.requestAnimationFrame(focusEl);
            return;
        }
        setTimeout(focusEl, 0);
    }
    function resolveFocusTarget(target) {
        if (!target) return null;
        if (typeof target === 'string') {
            const trimmed = target.trim();
            if (!trimmed || typeof document === 'undefined') return null;
            if (!/[#.\[\s>+~:]/.test(trimmed) && typeof document.getElementById === 'function') {
                const byId = document.getElementById(trimmed);
                if (byId) return byId;
            }
            if (typeof document.querySelector === 'function') {
                try {
                    const matched = document.querySelector(trimmed);
                    if (matched) return matched;
                } catch (_) {
                    return null;
                }
            }
            if (trimmed.startsWith('#') && !/[.\[\s>+~:]/.test(trimmed.slice(1)) && typeof document.getElementById === 'function') {
                return document.getElementById(trimmed.slice(1));
            }
            return null;
        }
        return target;
    }

    function isFocusableControl(el) {
        if (!el || typeof el.focus !== 'function') return false;
        if (el.isConnected === false || el.hidden === true || el.disabled === true) return false;
        if (typeof el.matches === 'function') {
            try {
                if (el.matches(':disabled')) return false;
            } catch (_) {}
        }
        if (typeof el.getAttribute === 'function' && el.getAttribute('aria-disabled') === 'true') {
            return false;
        }
        if (typeof el.closest === 'function') {
            try {
                if (el.closest('[inert], [hidden], dialog:not([open])')) return false;
            } catch (_) {}
        }
        if (typeof getComputedStyle === 'function') {
            const style = getComputedStyle(el);
            if (style && (style.display === 'none' || style.visibility === 'hidden')) {
                return false;
            }
        }
        if (typeof el.getClientRects === 'function' && el.getClientRects().length === 0) {
            return false;
        }
        return true;
    }

    function focusFirstAvailable(targets) {
        const list = Array.isArray(targets) ? targets : [targets];
        for (const candidate of list) {
            const el = resolveFocusTarget(candidate);
            if (isFocusableControl(el)) {
                el.focus();
                return el;
            }
        }
        return null;
    }

    function domId(prefix, value) {
        const raw = value == null ? '' : String(value);
        const safePrefix = String(prefix ?? 'id')
            .toLowerCase()
            .replace(/[^a-z0-9-]+/g, '-')
            .replace(/^-+|-+$/g, '') || 'id';
        const slug = raw
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '-')
            .replace(/^-+|-+$/g, '')
            .slice(0, 48) || 'item';
        let hash = 0x811c9dc5;
        for (let i = 0; i < raw.length; i += 1) {
            hash ^= raw.charCodeAt(i);
            hash = Math.imul(hash, 0x01000193);
        }
        const suffix = (hash >>> 0).toString(36);
        return `${safePrefix}-${slug}-${suffix}`;
    }

    function isElementVisible(el) {
        if (!el || typeof el.focus !== 'function') return false;
        if (el.disabled || (typeof el.getAttribute === 'function' && el.getAttribute('aria-disabled') === 'true')) {
            return false;
        }
        if (el.isConnected === false) return false;
        const body = typeof document !== 'undefined' ? document.body : null;
        const docEl = typeof document !== 'undefined' ? document.documentElement : null;
        let node = el;
        while (node && node !== body && node !== docEl) {
            if (node.hidden) return false;
            if (node.style && (node.style.display === 'none' || node.style.visibility === 'hidden')) {
                return false;
            }
            if (typeof getComputedStyle === 'function') {
                const style = getComputedStyle(node);
                if (style && (style.display === 'none' || style.visibility === 'hidden')) {
                    return false;
                }
            }
            node = node.parentElement;
        }
        if (typeof el.getClientRects === 'function' && el.getClientRects().length === 0) {
            return false;
        }
        return true;
    }

    function focusFirstVisible(targets, { root = null, preventScroll = false } = {}) {
        const list = Array.isArray(targets) ? targets : (targets ? [targets] : []);
        const queryRoot = root || (typeof document !== 'undefined' ? document : null);
        for (const candidate of list) {
            let el = null;
            if (typeof candidate === 'string') {
                if (queryRoot && typeof queryRoot.querySelector === 'function') {
                    el = queryRoot.querySelector(candidate);
                }
            } else if (typeof candidate === 'function') {
                el = candidate();
            } else {
                el = candidate;
            }
            if (isElementVisible(el)) {
                if (preventScroll) {
                    el.focus({ preventScroll: true });
                } else {
                    el.focus();
                }
                return el;
            }
        }
        return null;
    }

    window.omlxCommon = {
        TELEMETRY_PAUSE_STORAGE_KEY,
        TELEMETRY_PAUSE_EVENT,
        TELEMETRY_REFRESH_EVENT,
        isTelemetryPaused,
        setTelemetryPaused,
        toggleTelemetryPaused,
        onTelemetryPauseChange,
        requestTelemetryRefresh,
        onTelemetryRefresh,
        checkForUpdate,
        startUpdateCheckTimer,
        copyFallback,
        copyText,
        domId,
        downloadBlob,
        setTheme,
        applyTheme,
        makeScrollableRegion,
        createDebouncedAnnouncer,
        restoreFocus,
        focusFirstAvailable,
        focusFirstVisible,
    };
})();
