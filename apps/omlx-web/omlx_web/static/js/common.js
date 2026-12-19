/* SPDX-License-Identifier: Apache-2.0 */
/* Shared browser helpers for the dashboard and chat pages. */
(function () {
    const THEME_STORAGE_KEY = 'omlx-chat-theme';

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

    window.omlxCommon = {
        checkForUpdate,
        startUpdateCheckTimer,
        copyFallback,
        copyText,
        downloadBlob,
        setTheme,
        applyTheme,
        makeScrollableRegion,
        createDebouncedAnnouncer,
        restoreFocus,
    };
})();
