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
        checkForUpdate,
        startUpdateCheckTimer,
        copyFallback,
        copyText,
        downloadBlob,
        setTheme,
        applyTheme,
        makeScrollableRegion,
        focusFirstVisible,
    };
})();
