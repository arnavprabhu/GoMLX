/* SPDX-License-Identifier: Apache-2.0 */
/* Shared browser helpers for the dashboard and chat pages. */
(function () {
    const THEME_STORAGE_KEY = 'omlx-chat-theme';

    function trapDialogFocus(event) {
        const container = event.currentTarget;
        const controls = Array.from(container.querySelectorAll(
            'a[href], button, input, select, textarea, [tabindex]'
        )).filter((el) => el.tabIndex >= 0 && !el.matches(':disabled')
            && el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden');
        const index = controls.indexOf(document.activeElement);
        if (!controls.length || index < 0
            || (event.shiftKey ? index <= 0 : index === controls.length - 1)) {
            event.preventDefault();
            const target = event.shiftKey ? controls.at(-1) : controls[0];
            (target || container.querySelector('[autofocus]') || container).focus();
        }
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

    window.omlxCommon = {
        trapDialogFocus,
        checkForUpdate,
        startUpdateCheckTimer,
        copyFallback,
        setTheme,
        applyTheme,
    };
})();
