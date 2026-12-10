(function (global) {
    'use strict';

    const dialogReturnFocus = new WeakMap();

    function syncModalDialog(el, isOpen) {
        if (!el || typeof el.showModal !== 'function') return;
        if (isOpen) {
            if (!el.open) {
                const opener = document.activeElement;
                if (opener && opener !== document.body && !el.contains(opener)) {
                    dialogReturnFocus.set(el, opener);
                } else {
                    dialogReturnFocus.delete(el);
                }
                if (el.hasAttribute && el.hasAttribute('x-cloak')) {
                    el.removeAttribute('x-cloak');
                }
                el.showModal();
            }
            return;
        }
        if (el.open) {
            const opener = dialogReturnFocus.get(el);
            dialogReturnFocus.delete(el);
            el.close();
            if (opener && opener.isConnected && typeof opener.focus === 'function') {
                opener.focus();
            }
        }
    }

    function trapDialogFocus(event) {
        const container = event.currentTarget;
        if (!container) return;
        const controls = Array.from(container.querySelectorAll(
            'a[href], button, input, select, textarea, [tabindex]'
        )).filter(el => el.tabIndex >= 0 && !el.matches(':disabled')
            && el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden');
        if (!controls.length) {
            event.preventDefault();
            const fallback = container.querySelector('[autofocus]') || container;
            if (fallback && typeof fallback.focus === 'function') {
                fallback.focus();
            }
            return;
        }
        const index = controls.indexOf(document.activeElement);
        if (index < 0 || (event.shiftKey ? index <= 0 : index === controls.length - 1)) {
            event.preventDefault();
            const target = event.shiftKey ? controls[controls.length - 1] : controls[0];
            if (target && typeof target.focus === 'function') {
                target.focus();
            }
        }
    }

    if (global) {
        global.syncModalDialog = syncModalDialog;
        global.trapDialogFocus = trapDialogFocus;
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = { syncModalDialog, trapDialogFocus };
    }
})(typeof window !== 'undefined' ? window : globalThis);
