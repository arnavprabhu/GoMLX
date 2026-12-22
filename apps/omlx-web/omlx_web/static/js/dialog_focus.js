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

    function isElementFocusable(el) {
        if (!el || el.isConnected === false || typeof el.focus !== 'function') return false;
        if (typeof el.matches === 'function' && el.matches(':disabled')) return false;
        if (typeof el.getClientRects === 'function' && !el.getClientRects().length) return false;
        if (typeof getComputedStyle === 'function') {
            try {
                const style = getComputedStyle(el);
                if (style && (style.visibility === 'hidden' || style.display === 'none')) return false;
            } catch (_err) {
                // Ignore non-Element mocks in unit tests.
            }
        }
        return true;
    }

    function resolveCandidate(candidate) {
        if (!candidate) return null;
        if (typeof candidate === 'function') return candidate();
        if (typeof candidate === 'string' && typeof document !== 'undefined') {
            if (typeof document.querySelector === 'function') {
                return document.querySelector(candidate);
            }
            return null;
        }
        return candidate;
    }

    function focusCandidate(candidate, { allowProgrammaticTabIndex = false } = {}) {
        const list = Array.isArray(candidate) ? candidate : [candidate];
        for (const item of list) {
            const el = resolveCandidate(item);
            if (!el) continue;
            if (allowProgrammaticTabIndex && typeof el.setAttribute === 'function'
                && (el.tabIndex === undefined || el.tabIndex < 0)) {
                el.setAttribute('tabindex', '-1');
            }
            if (isElementFocusable(el)) {
                el.focus();
                return el;
            }
        }
        return null;
    }

    function restoreFocusToTarget(target, fallback = null) {
        return focusCandidate(target) || focusCandidate(fallback, { allowProgrammaticTabIndex: true });
    }

    function createDisclosureFocusManager({ resolveTrigger = null, resolveFallback = null } = {}) {
        let savedOpener = null;
        let savedKey = null;

        function recordOpener(triggerEl = null, key = null) {
            const active = typeof document !== 'undefined' ? document.activeElement : null;
            const body = typeof document !== 'undefined' ? document.body : null;
            const candidate = triggerEl || (active && active !== body ? active : null);
            savedOpener = candidate && candidate !== body ? candidate : null;
            savedKey = key != null && key !== '' ? String(key) : null;
        }

        function focusPanel(panelEl, preferredTarget = null) {
            if (preferredTarget && focusCandidate(preferredTarget)) {
                return document.activeElement;
            }
            if (!panelEl) return null;
            if (typeof panelEl.querySelectorAll === 'function') {
                const controls = Array.from(panelEl.querySelectorAll(
                    'a[href], button, input, select, textarea, [tabindex]'
                )).filter((el) => (el.tabIndex === undefined || el.tabIndex >= 0) && isElementFocusable(el));
                if (controls.length) {
                    controls[0].focus();
                    return controls[0];
                }
            }
            return focusCandidate(panelEl, { allowProgrammaticTabIndex: true });
        }

        function restoreFocus({ key = null, resolveTrigger: overrideTrigger = null, fallback = null } = {}) {
            const opener = savedOpener;
            const lookupKey = key != null && key !== '' ? String(key) : savedKey;
            savedOpener = null;
            savedKey = null;

            if (opener && isElementFocusable(opener)) {
                opener.focus();
                return opener;
            }
            const triggerResolver = overrideTrigger || resolveTrigger;
            if (lookupKey && typeof triggerResolver === 'function') {
                const resolved = triggerResolver(lookupKey);
                if (resolved && isElementFocusable(resolved)) {
                    resolved.focus();
                    return resolved;
                }
            }
            const fallbackCandidates = fallback != null
                ? fallback
                : (typeof resolveFallback === 'function' ? resolveFallback() : resolveFallback);
            return focusCandidate(fallbackCandidates, { allowProgrammaticTabIndex: true });
        }

        function handleEscape(event, onClose) {
            if (!event || event.key !== 'Escape' || event.defaultPrevented) return false;
            if (typeof event.preventDefault === 'function') event.preventDefault();
            if (typeof event.stopPropagation === 'function') event.stopPropagation();
            if (typeof onClose === 'function') onClose();
            return true;
        }

        function clear() {
            savedOpener = null;
            savedKey = null;
        }

        return {
            recordOpener,
            focusPanel,
            restoreFocus,
            handleEscape,
            clear,
        };
    }

    function isFocusCandidateEligible(el) {
        if (!el || typeof el.focus !== 'function') return false;
        if (el.isConnected === false) return false;
        if (el.disabled) return false;
        if (typeof el.matches === 'function' && el.matches(':disabled')) return false;
        if (typeof el.getClientRects === 'function' && el.getClientRects().length === 0) return false;
        if (typeof getComputedStyle === 'function') {
            const style = getComputedStyle(el);
            if (style && (style.visibility === 'hidden' || style.display === 'none')) return false;
        }
        return true;
    }

    function resolveFocusCandidates(candidates, root) {
        const list = Array.isArray(candidates) ? candidates : [candidates];
        const queryRoot = root || (typeof document !== 'undefined' ? document : null);
        const resolved = [];
        for (const item of list) {
            if (!item) continue;
            if (typeof item === 'function') {
                try {
                    const result = item();
                    if (result) {
                        resolved.push(...resolveFocusCandidates(result, queryRoot));
                    }
                } catch (_) {
                    // Skip stale or throwing candidate getters.
                }
            } else if (typeof item === 'string') {
                if (!queryRoot) continue;
                if (typeof queryRoot.querySelectorAll === 'function') {
                    resolved.push(...Array.from(queryRoot.querySelectorAll(item)));
                } else if (typeof queryRoot.querySelector === 'function') {
                    const found = queryRoot.querySelector(item);
                    if (found) resolved.push(found);
                }
            } else if (Array.isArray(item)) {
                resolved.push(...resolveFocusCandidates(item, queryRoot));
            } else {
                resolved.push(item);
            }
        }
        return resolved;
    }

    function omlxRestoreFocus(candidates, options) {
        const opts = options || {};
        const run = () => {
            const elements = resolveFocusCandidates(candidates, opts.root);
            for (const el of elements) {
                if (isFocusCandidateEligible(el)) {
                    if (opts.preventScroll) {
                        el.focus({ preventScroll: true });
                    } else {
                        el.focus();
                    }
                    return el;
                }
            }
            return null;
        };

        if (opts.immediate) {
            return run();
        }
        const hasRaf = typeof global !== 'undefined' && typeof global.requestAnimationFrame === 'function';
        const schedule = () => (hasRaf ? global.requestAnimationFrame(run) : run());
        if (typeof opts.nextTick === 'function') {
            opts.nextTick(schedule);
            return null;
        }
        if (hasRaf) {
            global.requestAnimationFrame(run);
            return null;
        }
        return run();
    }

    if (global) {
        global.syncModalDialog = syncModalDialog;
        global.trapDialogFocus = trapDialogFocus;
        global.createDisclosureFocusManager = createDisclosureFocusManager;
        global.restoreFocusToTarget = restoreFocusToTarget;
        global.omlxRestoreFocus = omlxRestoreFocus;
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            syncModalDialog,
            trapDialogFocus,
            createDisclosureFocusManager,
            restoreFocusToTarget,
            omlxRestoreFocus,
        };
    }
})(typeof window !== 'undefined' ? window : globalThis);
