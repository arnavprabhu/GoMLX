/* SPDX-License-Identifier: Apache-2.0 */
/* Shared accessible menu and tooltip controller for dashboard and chat views. */
(function (global) {
    'use strict';

    const MENU_ITEM_SELECTOR = '[role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]';
    const DEFAULT_CLOSE_DELAY_MS = 150;
    const dismissibles = new Set();
    let tooltipCounter = 0;
    let escapeListenerInstalled = false;

    function isVisibleElement(el) {
        if (!el || el.disabled) return false;
        if (typeof el.matches === 'function' && el.matches(':disabled')) return false;
        if (el.getAttribute && el.getAttribute('aria-disabled') === 'true') return false;
        if (typeof el.getClientRects === 'function' && el.getClientRects().length === 0) return false;
        if (typeof global.getComputedStyle === 'function') {
            const style = global.getComputedStyle(el);
            if (style && (style.display === 'none' || style.visibility === 'hidden')) return false;
        }
        return true;
    }

    function getMenuItems(menuEl) {
        if (!menuEl || typeof menuEl.querySelectorAll !== 'function') return [];
        return Array.from(menuEl.querySelectorAll(MENU_ITEM_SELECTOR)).filter(isVisibleElement);
    }

    function resolveElement(ref) {
        if (!ref) return null;
        if (typeof ref === 'string') {
            return typeof document !== 'undefined' ? document.getElementById(ref) : null;
        }
        return ref;
    }

    function focusMenuItem(menuRef, position = 'first') {
        const tryFocus = (retriesLeft) => {
            const menuEl = resolveElement(menuRef);
            const items = getMenuItems(menuEl);
            if (items.length > 0) {
                const target = position === 'last' ? items[items.length - 1] : items[0];
                if (target && typeof target.focus === 'function') {
                    target.focus();
                    return true;
                }
            }
            if (retriesLeft > 0) {
                const schedule = typeof global.requestAnimationFrame === 'function'
                    ? (cb) => global.requestAnimationFrame(cb)
                    : (cb) => setTimeout(cb, 0);
                schedule(() => tryFocus(retriesLeft - 1));
            }
            return false;
        };
        return tryFocus(2);
    }

    function handleMenuTriggerKeydown(event, options) {
        if (!event || event.altKey || event.ctrlKey || event.metaKey) return false;
        const key = event.key;
        if (key === 'Enter' || key === ' ' || key === 'Spacebar' || key === 'ArrowDown') {
            event.preventDefault();
            if (options && typeof options.open === 'function') {
                options.open('first');
            }
            return true;
        }
        if (key === 'ArrowUp') {
            event.preventDefault();
            if (options && typeof options.open === 'function') {
                options.open('last');
            }
            return true;
        }
        if (key === 'Escape' && options && typeof options.isOpen === 'function' && options.isOpen()) {
            event.preventDefault();
            if (typeof event.stopPropagation === 'function') event.stopPropagation();
            if (typeof options.close === 'function') {
                options.close(false);
            }
            return true;
        }
        return false;
    }

    function handleMenuKeydown(event, closeFn, triggerRef) {
        if (!event || event.altKey || event.ctrlKey || event.metaKey) return false;
        const key = event.key;
        const menuEl = event.currentTarget;

        if (key === 'Tab') {
            if (typeof closeFn === 'function') closeFn();
            return true;
        }

        if (key === 'Escape') {
            event.preventDefault();
            if (typeof event.stopPropagation === 'function') event.stopPropagation();
            const active = typeof document !== 'undefined' ? document.activeElement : null;
            const focusInsideMenu = Boolean(menuEl && active && typeof menuEl.contains === 'function' && menuEl.contains(active));
            if (typeof closeFn === 'function') closeFn();
            if (focusInsideMenu) {
                const triggerEl = resolveElement(triggerRef);
                if (triggerEl && typeof triggerEl.focus === 'function') {
                    triggerEl.focus();
                }
            }
            return true;
        }

        if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(key)) return false;
        const items = getMenuItems(menuEl);
        if (!items.length) return false;

        event.preventDefault();
        const active = typeof document !== 'undefined' ? document.activeElement : null;
        const currentIndex = items.indexOf(active);
        let nextIndex = 0;
        if (key === 'Home') {
            nextIndex = 0;
        } else if (key === 'End') {
            nextIndex = items.length - 1;
        } else if (key === 'ArrowDown') {
            nextIndex = currentIndex < 0 ? 0 : (currentIndex + 1) % items.length;
        } else if (key === 'ArrowUp') {
            nextIndex = currentIndex <= 0 ? items.length - 1 : currentIndex - 1;
        }
        if (items[nextIndex] && typeof items[nextIndex].focus === 'function') {
            items[nextIndex].focus();
        }
        return true;
    }

    function handlePopoverKeydown(event, closeFn, triggerRef) {
        if (!event || event.altKey || event.ctrlKey || event.metaKey) return false;
        if (event.key !== 'Escape') return false;
        event.preventDefault();
        if (typeof event.stopPropagation === 'function') event.stopPropagation();
        const containerEl = event.currentTarget;
        const active = typeof document !== 'undefined' ? document.activeElement : null;
        const focusInside = Boolean(
            !containerEl
            || (active && typeof containerEl.contains === 'function' && containerEl.contains(active))
        );
        if (typeof closeFn === 'function') closeFn();
        if (focusInside) {
            const triggerEl = resolveElement(triggerRef);
            if (triggerEl && typeof triggerEl.focus === 'function') {
                triggerEl.focus();
            }
        }
        return true;
    }

    function omlxMenu(config = {}) {
        return {
            open: false,

            toggle() {
                if (this.open) {
                    this.closeMenu(false);
                } else {
                    this.openMenu(false);
                }
            },

            openMenu(focusPos = false) {
                this.open = true;
                if (focusPos) {
                    const position = focusPos === 'last' ? 'last' : 'first';
                    const focus = () => focusMenuItem(this.$refs?.panel || config.panelId || null, position);
                    if (typeof this.$nextTick === 'function') {
                        this.$nextTick(focus);
                    } else {
                        focus();
                    }
                }
            },

            closeMenu(restoreFocus = false) {
                const wasOpen = this.open;
                this.open = false;
                if (restoreFocus && wasOpen) {
                    const triggerEl = resolveElement(this.$refs?.trigger || config.triggerId || null);
                    if (triggerEl && typeof triggerEl.focus === 'function') {
                        triggerEl.focus();
                    }
                }
            },

            onTriggerKeydown(event) {
                return handleMenuTriggerKeydown(event, {
                    isOpen: () => Boolean(this.open),
                    open: (focusPos) => this.openMenu(focusPos),
                    close: (restoreFocus) => this.closeMenu(restoreFocus),
                });
            },

            onPanelKeydown(event) {
                return handleMenuKeydown(
                    event,
                    () => this.closeMenu(false),
                    this.$refs?.trigger || config.triggerId || null
                );
            },
        };
    }

    function omlxPopover(config = {}) {
        return {
            open: false,

            toggle() {
                this.open = !this.open;
            },

            openPopover() {
                this.open = true;
            },

            closePopover(restoreFocus = false) {
                const wasOpen = this.open;
                this.open = false;
                if (restoreFocus && wasOpen) {
                    const triggerEl = resolveElement(this.$refs?.trigger || config.triggerId || null);
                    if (triggerEl && typeof triggerEl.focus === 'function') {
                        triggerEl.focus();
                    }
                }
            },

            onKeydown(event) {
                if (!this.open) return false;
                return handlePopoverKeydown(
                    event,
                    () => this.closePopover(false),
                    this.$refs?.trigger || config.triggerId || null
                );
            },
        };
    }

    function handleDocumentEscape(event) {
        if (!event || event.key !== 'Escape' || event.defaultPrevented) return;
        let dismissed = false;
        for (const fn of Array.from(dismissibles)) {
            if (typeof fn === 'function' && fn() === true) {
                dismissed = true;
            }
        }
        if (dismissed) {
            event.preventDefault();
        }
    }

    function ensureEscapeListener() {
        if (escapeListenerInstalled || typeof document === 'undefined' || typeof document.addEventListener !== 'function') {
            return;
        }
        document.addEventListener('keydown', handleDocumentEscape);
        escapeListenerInstalled = true;
    }

    function registerDismissible(fn) {
        if (typeof fn !== 'function') return () => {};
        ensureEscapeListener();
        dismissibles.add(fn);
        return () => {
            dismissibles.delete(fn);
        };
    }

    function linkDescribedBy(el, tipId) {
        if (!el || !tipId || typeof el.getAttribute !== 'function' || typeof el.setAttribute !== 'function') return;
        const current = (el.getAttribute('aria-describedby') || '').trim();
        const tokens = current ? current.split(/\s+/) : [];
        if (!tokens.includes(tipId)) {
            tokens.push(tipId);
            el.setAttribute('aria-describedby', tokens.join(' '));
        }
    }

    function unlinkDescribedBy(el, tipId) {
        if (!el || !tipId || typeof el.getAttribute !== 'function') return;
        const current = (el.getAttribute('aria-describedby') || '').trim();
        if (!current) return;
        const tokens = current.split(/\s+/).filter((token) => token && token !== tipId);
        if (tokens.length > 0) {
            el.setAttribute('aria-describedby', tokens.join(' '));
        } else if (typeof el.removeAttribute === 'function') {
            el.removeAttribute('aria-describedby');
        }
    }

    function omlxTooltip(staticId = '', closeDelayMs = DEFAULT_CLOSE_DELAY_MS) {
        const tipId = staticId || `omlx-tooltip-${++tooltipCounter}`;
        return {
            open: false,
            tipId,
            _closeTimer: null,
            _unregisterEscape: null,

            init() {
                this._unregisterEscape = registerDismissible(() => {
                    if (!this.open) return false;
                    this.hide();
                    return true;
                });
            },

            destroy() {
                this.cancelHide();
                if (this._unregisterEscape) {
                    this._unregisterEscape();
                    this._unregisterEscape = null;
                }
            },

            show() {
                this.cancelHide();
                if (!this._unregisterEscape) {
                    this._unregisterEscape = registerDismissible(() => {
                        if (!this.open) return false;
                        this.hide();
                        return true;
                    });
                }
                this.open = true;
            },

            cancelHide() {
                if (this._closeTimer) {
                    clearTimeout(this._closeTimer);
                    this._closeTimer = null;
                }
            },

            scheduleHide() {
                this.cancelHide();
                this._closeTimer = setTimeout(() => {
                    this._closeTimer = null;
                    this.open = false;
                }, closeDelayMs);
            },

            hide() {
                this.cancelHide();
                this.open = false;
            },
        };
    }

    const api = {
        DEFAULT_CLOSE_DELAY_MS,
        getMenuItems,
        focusMenuItem,
        handleMenuTriggerKeydown,
        handleMenuKeydown,
        handlePopoverKeydown,
        handleDocumentEscape,
        registerDismissible,
        linkDescribedBy,
        unlinkDescribedBy,
        omlxMenu,
        omlxPopover,
        omlxTooltip,
    };

    ensureEscapeListener();

    if (global) {
        global.omlxMenuTooltip = api;
        global.omlxMenu = omlxMenu;
        global.omlxPopover = omlxPopover;
        global.omlxTooltip = omlxTooltip;
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    }
})(typeof window !== 'undefined' ? window : globalThis);
