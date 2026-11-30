
/**
 * Drives the ambient background orbs on the Generate page. The orb colour follows what the generator is doing:
 * idle (indigo), generating (amber), finished (emerald), error (rose).
 * This only reads existing page state (the interrupt button's busy class, the error toast, the generate handler's interrupt counter) and sets one attribute on the body. It does not change any generation behaviour.
 */
class T2IAmbientHelper {

    /**
     * Creates the helper and starts watching the page.
     */
    constructor() {
        this.state = '';
        this.busy = false;
        this.interruptButton = document.getElementById('alt_interrupt_button');
        this.errorBox = document.getElementById('error_toast_box');
        this.idleTimer = null;
        this.errorTimer = null;
        this.init();
    }

    /**
     * Starts the observers and sets the initial visual state.
     */
    init() {
        if (this.interruptButton) {
            let busyObserver = new MutationObserver(() => this.refreshBusy());
            busyObserver.observe(this.interruptButton, { attributes: true, attributeFilter: ['class'] });
        }
        if (this.errorBox) {
            let errorObserver = new MutationObserver(() => {
                if (this.errorBox.classList.contains('show')) {
                    this.onError();
                }
            });
            errorObserver.observe(this.errorBox, { attributes: true, attributeFilter: ['class'], childList: true, characterData: true, subtree: true });
        }
        this.setState('idle');
    }

    /**
     * Sets the activity state on the page body, which the stylesheet reads as data-t2i-state.
     * @param {string} state - One of idle, generating, success, or error.
     */
    setState(state) {
        if (this.state == state) {
            return;
        }
        this.state = state;
        document.body.dataset.t2iState = state;
    }

    /**
     * Cancels the timer that would return a finished state to idle.
     */
    clearIdleTimer() {
        clearTimeout(this.idleTimer);
        this.idleTimer = null;
    }

    /**
     * Picks the state to show once a transient state (error) has finished, based on whether generation is still running.
     */
    settle() {
        if (this.busy) {
            this.setState('generating');
        }
        else {
            this.setState('idle');
        }
    }

    /**
     * Reacts to a change in the interrupt button, which is only un-hidden while generations are queued or running.
     */
    refreshBusy() {
        let nowBusy = !this.interruptButton.classList.contains('interrupt-button-none');
        if (nowBusy == this.busy) {
            return;
        }
        this.busy = nowBusy;
        if (nowBusy) {
            this.clearIdleTimer();
            if (this.state != 'error') {
                this.setState('generating');
            }
            return;
        }
        if (this.state == 'error') {
            return;
        }
        let interrupted = typeof mainGenHandler != 'undefined' && mainGenHandler.interrupted >= mainGenHandler.batchesEver;
        if (interrupted) {
            this.setState('idle');
            return;
        }
        this.setState('success');
        this.idleTimer = setTimeout(() => {
            this.idleTimer = null;
            this.settle();
        }, 3500);
    }

    /**
     * Shows the error colour when an error toast appears, then settles back.
     */
    onError() {
        this.clearIdleTimer();
        clearTimeout(this.errorTimer);
        this.setState('error');
        this.errorTimer = setTimeout(() => {
            this.errorTimer = null;
            this.settle();
        }, 4500);
    }
}

t2iAmbientHelper = new T2IAmbientHelper();
