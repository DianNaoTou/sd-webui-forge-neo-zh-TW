// Localize the prompt dialogs through the selected WebUI dictionary.
onUiLoaded(() => {
    const message = window.localization?.["Delete prompt?"];
    if (message && typeof window.confirm_clear_prompt === "function") {
        window.confirm_clear_prompt = (prompt, negativePrompt) =>
            window.confirm(message) ? ["", ""] : [prompt, negativePrompt];
    }
});

document.addEventListener("DOMContentLoaded", () => {
    const translation = window.localization?.Submit;
    if (!translation) return;

    const selector = ".physton-paste-popup .paste-submit";
    function localizeSubmit(button) {
        const label = button.firstChild;
        if (label?.nodeType === Node.TEXT_NODE && label.textContent.trim() === "Submit") {
            label.textContent = translation;
        }
    }

    document.querySelectorAll(selector).forEach(localizeSubmit);
    new MutationObserver((records) => {
        for (const { addedNodes } of records) {
            for (const node of addedNodes) {
                if (node.nodeType !== Node.ELEMENT_NODE) continue;
                if (node.matches(selector)) localizeSubmit(node);
                node.querySelectorAll(selector).forEach(localizeSubmit);
            }
        }
    }).observe(document.body, { childList: true, subtree: true });
});
