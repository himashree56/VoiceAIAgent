/*
 * DOM manipulation helpers for the VoxAssist Voice Agent Dashboard UI.
 */

function getElements(doc = typeof document !== "undefined" ? document : null) {
    if (!doc) {
        return {};
    }
    return {
        doc,
        statusElement: doc.getElementById("status"),
        transcriptElement: doc.getElementById("transcript"),
        responseElement: doc.getElementById("response"),
        listenButtonElement: doc.getElementById("ListenButton"),
        endButtonElement: doc.getElementById("EndConversationButton"),
        thinkingElement: doc.getElementById("thinking"),
        conversationElement: doc.getElementById("conversation"),
        clearButtonElement: doc.getElementById("ClearHistoryButton"),
        languageSelectElement: doc.getElementById("languageSelect"),
        sttModeSelectElement: doc.getElementById("sttModeSelect"),
        activeLanguageBadgeElement: doc.getElementById("activeLanguageBadge"),
        connectionStatusElement: doc.getElementById("connectionStatus"),
        sessionBadgeElement: doc.getElementById("sessionBadge"),
        pipelineStateBadgeElement: doc.getElementById("pipelineStateBadge"),
        customerSelectElement: doc.getElementById("customerSelect"),
        phoneLast4InputElement: doc.getElementById("phoneLast4Input"),
        verifyButtonElement: doc.getElementById("verifyButton"),
        verifyStatusElement: doc.getElementById("verifyStatus"),
        textInputFormElement: doc.getElementById("textInputForm"),
        textInputElement: doc.getElementById("textInput"),
        sendTextButtonElement: doc.getElementById("sendTextButton"),
        escalationBannerElement: doc.getElementById("escalationBanner"),
        contextCustomerElement: doc.getElementById("contextCustomer"),
        contextOrderElement: doc.getElementById("contextOrder"),
        contextReturnElement: doc.getElementById("contextReturn"),
        contextTicketElement: doc.getElementById("contextTicket"),
    };
}

function renderKeyValueCard(doc, container, title, rows, emptyText) {
    if (!container || !doc) {
        return;
    }
    container.replaceChildren();

    const heading = doc.createElement("h3");
    heading.textContent = title;
    container.appendChild(heading);

    if (!rows || rows.length === 0) {
        const empty = doc.createElement("p");
        empty.className = "context-empty";
        empty.textContent = emptyText;
        container.appendChild(empty);
        return;
    }

    for (const [label, value] of rows) {
        const row = doc.createElement("div");
        row.className = "context-kv";

        const k = doc.createElement("span");
        k.className = "context-k";
        k.textContent = label;

        const v = doc.createElement("span");
        v.className = "context-v";
        v.textContent = value;

        row.appendChild(k);
        row.appendChild(v);
        container.appendChild(row);
    }
}

export function createUi(inputDoc) {
    const {
        doc,
        statusElement,
        transcriptElement,
        responseElement,
        listenButtonElement,
        endButtonElement,
        thinkingElement,
        conversationElement,
        clearButtonElement,
        languageSelectElement,
        sttModeSelectElement,
        activeLanguageBadgeElement,
        connectionStatusElement,
        sessionBadgeElement,
        pipelineStateBadgeElement,
        customerSelectElement,
        phoneLast4InputElement,
        verifyButtonElement,
        verifyStatusElement,
        textInputFormElement,
        textInputElement,
        sendTextButtonElement,
        escalationBannerElement,
        contextCustomerElement,
        contextOrderElement,
        contextReturnElement,
        contextTicketElement,
    } = getElements(inputDoc);

    return {
        setStatus(message) {
            if (statusElement) {
                statusElement.textContent = message;
            }
        },
        setTranscript(text) {
            if (transcriptElement) {
                transcriptElement.textContent = text;
            }
        },
        setResponse(text, { isError = false } = {}) {
            if (responseElement) {
                responseElement.textContent = text;
                responseElement.classList.toggle("error", Boolean(isError && text));
            }
        },
        setListeningstate(isListening) {
            if (listenButtonElement) {
                listenButtonElement.classList.remove("speaking");
                listenButtonElement.textContent = isListening ? "🛑 Stop Listening" : "🎙️ Start Listening";
                listenButtonElement.classList.toggle("listening", Boolean(isListening));
            }
        },
        setSpeakingState(isSpeaking) {
            if (listenButtonElement) {
                listenButtonElement.classList.remove("listening");
                listenButtonElement.classList.toggle("speaking", Boolean(isSpeaking));
                listenButtonElement.textContent = isSpeaking ? "🛑 Stop Speaking" : "🎙️ Start Listening";
            }
        },
        setThinking(isThinking) {
            if (thinkingElement) {
                thinkingElement.hidden = !isThinking;
            }
            if (listenButtonElement) {
                listenButtonElement.disabled = Boolean(isThinking);
            }
            if (sendTextButtonElement) {
                sendTextButtonElement.disabled = Boolean(isThinking);
            }
        },
        setListenDisabled(disabled) {
            if (listenButtonElement) {
                listenButtonElement.disabled = Boolean(disabled);
            }
        },
        setSendDisabled(disabled) {
            if (sendTextButtonElement) {
                sendTextButtonElement.disabled = Boolean(disabled);
            }
            if (textInputElement) {
                textInputElement.disabled = Boolean(disabled);
            }
        },
        setConnectionStatus(label, variant = "") {
            if (connectionStatusElement) {
                connectionStatusElement.textContent = label;
                connectionStatusElement.classList.remove("ok", "degraded");
                if (variant === "ok" || variant === "degraded") {
                    connectionStatusElement.classList.add(variant);
                }
            }
        },
        setSessionBadge(sessionId) {
            if (sessionBadgeElement) {
                sessionBadgeElement.textContent = sessionId
                    ? `Session: ${sessionId.slice(0, 8)}`
                    : "Session: —";
            }
        },
        setLanguageBadge(activeLanguage = "en", preference = "auto") {
            if (activeLanguageBadgeElement) {
                const code = String(activeLanguage || "en").toUpperCase();
                activeLanguageBadgeElement.textContent =
                    preference === "auto" ? `${code} · Auto` : code;
            }
        },
        setPipelineState(state = "IDLE") {
            if (pipelineStateBadgeElement) {
                const normalized = String(state || "IDLE").toUpperCase();
                pipelineStateBadgeElement.textContent = normalized.replace("_", " ");
                pipelineStateBadgeElement.className = `state-chip ${normalized.toLowerCase()}`;
            }
        },
        setVerificationState(verifiedCustomerId, message) {
            if (verifyStatusElement) {
                verifyStatusElement.textContent =
                    message || (verifiedCustomerId ? `Verified: ${verifiedCustomerId}` : "Unverified");
                verifyStatusElement.classList.toggle("verified", Boolean(verifiedCustomerId));
            }
        },
        setEscalationBanner(ticketId) {
            if (escalationBannerElement) {
                if (ticketId) {
                    escalationBannerElement.hidden = false;
                    escalationBannerElement.textContent =
                        `Escalated to local demo support queue — Ticket Reference: ${ticketId}. Click Clear Session to start a new session.`;
                } else {
                    escalationBannerElement.hidden = true;
                    escalationBannerElement.textContent = "";
                }
            }
        },
        populateCustomers(customers = []) {
            if (!customerSelectElement || !doc) {
                return;
            }
            customerSelectElement.replaceChildren();
            const defaultOpt = doc.createElement("option");
            defaultOpt.value = "";
            defaultOpt.textContent = "Demo Customer (Optional)";
            customerSelectElement.appendChild(defaultOpt);

            for (const cust of customers) {
                const opt = doc.createElement("option");
                opt.value = cust.customer_id;
                opt.textContent = `${cust.name} (${cust.customer_id})`;
                customerSelectElement.appendChild(opt);
            }
        },
        renderCustomerContext(context = {}) {
            const custRows = [];
            if (context.customer?.customer_id) {
                custRows.push(["ID", context.customer.customer_id]);
                if (context.customer.name) {
                    custRows.push(["Name", context.customer.name]);
                }
                if (context.customer.preferred_language) {
                    custRows.push(["Language", context.customer.preferred_language.toUpperCase()]);
                }
            }
            renderKeyValueCard(doc, contextCustomerElement, "Customer", custRows, "Not verified yet.");

            const orderRows = [];
            if (context.order?.order_id) {
                orderRows.push(["Order ID", context.order.order_id]);
                if (context.order.order_status) {
                    orderRows.push(["Status", context.order.order_status]);
                }
                if (context.order.payment_status) {
                    orderRows.push(["Payment", context.order.payment_status]);
                }
                if (context.order.estimated_delivery) {
                    orderRows.push(["Est. Delivery", context.order.estimated_delivery]);
                }
                if (typeof context.order.total_amount_cents === "number") {
                    const curr = context.order.currency || "INR";
                    orderRows.push(["Total", `${curr} ${(context.order.total_amount_cents / 100).toFixed(2)}`]);
                }
                if (Array.isArray(context.order.items) && context.order.items.length > 0) {
                    orderRows.push([
                        "Items",
                        context.order.items.map((i) => `${i.product_name} ×${i.quantity}`).join(", "),
                    ]);
                }
            }
            renderKeyValueCard(doc, contextOrderElement, "Active Order", orderRows, "No order queried yet.");

            const retRows = [];
            if (context.returnInfo) {
                if (context.returnInfo.return_id) {
                    retRows.push(["Return ID", context.returnInfo.return_id]);
                }
                if (context.returnInfo.status) {
                    retRows.push(["Status", context.returnInfo.status]);
                }
                if (typeof context.returnInfo.eligible === "boolean") {
                    retRows.push(["Eligible", context.returnInfo.eligible ? "Yes" : "No"]);
                }
                if (context.returnInfo.reason) {
                    retRows.push(["Note", context.returnInfo.reason]);
                }
                if (typeof context.returnInfo.refund_amount_cents === "number") {
                    retRows.push(["Refund", `INR ${(context.returnInfo.refund_amount_cents / 100).toFixed(2)}`]);
                }
            }
            renderKeyValueCard(doc, contextReturnElement, "Return / Cancellation", retRows, "No active request.");

            const ticketRows = [];
            if (context.ticket?.ticket_id) {
                ticketRows.push(["Ticket ID", context.ticket.ticket_id]);
                if (context.ticket.status) {
                    ticketRows.push(["Status", context.ticket.status]);
                }
                if (context.ticket.is_local_simulation) {
                    ticketRows.push(["Queue", "Local Demo Queue"]);
                }
            }
            renderKeyValueCard(doc, contextTicketElement, "Support / Escalation", ticketRows, "No tickets in session.");
        },
        renderConversation(messages = []) {
            if (!conversationElement || !doc) {
                return;
            }

            conversationElement.replaceChildren();

            if (!Array.isArray(messages) || messages.length === 0) {
                const empty = doc.createElement("p");
                empty.className = "conversation-empty";
                empty.textContent = "No messages yet.";
                conversationElement.appendChild(empty);
                return;
            }

            for (const entry of messages) {
                const wrapper = doc.createElement("div");
                const roleClass = entry.role === "assistant" ? "assistant" : "user";
                wrapper.className = `chat-message ${roleClass}`;

                const headerLine = doc.createElement("div");
                headerLine.className = "chat-header-line";

                const roleLabel = doc.createElement("span");
                roleLabel.className = "chat-role";
                roleLabel.textContent = roleClass === "assistant" ? "VoxAssist" : "You";
                headerLine.appendChild(roleLabel);

                const timeLabel = doc.createElement("span");
                timeLabel.className = "chat-time";
                timeLabel.textContent =
                    entry.timestamp ||
                    new Date().toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                    });
                headerLine.appendChild(timeLabel);

                const textBody = doc.createElement("span");
                textBody.className = "chat-text";
                textBody.textContent = entry.content;

                wrapper.appendChild(headerLine);
                wrapper.appendChild(textBody);

                const tools = Array.isArray(entry.toolsUsed) ? entry.toolsUsed : [];
                const sources = Array.isArray(entry.sources) ? entry.sources : [];
                if (tools.length > 0 || sources.length > 0) {
                    const metaRow = doc.createElement("div");
                    metaRow.className = "chat-meta";
                    for (const toolName of tools) {
                        const chip = doc.createElement("span");
                        chip.className = "meta-chip";
                        chip.textContent = `⚙ ${toolName}`;
                        metaRow.appendChild(chip);
                    }
                    const seenDocs = new Set();
                    for (const src of sources) {
                        const docId = src?.doc_id;
                        if (!docId || seenDocs.has(docId)) {
                            continue;
                        }
                        seenDocs.add(docId);
                        const chip = doc.createElement("span");
                        chip.className = "meta-chip source";
                        chip.textContent = src.section ? `📄 ${docId} · ${src.section}` : `📄 ${docId}`;
                        metaRow.appendChild(chip);
                    }
                    wrapper.appendChild(metaRow);
                }

                conversationElement.appendChild(wrapper);
            }

            conversationElement.scrollTop = conversationElement.scrollHeight;
        },
        getListenButton() {
            return listenButtonElement || null;
        },
        getEndButton() {
            return endButtonElement || null;
        },
        getClearButton() {
            return clearButtonElement || null;
        },
        getLanguageSelect() {
            return languageSelectElement || null;
        },
        getSttModeSelect() {
            return sttModeSelectElement || null;
        },
        getVerifyButton() {
            return verifyButtonElement || null;
        },
        getCustomerSelect() {
            return customerSelectElement || null;
        },
        getPhoneLast4Input() {
            return phoneLast4InputElement || null;
        },
        getTextInputForm() {
            return textInputFormElement || null;
        },
        getTextInput() {
            return textInputElement || null;
        },
    };
}

const defaultUi = createUi();

export function setStatus(message) {
    defaultUi.setStatus(message);
}

export function setTranscript(text) {
    defaultUi.setTranscript(text);
}

export function setResponse(text, options) {
    defaultUi.setResponse(text, options);
}

export function setListeningstate(isListening) {
    defaultUi.setListeningstate(isListening);
}

export function setSpeakingState(isSpeaking) {
    defaultUi.setSpeakingState(isSpeaking);
}

export function setThinking(isThinking) {
    defaultUi.setThinking(isThinking);
}

export function setListenDisabled(disabled) {
    defaultUi.setListenDisabled(disabled);
}

export function renderConversation(messages) {
    defaultUi.renderConversation(messages);
}

export function getListenButton() {
    return defaultUi.getListenButton();
}

export function getEndButton() {
    return defaultUi.getEndButton();
}

export function getClearButton() {
    return defaultUi.getClearButton();
}

export function getLanguageSelect() {
    return defaultUi.getLanguageSelect();
}

export function getSttModeSelect() {
    return defaultUi.getSttModeSelect();
}

export function getVerifyButton() {
    return defaultUi.getVerifyButton();
}

export function getCustomerSelect() {
    return defaultUi.getCustomerSelect();
}

export function getPhoneLast4Input() {
    return defaultUi.getPhoneLast4Input();
}

export function getTextInputForm() {
    return defaultUi.getTextInputForm();
}

export function getTextInput() {
    return defaultUi.getTextInput();
}

export function setSendDisabled(disabled) {
    defaultUi.setSendDisabled(disabled);
}

export function setConnectionStatus(label, variant) {
    defaultUi.setConnectionStatus(label, variant);
}

export function setSessionBadge(sessionId) {
    defaultUi.setSessionBadge(sessionId);
}

export function setLanguageBadge(activeLanguage, preference) {
    defaultUi.setLanguageBadge(activeLanguage, preference);
}

export function setPipelineState(state) {
    defaultUi.setPipelineState(state);
}

export function setVerificationState(verifiedCustomerId, message) {
    defaultUi.setVerificationState(verifiedCustomerId, message);
}

export function setEscalationBanner(ticketId) {
    defaultUi.setEscalationBanner(ticketId);
}

export function populateCustomers(customers) {
    defaultUi.populateCustomers(customers);
}

export function renderCustomerContext(context) {
    defaultUi.renderCustomerContext(context);
}
