from __future__ import annotations

from backend.app.services.session_store import SupportedLanguage


EMPTY_INPUT_MESSAGES: dict[SupportedLanguage, str] = {
    "en": "I didn't catch that. Could you please repeat your request?",
    "hi": "मुझे आपकी बात ठीक से सुनाई नहीं दी। कृपया अपना प्रश्न दोहराएं।",
    "te": "మీరు చెప్పింది నాకు స్పష్టంగా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పండి.",
}

ALREADY_ESCALATED_MESSAGES: dict[SupportedLanguage, str] = {
    "en": "Your conversation has already been escalated to human support under ticket {ticket_id}. Please start a new session to ask something else.",
    "hi": "आपकी बातचीत पहले ही टिकट {ticket_id} के तहत मानव सहायता टीम को भेजी जा चुकी है। नया प्रश्न पूछने के लिए कृपया नया सत्र शुरू करें।",
    "te": "మీ సంభాషణ ఇప్పటికే టికెట్ {ticket_id} ద్వారా మానవ సహాయక బృందానికి పంపబడింది. కొత్త ప్రశ్న కోసం దయచేసి కొత్త సెషన్ ప్రారంభించండి.",
}

ESCALATED_NOW_MESSAGES: dict[SupportedLanguage, str] = {
    "en": "I am transferring you to a human support specialist and have created support ticket {ticket_id} for your request. (Local demonstration support queue.)",
    "hi": "मैं आपकी बात मानव सहायता विशेषज्ञ से जोड़ रहा हूँ और आपके अनुरोध के लिए सहायता टिकट {ticket_id} बना दिया गया है। (लोकल डेमो सपोर्ट क्यू)",
    "te": "నేను మిమ్మల్ని మానవ సహాయక నిపుణులకు కనెక్ట్ చేస్తున్నాను మరియు మీ అభ్యర్థన కోసం సపోర్ట్ టికెట్ {ticket_id} సృష్టించబడింది. (లోకల్ డెమో సపోర్ట్ క్యూ)",
}

CANCELLED_CONFIRMATION_MESSAGES: dict[SupportedLanguage, str] = {
    "en": "Okay, I have cancelled that {action} for order {order_id}. How else can I help?",
    "hi": "ठीक है, मैंने ऑर्डर {order_id} के लिए वह अनुरोध रद्द कर दिया है। मैं आपकी और क्या मदद कर सकता हूँ?",
    "te": "సరే, ఆర్డర్ {order_id} కోసం ఆ అభ్యర్థనను రద్దు చేశాను. నేను మీకు ఇంకా ఏ విధంగా సహాయం చేయగలను?",
}


def get_localized_message(
    table: dict[SupportedLanguage, str],
    language: SupportedLanguage,
    **kwargs: str,
) -> str:
    template = table.get(language, table["en"])
    return template.format(**kwargs)


ORDER_STATUS_LABELS: dict[str, dict[SupportedLanguage, str]] = {
    "pending": {
        "en": "pending",
        "hi": "लंबित",
        "te": "పెండింగ్‌లో ఉంది",
    },
    "processing": {
        "en": "processing",
        "hi": "प्रोसेसिंग में है",
        "te": "ప్రాసెసింగ్‌లో ఉంది",
    },
    "in_transit": {
        "en": "in transit",
        "hi": "रास्ते में है",
        "te": "రవాణాలో (మార్గంలో) ఉంది",
    },
    "delivered": {
        "en": "delivered",
        "hi": "डिलीवर हो चुका है",
        "te": "డెలివరీ చేయబడింది",
    },
    "cancelled": {
        "en": "cancelled",
        "hi": "रद्द कर दिया गया है",
        "te": "రద్దు చేయబడింది",
    },
    "return_requested": {
        "en": "return requested",
        "hi": "रिटर्न का अनुरोध किया गया है",
        "te": "రిటర్న్ అభ్యర్థించబడింది",
    },
}


def format_inr_from_paise(amount_paise: int | float | None) -> str:
    """Format integer paise accurately into INR currency string (e.g., 129900 -> ₹1,299.00)."""
    if amount_paise is None:
        return "₹0.00"
    rupees = float(amount_paise) / 100.0
    return f"₹{rupees:,.2f}"


def format_fast_path_tool_reply(
    tool_name: str,
    *,
    success: bool,
    data: dict,
    error_code: str | None,
    error: str | None,
    language: SupportedLanguage,
) -> str | None:
    """Return an accurate, zero-hallucination localized reply for structured DB status/catalog tools."""
    if not success:
        if error_code == "AUTHORIZATION_REQUIRED":
            return {
                "en": "Please verify your customer ID and last 4 phone digits before I can check your order.",
                "hi": "ऑर्डर की जानकारी देखने के लिए कृपया अपनी ग्राहक आईडी और फोन के आखिरी 4 अंक सत्यापित करें।",
                "te": "మీ ఆర్డర్ వివరాలు చూసే ముందు దయచేసి మీ కస్టమర్ ఐడి మరియు ఫోన్ చివరి 4 అంకెలను ధృవీకరించండి.",
            }.get(language, error)
        if error_code == "ORDER_NOT_FOUND":
            return {
                "en": error or "I couldn't find that order on your account.",
                "hi": "आपके खाते में यह ऑर्डर नहीं मिला। कृपया ऑर्डर आईडी दोबारा जांचें।",
                "te": "మీ ఖాతాలో ఆ ఆర్డర్ కనిపించలేదు. దయచేసి ఆర్డర్ ఐడిని మళ్ళీ తనిఖీ చేయండి.",
            }.get(language, error)
        return None

    if tool_name == "get_order_status":
        oid = str(data.get("order_id") or "")
        raw_status = str(data.get("order_status") or "pending").lower()
        label_map = ORDER_STATUS_LABELS.get(raw_status, {})
        status_label = label_map.get(language, raw_status.replace("_", " "))
        est_date = data.get("estimated_delivery")

        if language == "hi":
            if est_date and raw_status in {"in_transit", "processing", "pending"}:
                return f"आपका ऑर्डर {oid} अभी {status_label}। इसकी अनुमानित डिलीवरी तारीख {est_date} है।"
            return f"आपका ऑर्डर {oid} {status_label}।"
        if language == "te":
            if est_date and raw_status in {"in_transit", "processing", "pending"}:
                return f"మీ ఆర్డర్ {oid} ప్రస్తుతం {status_label}. అంచనా డెలివరీ తేదీ {est_date}."
            return f"మీ ఆర్డర్ {oid} {status_label}."
        if est_date and raw_status in {"in_transit", "processing", "pending"}:
            return f"Your order {oid} is currently {status_label}, with estimated delivery on {est_date}."
        return f"Your order {oid} is currently {status_label}."

    if tool_name == "check_return_eligibility":
        oid = str(data.get("order_id") or "")
        eligible = bool(data.get("eligible"))
        if eligible:
            refund_str = format_inr_from_paise(data.get("refund_amount_cents"))
            if language == "hi":
                return f"आपका ऑर्डर {oid} रिटर्न के लिए पात्र है (रिफंड राशि {refund_str})। क्या मैं रिटर्न शुरू करूँ?"
            if language == "te":
                return f"మీ ఆర్డర్ {oid} రిటర్న్ చేయడానికి అర్హమైనది (రీఫండ్ మొత్తం {refund_str}). నేను రిటర్న్ ప్రారంభించమంటారా?"
            return f"Order {oid} is eligible for return with an estimated refund of {refund_str}. Would you like me to initiate it?"
        reason = str(data.get("reason") or "")
        active_ret = data.get("active_return_id")
        if language == "hi":
            if active_ret:
                return f"ऑर्डर {oid} के लिए पहले से ही एक सक्रिय रिटर्न अनुरोध ({active_ret}) मौजूद है।"
            return f"ऑर्डर {oid} अभी रिटर्न के लिए पात्र नहीं है। {reason}"
        if language == "te":
            if active_ret:
                return f"ఆర్డర్ {oid} కోసం ఇప్పటికే ఒక యాక్టివ్ రిటర్న్ అభ్యర్థన ({active_ret}) ఉంది."
            return f"ఆర్డర్ {oid} ప్రస్తుతం రిటర్న్‌కు అర్హమైనది కాదు. {reason}"
        return f"Order {oid} is not eligible for return. {reason}".strip()

    if tool_name == "check_cancellation_eligibility":
        oid = str(data.get("order_id") or "")
        eligible = bool(data.get("eligible"))
        reason = str(data.get("reason") or "")
        if eligible:
            if language == "hi":
                return f"आपका ऑर्डर {oid} रद्द करने के लिए पात्र है। क्या आप इसे रद्द करने की पुष्टि करते हैं?"
            if language == "te":
                return f"మీ ఆర్డర్ {oid} రద్దు చేయడానికి అర్హమైనది. నేను దీన్ని రద్దు చేయమంటారా?"
            return f"Order {oid} is eligible for cancellation. Would you like me to confirm cancelling it?"
        if language == "hi":
            return f"ऑर्डर {oid} अभी रद्द नहीं किया जा सकता। {reason}"
        if language == "te":
            return f"ఆర్డర్ {oid} ప్రస్తుతం రద్దు చేయలేము. {reason}"
        return f"Order {oid} cannot be cancelled right now. {reason}".strip()

    if tool_name == "get_product_information":
        products = data.get("matches") or data.get("products") or []
        if not products:
            return None
        p = products[0]
        name = str(p.get("name") or "")
        price_str = format_inr_from_paise(p.get("price_cents"))
        stock = p.get("stock", 0)
        warranty = p.get("warranty_months", 0)
        if language == "hi":
            return f"{name} की कीमत {price_str} है। स्टॉक में {stock} यूनिट उपलब्ध हैं और इसमें {warranty} महीने की वारंटी है।"
        if language == "te":
            return f"{name} ధర {price_str}. స్టాక్‌లో {stock} యూనిట్లు అందుబాటులో ఉన్నాయి మరియు {warranty} నెలల వారంటీ ఉంది."
        return f"The {name} is priced at {price_str}, with {stock} units in stock and a {warranty}-month warranty."

    return None
