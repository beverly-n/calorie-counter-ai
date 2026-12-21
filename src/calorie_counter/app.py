import html
import re
from urllib.parse import quote

from calorie_counter.conversation import ConversationController, ConversationState
from calorie_counter.service import MealService

_BACKDROP_SVG = """<svg xmlns="http://www.w3.org/2000/svg"
  width="1600" height="1200" viewBox="0 0 1600 1200">
  <g fill="none" stroke="#78937d" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
    <path fill="#e1e9d8" stroke="none" d="M0 70Q140 10 260 140T170 480Q40 530 0 420Z"/>
    <path fill="#e5eadc" stroke="none" d="M1600 170Q1440 90 1360 240T1430 570Q1560 640 1600 560Z"/>
    <g transform="translate(78 200) rotate(-12 90 70)">
      <ellipse cx="90" cy="65" rx="85" ry="34" fill="#fcf9ee"/>
      <path d="M5 65Q16 150 90 154Q164 150 175 65" fill="#d0ddc2"/>
      <path d="M21 76Q90 107 159 76"/>
      <path d="M38 55Q32 22 58 30Q68 3 85 34Q106 11 119 39Q149 25 145 56" fill="#91ad7c"/>
      <ellipse cx="67" cy="62" rx="19" ry="11" fill="#f4bf94" stroke="#dca47c"/>
      <ellipse cx="119" cy="64" rx="19" ry="11" fill="#f4bf94" stroke="#dca47c"/>
      <path d="M48 120Q90 143 132 120" stroke="#a7ba98"/>
      <path d="M132 10L170-35M142 18L180-27" stroke="#b6a17f" stroke-width="5"/>
    </g>
    <g transform="translate(1370 225) rotate(18 70 100)">
      <path d="M70 0C40 0 45 43 20 79C-15 131 3 183 70 190C137 183 155 131 120 79C95 43 100 0 70 0Z"
        fill="#91aa77"/>
      <path d="M70 17C52 17 57 48 33 86C7 129 19 167 70 174
        C121 167 133 129 107 86C83 48 88 17 70 17Z"
        fill="#e3e9b4" stroke="none"/>
      <ellipse cx="70" cy="125" rx="30" ry="33" fill="#c49a73" stroke="#b28a64"/>
    </g>
    <g transform="translate(71 690) rotate(-15 85 85)">
      <circle cx="85" cy="85" r="76" fill="#f3c5a2" stroke="#dca47c"/>
      <circle cx="85" cy="85" r="62" fill="#fbdfbc" stroke="#fcf9ee" stroke-width="5"/>
      <path d="M85 26V144M26 85H144M43 43L127 127M43 127L127 43" stroke="#fcf9ee" stroke-width="5"/>
      <path d="M98 9Q110-24 150-16Q140 17 98 9Z" fill="#9fb58c"/>
    </g>
    <g transform="translate(1378 735) rotate(-25 80 55)" fill="#a6b6a1">
      <rect x="40" y="43" width="85" height="24" rx="10" fill="#c9d4c1"/>
      <rect x="17" y="17" width="25" height="77" rx="9"/>
      <rect x="0" y="32" width="18" height="47" rx="7"/>
      <rect x="123" y="17" width="25" height="77" rx="9"/>
      <rect x="148" y="32" width="18" height="47" rx="7"/>
    </g>
    <path d="M240 560Q176 548 189 490Q243 490 240 560ZM240 560Q287 518 307 550Q291 589 240 560Z"
      fill="#b1c29d" stroke="none"/>
    <path d="M1347 103Q1298 82 1314 40Q1359 53 1347 103Z" fill="#b1c29d" stroke="none"/>
    <g fill="#e6bd97" stroke="none">
      <circle cx="231" cy="90" r="6"/><circle cx="1374" cy="608" r="5"/>
      <circle cx="196" cy="1001" r="5"/><circle cx="1483" cy="1030" r="7"/>
    </g>
  </g>
</svg>"""
_BACKDROP_URI = "data:image/svg+xml," + quote(_BACKDROP_SVG)
_APP_CSS = """
body:has(.gradio-container), gradio-app:has(.gradio-container) {
    background-color: #edf1e5 !important;
    background-image: url("BACKDROP_URI"),
        linear-gradient(135deg, #edf1e5, #fbf4e7) !important;
    background-position: center top;
    background-size: 1600px 1200px, cover;
    background-attachment: fixed;
}
gradio-app:has(.gradio-container) { min-height: 100vh; }
.gradio-container {
    box-sizing: border-box;
    width: calc(100% - 48px);
    max-width: 880px;
    margin: 48px auto;
    padding: 36px;
    border: 1px solid #dbe3cf;
    border-radius: 28px;
    background: #fffdf7;
    box-shadow: 0 16px 64px #3d563b14;
}
.gradio-container h1 { color: #38563f; letter-spacing: -0.035em; }
.gradio-container .block { border-radius: 14px; }
.gradio-container button { border-radius: 12px; }
.gradio-container button.primary { box-shadow: 0 4px 12px #38563f18; }
.dark body:has(.gradio-container), body.dark:has(.gradio-container),
body:has(.gradio-container.dark), .dark gradio-app:has(.gradio-container),
gradio-app:has(.gradio-container.dark) {
    background-color: #202b24 !important;
    background-image: linear-gradient(#202b24c7, #202b24c7), url("BACKDROP_URI") !important;
    background-size: cover, 1600px 1200px;
}
.dark .gradio-container, .gradio-container.dark {
    background: #26322b;
    border-color: #465747;
    box-shadow: 0 16px 64px #00000030;
}
.dark .gradio-container h1, .gradio-container.dark h1 { color: #d7e5c9; }
@media (max-width: 700px) {
    .gradio-container {
        width: calc(100% - 24px);
        margin: 16px auto;
        padding: 20px 16px;
        border-radius: 20px;
    }
    body:has(.gradio-container), gradio-app:has(.gradio-container) {
        background-size: 1100px 825px, cover;
    }
}
""".replace("BACKDROP_URI", _BACKDROP_URI)

_BEEF_HELP = (
    "For ground beef, specify raw or cooked and the lean percentage. "
    "Supported example: 500 g raw 90% lean ground beef."
)
_COOKED_CHICKEN_HELP = (
    "For cooked chicken breast, choose a supported preparation: "
    "roasted, grilled, stewed, braised, fried, or rotisserie. "
    "These records cover meat only, without skin, breading or sauces. "
    "Supported example: 100 g grilled chicken breast."
)
_CHICKEN_HELP = (
    "For chicken breast without preparation, provide grams for a labeled raw-weight estimate. "
    + _COOKED_CHICKEN_HELP
)
_UNCOUNTED_FOOD_HELP = {
    "ground beef": _BEEF_HELP,
    "raw ground beef": _BEEF_HELP,
    "cooked ground beef": _BEEF_HELP,
    "chicken breast": _CHICKEN_HELP,
    "cooked chicken breast": _COOKED_CHICKEN_HELP,
    "chicken": "Specify the chicken cut and whether it is raw or cooked. " + _COOKED_CHICKEN_HELP,
}


def summary(result: dict) -> str:
    if result["status"] in {"input_error", "model_error"}:
        return result["message"]
    assumptions = "\n\n".join(
        dict.fromkeys(item["assumption"] for item in result["items"] if item.get("assumption"))
    )
    total = result["total_kcal"]
    if total is not None:
        message = f"Estimated total: {total} kcal. USDA generic food averages."
        return message + ("\n\n" + assumptions if assumptions else "")
    if not any(item["kcal"] is not None for item in result["items"]):
        message = "Incomplete meal. No foods could be counted."
    else:
        message = (
            f"Incomplete meal. Known subtotal: {result['known_subtotal_kcal']} kcal. "
            "Uncounted foods are excluded."
        )
    guidance = [assumptions] if assumptions else []
    for item in result["items"]:
        if item["kcal"] is not None:
            continue
        food = " ".join(item["food"].casefold().split())
        label = re.sub(r"([\\`*_\[\]])", r"\\\1", html.escape(" ".join(item["food"].split())))
        if item["fdc_id"] is None:
            reason = _UNCOUNTED_FOOD_HELP.get(food) or (
                "We could not match this food in our saved nutrition catalog. "
                "Try banana, cooked white rice, dry oats, or grilled chicken breast."
            )
        else:
            reason = item["uncounted_reason"]
        guidance.append(f"- **{label}**. {reason}")
    if not result["items"]:
        guidance.append(
            'The model did not identify any foods. Try "100 g banana" or '
            '"150 g cooked white rice and 100 g grilled chicken breast".'
        )
    return (
        message
        + "\n\n"
        + "\n".join(guidance)
        + "\n\nEdit your full meal in Message and submit it again."
    )


def build_app(service: MealService):
    import gradio as gr

    controller = ConversationController(service)

    def view(state):
        headline = summary(state.result) if state.result else ""
        if (
            state.pending
            and state.result
            and state.result["status"] not in {"input_error", "model_error"}
        ):
            headline = "Waiting for your answer to the meal question above."
        details = (
            (state.result | {"model_extraction": state.model_result}) if state.result else None
        )
        draft = re.sub(r"([\\`*_\[\]])", r"\\\1", html.escape(state.draft))
        meal = "### Current meal\n\n" + (draft or "No meal yet.")
        return state, list(state.history), meal, headline, details, gr.skip()

    def conversation(message, state):
        return view(controller.send(message, state))

    def edit_meal(text, state):
        return view(controller.edit(text, state))

    def new_meal():
        return view(controller.reset())

    with gr.Blocks(title="Meal calorie experiment") as demo:
        gr.Markdown(
            "# Meal calorie experiment\n"
            'Send a meal such as "500 g grilled chicken breast", '
            "then answer one follow-up at a time. "
            "Send a correction or the full revised meal in Message. "
            'A correction such as "200 g banana" keeps the other foods. '
            'To replace everything, send "replace meal with 200 g banana" '
            'or "my meal is 200 g banana". '
            "Type new meal or start over to forget the current meal."
        )
        state = gr.State(ConversationState())
        chat = gr.Chatbot(label="Meal conversation", height=300)
        message = gr.Textbox(label="Message", placeholder="500 g chicken breast")
        send = gr.Button("Send", variant="primary")
        meal = gr.Markdown("### Current meal\n\nNo meal yet.", container=False)
        headline = gr.Markdown()
        result = gr.JSON(label="Counted and uncounted foods")
        outputs = [state, chat, meal, headline, result, message]
        send.click(conversation, [message, state], outputs, api_name="conversation")
        message.submit(conversation, [message, state], outputs, api_name=False)
        gr.on([], edit_meal, [message, state], outputs, api_name="edit_meal")
        gr.on([], new_meal, None, outputs, api_name="new_meal")
        gr.Examples(
            [
                ["150 g cooked white rice and 100 g roasted chicken breast"],
                ["1 medium banana and some dry oats"],
                ["100 g rice and 100 g chicken broth"],
            ],
            message,
        )
        gr.Markdown(
            "Calories use a saved USDA nutrition catalog; the app does not search USDA live. "
            "Generic food averages are estimates, not measurements of your actual meal. "
            "Unknown foods and missing amounts stay uncounted. "
            "Model output can omit or misidentify food; review every item."
        )
        # Named operations return one JSON value. They use Gradio's POST/queue protocol.
        gr.api(service.extract, api_name="extract")
        gr.api(service.analyze, api_name="analyze")
    return demo.queue(default_concurrency_limit=1)


def launch(service: MealService, port: int = 7860):
    import gradio as gr

    return build_app(service).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        show_error=True,
        css=_APP_CSS,
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="orange",
            neutral_hue="stone",
            font=["ui-sans-serif", "system-ui", "sans-serif"],
        ),
    )
