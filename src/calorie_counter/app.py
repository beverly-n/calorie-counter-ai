from calorie_counter.service import MealService


def summary(result: dict) -> str:
    if result["status"] in {"input_error", "model_error"}:
        return result["message"]
    total = result["total_kcal"]
    if total is not None:
        return f"Estimated total: {total} kcal. USDA generic food averages."
    return (
        f"Incomplete meal. Known subtotal: {result['known_subtotal_kcal']} kcal. "
        "Uncounted foods are excluded. Add grams or clarify the foods listed below."
    )


def build_app(service: MealService):
    import gradio as gr

    def analyze_screen(text):
        result = service.analyze(text)
        return summary(result), result

    catalog = "\n".join(
        f"- {food.name}: {food.kcal_per_100g} kcal/100 g; "
        f"source measures: {', '.join(food.portions) or 'grams only'}. FDC {food.fdc_id}."
        for food in service.catalog.foods
    )
    with gr.Blocks(title="Meal calorie experiment") as demo:
        gr.Markdown(
            "# Meal calorie experiment\n"
            "Describe what you ate. Include grams and food preparation. "
            "The model extracts your foods; code calculates estimated calories."
        )
        meal = gr.Textbox(
            label="Your meal",
            lines=3,
            placeholder="150 g cooked white rice and 100 g roasted chicken breast",
        )
        button = gr.Button("Estimate calories", variant="primary")
        headline = gr.Markdown()
        result = gr.JSON(label="Counted and uncounted foods")
        button.click(analyze_screen, meal, [headline, result], api_name=False)
        gr.Examples(
            [
                ["150 g cooked white rice and 100 g roasted chicken breast"],
                ["1 medium banana and some dry oats"],
                ["100 g rice and 100 g chicken broth"],
            ],
            meal,
        )
        with gr.Accordion("Supported foods and source measures", open=False):
            gr.Markdown(catalog)
        gr.Markdown(
            "Generic food averages are estimates, not measurements of your actual meal. "
            "Unknown foods and missing amounts stay uncounted. "
            "Model output can omit or misidentify food; review every item."
        )
        # Named operations return one JSON value. They use Gradio's POST/queue protocol.
        gr.api(service.extract, api_name="extract")
        gr.api(service.analyze, api_name="analyze")
    return demo.queue(default_concurrency_limit=1)


def launch(service: MealService, port: int = 7860):
    return build_app(service).launch(
        server_name="127.0.0.1", server_port=port, share=False, show_error=True
    )
