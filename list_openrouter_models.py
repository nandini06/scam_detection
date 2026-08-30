import requests


def main() -> None:
    url = "https://openrouter.ai/api/v1/models"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    models = response.json()["data"]

    print("\nFree or zero-price models:\n")

    for model in models:
        model_id = model.get("id", "")
        name = model.get("name", "")
        pricing = model.get("pricing", {})

        prompt_price = str(pricing.get("prompt", ""))
        completion_price = str(pricing.get("completion", ""))

        is_free_variant = model_id.endswith(":free")
        is_zero_price = prompt_price == "0" and completion_price == "0"

        if is_free_variant or is_zero_price:
            print(model_id)
            print(f"  name: {name}")
            print(f"  context_length: {model.get('context_length')}")
            print()


if __name__ == "__main__":
    main()