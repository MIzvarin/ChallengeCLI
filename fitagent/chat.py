"""Common filtering for stored basket messages."""


def basket_display(content, status="complete"):
    """Remove the advisory appendix from previously saved shopping outcomes."""
    if status in {"daily_plan", "outdated_daily_plan", "basket_recall"}:
        return content
    if not (
        "Корзина ВкусВилла: <https://vkusvill.ru/" in content
        or content.startswith(("Не удалось подобрать рацион,", "Для подбора рациона под вашу цель"))
    ):
        return content
    result, marker, appendix = content.partition("\n\nПредупреждение безопасности: ")
    if marker:
        _, memory, updates = appendix.partition("\n\nПамять обновлена:")
        return result + memory + updates
    return content
