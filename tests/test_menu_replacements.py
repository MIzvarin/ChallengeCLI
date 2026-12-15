"""Regression cases for catalog substitutions in independent menus."""

import json
import unittest
from unittest.mock import Mock

from test_nutrition import ROUTE, raw_product

from fitagent.menu_replacements import MAX_REPLACEMENT_ROUNDS, complete_menu
from fitagent.nutrition import NutritionShopping
from fitagent.shopping import product_data, purchase

DRAFT = "Курица с рисом и треска с гречкой."
MISMATCH = {
    "status": "revise",
    "menu_match": False,
    "description": "Состав покупки отличается от меню.",
}


def replacement(*amounts):
    return json.dumps(
        {
            "meals": [
                {
                    "title": "Обед с рисом",
                    "portions": [{"id": 17681, "measure": "г", "amount": amount}],
                }
                for amount in amounts
            ],
            "queries": [],
            "nutrition_summary": "9999 ккал",
        }
    )


def rebuild(client, *, assess=None, initial_check=MISMATCH):
    catalog = Mock()
    nutrition = NutritionShopping(client, catalog)
    card = product_data(raw_product(name="Курица с киноа"))
    initial = nutrition.price_report([purchase(card, 100, "г")], [], None)
    payload = {
        "nutrition_request": dict(ROUTE, food_format="ready", budget_rub=None),
        "meal_count": 2,
        "menu_totals": {"kcal": 1038},
    }
    if initial_check is None:
        payload["nutrition_targets"] = {"estimates": [{"metric": "kcal"}]}
    diet, proposal, assessment = complete_menu(
        nutrition,
        payload,
        DRAFT,
        initial,
        {"каша": [card]},
        assess=assess,
        assessment=initial_check,
    )
    catalog.cart_link.return_value = "https://vkusvill.ru/"
    return nutrition.render(proposal, diet, keep_plan=True), catalog, assessment


def test_unmatched_cart_is_not_restored_after_failed_or_incomplete_replacement():
    for result in (
        "invalid JSON",
        replacement(),
        replacement(300),
        replacement(10, 10),
        replacement(1000, 1000),
    ):
        client = Mock()
        client.generate_structured.return_value = result
        answer, catalog, assessment = rebuild(client)
        assert DRAFT in answer and "Ссылка на корзину не создана" in answer
        assert "киноа" not in answer and "₽" not in answer and "9999" not in answer
        assert assessment is None
        catalog.cart_link.assert_not_called()


def test_unchecked_estimated_basket_is_not_used_if_rebuilding_fails():
    client = Mock()
    client.generate_structured.return_value = replacement()
    answer, catalog, assessment = rebuild(client, initial_check=None)
    assert assessment is None and DRAFT in answer and "киноа" not in answer
    catalog.cart_link.assert_not_called()


def test_unavailable_match_check_does_not_authorize_revised_or_initial_basket():
    client = Mock()
    client.generate_structured.return_value = replacement(100, 200)
    assess = Mock(return_value=dict(MISMATCH, status="clarify"))
    answer, catalog, _ = rebuild(client, assess=assess)
    assess.assert_called_once()
    client.generate_structured.assert_called_once()
    assert "Ссылка на корзину не создана" in answer and "киноа" not in answer
    catalog.cart_link.assert_not_called()


def test_revised_cart_rejected_by_assessment_is_not_used_as_fallback():
    client = Mock()
    client.generate_structured.return_value = replacement(100, 200)
    assess = Mock(return_value=MISMATCH)
    answer, catalog, _ = rebuild(client, assess=assess)
    assess.assert_called_once()
    assert DRAFT in answer and "киноа" not in answer
    catalog.cart_link.assert_not_called()


def test_replacement_display_and_checkout_use_the_same_servings():
    client = Mock()
    client.generate_structured.return_value = replacement(100, 200)
    answer, catalog, _ = rebuild(client)
    assert "рисом" not in answer and "9999" not in answer
    assert "Курица с киноа — 100 г. По карточкам — ккал 346.0" in answer
    assert "Курица с киноа — 200 г. По карточкам — ккал 692.0" in answer
    assert "за весь период — ккал 1038.0" in answer and "для рациона: 300 г" in answer
    catalog.cart_link.assert_called_once_with([{"id": 17681, "q": 1}])


def test_changing_search_categories_cannot_restart_round_budget():
    client = Mock()

    def search(messages, schema, purpose):
        term = schema["properties"]["queries"]["items"]["enum"][0]
        return json.dumps({"queries": [term], "meals": [], "nutrition_summary": ""})

    client.generate_structured.side_effect = search
    with unittest.mock.patch.object(NutritionShopping, "search_products", return_value=[]):
        answer, catalog, _ = rebuild(client)
    assert client.generate_structured.call_count == MAX_REPLACEMENT_ROUNDS
    assert "Ссылка на корзину не создана" in answer
    catalog.cart_link.assert_not_called()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(fn) for name, fn in globals().items() if name.startswith("test_")
    )
