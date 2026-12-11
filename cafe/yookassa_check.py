"""Проверка подключения к тестовому магазину ЮKassa.

    .venv/bin/python -m cafe.yookassa_check            # проверить ключи и что магазин тестовый
    .venv/bin/python -m cafe.yookassa_check --pay      # + создать тестовый платёж на 1 ₽ и дать ссылку
    .venv/bin/python -m cafe.yookassa_check --status <payment_id>
    .venv/bin/python -m cafe.yookassa_check --mcp      # проверить MCP-токен: последние платежи через MCP
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid

from .mcp_yookassa import YooKassaMCP
from .payments import LiveShopError, PaymentError, YooKassaPayments, from_env
from .web import load_dotenv

TEST_CARDS = """Тестовые карты (срок — любая будущая дата, CVC и код 3-D Secure — любые):
  5555 5555 5555 4444   успешно, без 3-D Secure
  5555 5555 5555 4477   успешно, с 3-D Secure
  5555 5555 5555 4600   отказ: недостаточно средств"""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cafe.yookassa_check")
    p.add_argument("--pay", action="store_true", help="создать тестовый платёж на 1 ₽")
    p.add_argument("--status", metavar="PAYMENT_ID", help="статус платежа")
    p.add_argument("--mcp", action="store_true", help="проверить подключение к MCP ЮKassa")
    args = p.parse_args(argv)

    load_dotenv()
    if args.mcp:
        token = os.environ.get("YOOKASSA_MCP_TOKEN", "").strip()
        if not token:
            print("В .env нет YOOKASSA_MCP_TOKEN (или строка закомментирована).")
            return 1
        try:
            data = YooKassaMCP(token).call("get_payments", {"limit": 3})
        except PaymentError as e:
            print(f"✗ {e}")
            return 1
        print("✓ MCP ЮKassa отвечает. Последние платежи:")
        for item in data.get("items", []):
            print(f"  {item['id']}  {item['status']:<10} {item['amount']['value']:>8} ₽  {item.get('description', '')[:60]}")
        return 0
    provider = from_env()
    provider = getattr(provider, "rest", None) or provider  # при MCP проверяем ключи API отдельно
    if not isinstance(provider, YooKassaPayments):
        print("В .env нет YOOKASSA_SHOP_ID и YOOKASSA_SECRET_KEY. Скопируйте .env.example в .env и заполните.")
        return 1

    try:
        shop = provider.ensure_test_shop()
        print(f"✓ Ключи подходят. Магазин {shop.get('account_id', '?')}, "
              f"{'тестовый' if shop.get('test') else 'БОЕВОЙ'}, статус: {shop.get('status', '?')}")
        if args.status:
            payment = provider.payment(args.status)
            print(f"Платёж {payment['id']}: {payment['status']}, {payment['amount']['value']} ₽, "
                  f"test={payment.get('test')}")
            if payment.get("cancellation_details"):
                print(f"Причина отмены: {payment['cancellation_details']}")
        if args.pay:
            payment = provider.create(
                f"check-{uuid.uuid4().hex[:8]}", 1, "Проверка подключения", "https://yookassa.ru/"
            )
            print(f"✓ Платёж создан: {payment.id} ({payment.status})")
            print(f"Ссылка на оплату: {payment.confirmation_url}")
            print(TEST_CARDS)
            print(f"Потом проверьте статус: .venv/bin/python -m cafe.yookassa_check --status {payment.id}")
    except LiveShopError as e:
        print(f"✗ {e}")
        return 2
    except PaymentError as e:
        print(f"✗ {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
