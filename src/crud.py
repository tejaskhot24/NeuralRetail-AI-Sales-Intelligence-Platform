from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Customer, Forecast, Inventory, Order, Product


def create_customer(db: Session, customer: Customer) -> Customer:
    db.add(customer)
    db.commit()
    db.refresh(customer)
    return customer


def get_customer(db: Session, customer_id: int) -> Customer | None:
    return db.get(Customer, customer_id)


def list_customers(db: Session) -> list[Customer]:
    return list(db.scalars(select(Customer).order_by(Customer.customer_id)))


def update_customer(db: Session, customer_id: int, **updates) -> Customer | None:
    customer = db.get(Customer, customer_id)
    if customer is None:
        return None
    for key, value in updates.items():
        if value is not None and hasattr(customer, key):
            setattr(customer, key, value)
    db.commit()
    db.refresh(customer)
    return customer


def delete_customer(db: Session, customer_id: int) -> bool:
    customer = db.get(Customer, customer_id)
    if customer is None:
        return False
    db.delete(customer)
    db.commit()
    return True


def create_product(db: Session, product: Product) -> Product:
    db.add(product)
    db.commit()
    db.refresh(product)
    return product


def get_product(db: Session, product_id: int) -> Product | None:
    return db.get(Product, product_id)


def list_products(db: Session) -> list[Product]:
    return list(db.scalars(select(Product).order_by(Product.product_id)))


def update_product(db: Session, product_id: int, **updates) -> Product | None:
    product = db.get(Product, product_id)
    if product is None:
        return None
    for key, value in updates.items():
        if value is not None and hasattr(product, key):
            setattr(product, key, value)
    db.commit()
    db.refresh(product)
    return product


def delete_product(db: Session, product_id: int) -> bool:
    product = db.get(Product, product_id)
    if product is None:
        return False
    db.delete(product)
    db.commit()
    return True


def create_order(db: Session, order: Order) -> Order:
    db.add(order)
    db.commit()
    db.refresh(order)
    return order


def get_order(db: Session, order_id: int) -> Order | None:
    return db.get(Order, order_id)


def list_orders(db: Session) -> list[Order]:
    return list(db.scalars(select(Order).order_by(Order.invoice_date.desc())))


def update_order(db: Session, order_id: int, **updates) -> Order | None:
    order = db.get(Order, order_id)
    if order is None:
        return None
    for key, value in updates.items():
        if value is not None and hasattr(order, key):
            setattr(order, key, value)
    db.commit()
    db.refresh(order)
    return order


def delete_order(db: Session, order_id: int) -> bool:
    order = db.get(Order, order_id)
    if order is None:
        return False
    db.delete(order)
    db.commit()
    return True


def create_forecast(db: Session, forecast: Forecast) -> Forecast:
    db.add(forecast)
    db.commit()
    db.refresh(forecast)
    return forecast


def list_forecasts(db: Session) -> list[Forecast]:
    return list(db.scalars(select(Forecast).order_by(Forecast.forecast_date.desc())))


def update_forecast(db: Session, forecast_id: int, **updates) -> Forecast | None:
    forecast = db.get(Forecast, forecast_id)
    if forecast is None:
        return None
    for key, value in updates.items():
        if value is not None and hasattr(forecast, key):
            setattr(forecast, key, value)
    db.commit()
    db.refresh(forecast)
    return forecast


def delete_forecast(db: Session, forecast_id: int) -> bool:
    forecast = db.get(Forecast, forecast_id)
    if forecast is None:
        return False
    db.delete(forecast)
    db.commit()
    return True


def create_inventory_item(db: Session, inventory_item: Inventory) -> Inventory:
    db.add(inventory_item)
    db.commit()
    db.refresh(inventory_item)
    return inventory_item


def list_inventory_items(db: Session) -> list[Inventory]:
    return list(db.scalars(select(Inventory).order_by(Inventory.inventory_id)))


def update_inventory_item(db: Session, inventory_id: int, **updates) -> Inventory | None:
    inventory_item = db.get(Inventory, inventory_id)
    if inventory_item is None:
        return None
    for key, value in updates.items():
        if value is not None and hasattr(inventory_item, key):
            setattr(inventory_item, key, value)
    db.commit()
    db.refresh(inventory_item)
    return inventory_item


def delete_inventory_item(db: Session, inventory_id: int) -> bool:
    inventory_item = db.get(Inventory, inventory_id)
    if inventory_item is None:
        return False
    db.delete(inventory_item)
    db.commit()
    return True
