"""Rebuild the saved point sets before the tests read them."""
from heatpinn import pointstore

pointstore.restore()
