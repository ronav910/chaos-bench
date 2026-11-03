from .config_rollout import ConfigRollout
from .customer_record_migration import CustomerRecordMigration
from .inventory_sync import InventorySync
from .invoice_reconciliation import InvoiceReconciliation

FAMILIES = {cls.name: cls for cls in (InvoiceReconciliation, CustomerRecordMigration, InventorySync, ConfigRollout)}
