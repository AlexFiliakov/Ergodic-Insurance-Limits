"""Unit tests for AccrualManager."""

from decimal import Decimal

import pytest

from ergodic_insurance.accrual_manager import (
    AccrualItem,
    AccrualManager,
    AccrualType,
    PaymentSchedule,
)


class TestAccrualManager:
    """Test AccrualManager functionality."""

    def test_initialization(self):
        """Test AccrualManager initialization."""
        manager = AccrualManager()
        assert manager.current_period == 0
        assert manager.get_total_accrued_expenses() == 0
        assert manager.get_total_accrued_revenues() == 0

    def test_record_expense_accrual_immediate(self):
        """Test recording an expense with immediate payment schedule."""
        manager = AccrualManager()
        accrual = manager.record_expense_accrual(
            item_type=AccrualType.WAGES,
            amount=10000.0,
            payment_schedule=PaymentSchedule.IMMEDIATE,
            description="Monthly wages",
        )

        assert accrual.amount == 10000.0
        assert accrual.item_type == AccrualType.WAGES
        assert accrual.payment_schedule == PaymentSchedule.IMMEDIATE
        assert accrual.payment_dates == [0]
        assert manager.get_total_accrued_expenses() == 10000.0

    def test_record_expense_accrual_quarterly(self):
        """Test recording an expense with quarterly payment schedule."""
        manager = AccrualManager()
        manager.current_period = 1  # February
        accrual = manager.record_expense_accrual(
            item_type=AccrualType.TAXES,
            amount=40000.0,
            payment_schedule=PaymentSchedule.QUARTERLY,
            description="Annual taxes",
        )

        # Should schedule payments for months 3, 5, 8, 11 (0-indexed)
        assert accrual.payment_dates == [3, 5, 8, 11]
        assert accrual.amount == 40000.0

    def test_record_expense_accrual_custom(self):
        """Test recording an expense with custom payment schedule."""
        manager = AccrualManager()
        payment_dates = [6, 12, 18]
        accrual = manager.record_expense_accrual(
            item_type=AccrualType.INSURANCE_CLAIMS,
            amount=100000.0,
            payment_schedule=PaymentSchedule.CUSTOM,
            payment_dates=payment_dates,
            description="Large claim settlement",
        )

        assert accrual.payment_dates == payment_dates
        assert accrual.amount == 100000.0

    def test_record_expense_accrual_custom_no_dates_raises(self):
        """Test that custom schedule without dates raises error."""
        manager = AccrualManager()
        with pytest.raises(ValueError, match="Custom schedule requires payment_dates"):
            manager.record_expense_accrual(
                item_type=AccrualType.OTHER, amount=5000.0, payment_schedule=PaymentSchedule.CUSTOM
            )

    def test_record_revenue_accrual(self):
        """Test recording accrued revenue."""
        manager = AccrualManager()
        collection_dates = [3, 6]
        accrual = manager.record_revenue_accrual(
            amount=20000.0, collection_dates=collection_dates, description="Service revenue"
        )

        assert accrual.item_type == AccrualType.REVENUE
        assert accrual.amount == 20000.0
        assert accrual.payment_dates == collection_dates
        assert manager.get_total_accrued_revenues() == 20000.0

    def test_process_payment_single_accrual(self):
        """Test processing payment against single accrual."""
        manager = AccrualManager()
        manager.record_expense_accrual(
            item_type=AccrualType.WAGES, amount=10000.0, payment_schedule=PaymentSchedule.IMMEDIATE
        )

        payments = manager.process_payment(AccrualType.WAGES, 5000.0)

        assert len(payments) == 1
        assert payments[0][1] == 5000.0  # Amount applied
        assert manager.get_total_accrued_expenses() == 5000.0  # Remaining

    def test_process_payment_multiple_accruals_fifo(self):
        """Test FIFO payment processing across multiple accruals."""
        manager = AccrualManager()

        # Create multiple wage accruals
        manager.record_expense_accrual(AccrualType.WAGES, 5000.0)
        manager.advance_period()
        manager.record_expense_accrual(AccrualType.WAGES, 7000.0)
        manager.advance_period()
        manager.record_expense_accrual(AccrualType.WAGES, 3000.0)

        # Process payment that spans multiple accruals
        payments = manager.process_payment(AccrualType.WAGES, 10000.0)

        assert len(payments) == 2
        assert payments[0][1] == 5000.0  # First accrual fully paid
        assert payments[1][1] == 5000.0  # Second accrual partially paid
        assert manager.get_total_accrued_expenses() == 5000.0  # Remaining

    def test_process_payment_overpayment(self):
        """Test processing payment larger than accruals."""
        manager = AccrualManager()
        manager.record_expense_accrual(AccrualType.TAXES, 5000.0)

        payments = manager.process_payment(AccrualType.TAXES, 8000.0)

        assert len(payments) == 1
        assert payments[0][1] == 5000.0
        assert manager.get_total_accrued_expenses() == 0

    def test_get_quarterly_tax_schedule(self):
        """Test quarterly tax payment schedule generation."""
        manager = AccrualManager()
        manager.current_period = 2  # March

        schedule = manager.get_quarterly_tax_schedule(40000.0)

        assert len(schedule) == 4
        assert all(amount == 10000.0 for _, amount in schedule)
        assert [period for period, _ in schedule] == [3, 5, 8, 11]

    @pytest.mark.parametrize(
        "annual, regular, final",
        [
            ("100.01", "25.00", "25.01"),
            ("100.02", "25.01", "24.99"),
            ("100.035", "25.01", "25.01"),
            ("0.02", "0.00", "0.02"),
        ],
    )
    def test_quarterly_tax_rounding(self, annual, regular, final):
        """The last installment absorbs the difference without reversing direction."""
        schedule = AccrualManager().get_quarterly_tax_schedule(Decimal(annual))
        amounts = [amount for _, amount in schedule]
        assert amounts == [Decimal(regular)] * 3 + [Decimal(final)]
        assert all(amount.as_tuple().exponent == -2 for amount in amounts)

    def test_quarterly_tax_totals_over_twenty_years(self):
        manager = AccrualManager()
        paid = Decimal(0)
        for year in range(20):
            manager.current_period = year * 12
            schedule = manager.get_quarterly_tax_schedule(Decimal("5000.03"))
            paid += sum(amount.quantize(Decimal("0.01")) for _, amount in schedule)
        assert paid == Decimal("100000.60")

    def test_get_claim_payment_schedule_default(self):
        """Test claim payment schedule with default pattern."""
        manager = AccrualManager()
        manager.current_period = 0

        schedule = manager.get_claim_payment_schedule(100000.0)

        assert len(schedule) == 4
        expected_amounts = [40000.0, 30000.0, 20000.0, 10000.0]
        for i, (period, amount) in enumerate(schedule):
            assert period == i * 12
            assert amount == expected_amounts[i]

    def test_get_claim_payment_schedule_custom(self):
        """Test claim payment schedule with custom pattern."""
        manager = AccrualManager()
        custom_pattern = [0.5, 0.3, 0.2]

        schedule = manager.get_claim_payment_schedule(100000.0, custom_pattern)  # type: ignore[arg-type]

        assert len(schedule) == 3
        expected_amounts = [50000.0, 30000.0, 20000.0]
        for i, (_, amount) in enumerate(schedule):
            assert amount == expected_amounts[i]

    def test_get_accruals_by_type(self):
        """Test retrieving accruals by type."""
        manager = AccrualManager()
        manager.record_expense_accrual(AccrualType.WAGES, 5000.0)
        manager.record_expense_accrual(AccrualType.WAGES, 3000.0)
        manager.record_expense_accrual(AccrualType.TAXES, 2000.0)
        manager.record_revenue_accrual(10000.0)

        wage_accruals = manager.get_accruals_by_type(AccrualType.WAGES)
        assert len(wage_accruals) == 2
        assert sum(a.amount for a in wage_accruals) == 8000.0

        tax_accruals = manager.get_accruals_by_type(AccrualType.TAXES)
        assert len(tax_accruals) == 1
        assert tax_accruals[0].amount == 2000.0

        revenue_accruals = manager.get_accruals_by_type(AccrualType.REVENUE)
        assert len(revenue_accruals) == 1
        assert revenue_accruals[0].amount == 10000.0

    def test_get_payments_due(self):
        """Test getting payments due in specific period."""
        manager = AccrualManager()

        # Create accruals with different payment schedules
        manager.record_expense_accrual(AccrualType.WAGES, 12000.0, PaymentSchedule.QUARTERLY)
        manager.record_expense_accrual(AccrualType.TAXES, 4000.0, PaymentSchedule.ANNUAL)

        # Check payments due in month 3 (first quarterly payment)
        payments_due = manager.get_payments_due(period=3)
        assert AccrualType.WAGES in payments_due
        assert payments_due[AccrualType.WAGES] == 3000.0  # 12000 / 4

        # Check payments due in month 12 (annual payment)
        payments_due = manager.get_payments_due(period=12)
        assert AccrualType.TAXES in payments_due
        assert payments_due[AccrualType.TAXES] == 4000.0

    def test_advance_period(self):
        """Test period advancement."""
        manager = AccrualManager()
        assert manager.current_period == 0

        manager.advance_period()
        assert manager.current_period == 1

        manager.advance_period(5)
        assert manager.current_period == 6

    def test_get_balance_sheet_items(self):
        """Test balance sheet item generation."""
        manager = AccrualManager()

        # Create various accruals
        manager.record_expense_accrual(AccrualType.WAGES, 5000.0)
        manager.record_expense_accrual(AccrualType.TAXES, 10000.0)
        manager.record_expense_accrual(AccrualType.INTEREST, 2000.0)
        manager.record_revenue_accrual(8000.0)

        balance_sheet = manager.get_balance_sheet_items()

        assert balance_sheet["accrued_expenses"] == 17000.0
        assert balance_sheet["accrued_revenues"] == 8000.0
        assert balance_sheet["accrued_wages"] == 5000.0
        assert balance_sheet["accrued_taxes"] == 10000.0
        assert balance_sheet["accrued_interest"] == 2000.0

    def test_clear_fully_paid(self):
        """Test clearing fully paid accruals."""
        manager = AccrualManager()

        # Create accruals
        manager.record_expense_accrual(AccrualType.WAGES, 5000.0)
        manager.record_expense_accrual(AccrualType.WAGES, 3000.0)
        manager.record_revenue_accrual(2000.0)

        # Fully pay first wage accrual and revenue
        manager.process_payment(AccrualType.WAGES, 5000.0)
        manager.process_payment(AccrualType.REVENUE, 2000.0)

        # Clear fully paid
        manager.clear_fully_paid()

        wage_accruals = manager.get_accruals_by_type(AccrualType.WAGES)
        assert len(wage_accruals) == 1
        assert wage_accruals[0].amount == 3000.0

        revenue_accruals = manager.get_accruals_by_type(AccrualType.REVENUE)
        assert len(revenue_accruals) == 0

    def test_accrual_item_properties(self):
        """Test AccrualItem properties."""
        item = AccrualItem(
            item_type=AccrualType.WAGES,
            amount=10000.0,  # type: ignore[arg-type]
            period_incurred=0,
            payment_schedule=PaymentSchedule.IMMEDIATE,
        )

        assert item.remaining_balance == 10000.0
        assert not item.is_fully_paid

        item.amounts_paid.append(5000.0)  # type: ignore[arg-type]
        assert item.remaining_balance == 5000.0
        assert not item.is_fully_paid

        item.amounts_paid.append(5000.0)  # type: ignore[arg-type]
        assert item.remaining_balance == 0.0
        assert item.is_fully_paid

    def test_multiple_period_operations(self):
        """Test operations across multiple periods."""
        manager = AccrualManager()

        # Month 0: Record annual tax liability
        manager.record_expense_accrual(AccrualType.TAXES, 40000.0, PaymentSchedule.QUARTERLY)

        # Month 3: First quarterly payment
        manager.current_period = 3
        payments_due = manager.get_payments_due()
        assert AccrualType.TAXES in payments_due
        assert payments_due[AccrualType.TAXES] == 10000.0

        # Process the payment
        manager.process_payment(AccrualType.TAXES, 10000.0)
        assert manager.get_total_accrued_expenses() == 30000.0

        # Month 5: Second quarterly payment
        manager.current_period = 5
        payments_due = manager.get_payments_due()
        assert payments_due[AccrualType.TAXES] == 10000.0

        manager.process_payment(AccrualType.TAXES, 10000.0)
        assert manager.get_total_accrued_expenses() == 20000.0

    def test_concurrent_accruals_same_type(self):
        """Test handling multiple concurrent accruals of same type."""
        manager = AccrualManager()

        # Create multiple tax accruals
        manager.record_expense_accrual(
            AccrualType.TAXES, 20000.0, PaymentSchedule.QUARTERLY, description="Federal taxes"
        )
        manager.record_expense_accrual(
            AccrualType.TAXES, 8000.0, PaymentSchedule.QUARTERLY, description="State taxes"
        )

        # Both should be tracked
        tax_accruals = manager.get_accruals_by_type(AccrualType.TAXES)
        assert len(tax_accruals) == 2
        assert sum(a.amount for a in tax_accruals) == 28000.0

        # Payments should apply FIFO
        manager.process_payment(AccrualType.TAXES, 15000.0)
        assert tax_accruals[0].remaining_balance == 5000.0
        assert tax_accruals[1].remaining_balance == 8000.0


class TestFiscalYearAwareScheduling:
    """Test fiscal year-aware quarterly tax payment scheduling (Issue #277)."""

    def test_default_calendar_year_unchanged(self):
        """Default fiscal_year_end=12 produces same results as before."""
        manager = AccrualManager()  # defaults to fiscal_year_end=12
        assert manager.fiscal_year_end == 12
        assert manager._fiscal_year_start == 1  # January

        manager.current_period = 1  # February
        accrual = manager.record_expense_accrual(
            AccrualType.TAXES, 40000.0, PaymentSchedule.QUARTERLY
        )
        assert accrual.payment_dates == [3, 5, 8, 11]

    def test_default_calendar_year_tax_schedule(self):
        """Default fiscal year produces calendar-year tax schedule."""
        manager = AccrualManager()
        manager.current_period = 2
        schedule = manager.get_quarterly_tax_schedule(40000.0)
        assert [p for p, _ in schedule] == [3, 5, 8, 11]
        assert all(amt == 10000.0 for _, amt in schedule)

    def test_june_fiscal_year_quarterly_payments(self):
        """June FYE schedules payments in Oct, Dec, Mar, Jun."""
        manager = AccrualManager(fiscal_year_end=6)
        assert manager._fiscal_year_start == 7  # July

        # Start in July (period 6), first month of fiscal year
        manager.current_period = 6
        accrual = manager.record_expense_accrual(
            AccrualType.TAXES, 40000.0, PaymentSchedule.QUARTERLY
        )
        # Oct (9), Dec (11), Mar (14=next year month 2), Jun (17=next year month 5)
        assert accrual.payment_dates == [9, 11, 14, 17]

    def test_june_fiscal_year_tax_schedule(self):
        """June FYE tax schedule has correct periods."""
        manager = AccrualManager(fiscal_year_end=6)
        manager.current_period = 8  # September (3rd fiscal month)
        schedule = manager.get_quarterly_tax_schedule(100000.0)
        assert [p for p, _ in schedule] == [9, 11, 14, 17]
        assert all(amt == 25000.0 for _, amt in schedule)

    def test_march_fiscal_year_quarterly_payments(self):
        """March FYE schedules payments in Jul, Sep, Dec, Mar."""
        manager = AccrualManager(fiscal_year_end=3)
        assert manager._fiscal_year_start == 4  # April

        # Start in April (period 3), first month of fiscal year
        manager.current_period = 3
        accrual = manager.record_expense_accrual(
            AccrualType.TAXES, 20000.0, PaymentSchedule.QUARTERLY
        )
        # Jul (6), Sep (8), Dec (11), Mar (14=next year month 2)
        assert accrual.payment_dates == [6, 8, 11, 14]

    def test_march_fiscal_year_tax_schedule(self):
        """March FYE tax schedule has correct periods."""
        manager = AccrualManager(fiscal_year_end=3)
        manager.current_period = 5  # June (3rd fiscal month)
        schedule = manager.get_quarterly_tax_schedule(80000.0)
        assert [p for p, _ in schedule] == [6, 8, 11, 14]
        assert all(amt == 20000.0 for _, amt in schedule)

    def test_fiscal_year_second_simulation_year(self):
        """Fiscal year payment dates correct in year 2 of simulation."""
        manager = AccrualManager(fiscal_year_end=6)
        # Period 18 = July of year 1, start of second fiscal year
        manager.current_period = 18
        accrual = manager.record_expense_accrual(
            AccrualType.TAXES, 40000.0, PaymentSchedule.QUARTERLY
        )
        # FY starts at period 18 (month 6 of year 1)
        # Payments: 18+3=21, 18+5=23, 18+8=26, 18+11=29
        assert accrual.payment_dates == [21, 23, 26, 29]

    def test_fiscal_year_preserved_in_deepcopy(self):
        """Deep copy preserves fiscal_year_end setting."""
        import copy

        original = AccrualManager(fiscal_year_end=6)
        original.current_period = 8
        original.record_expense_accrual(AccrualType.TAXES, 10000.0, PaymentSchedule.QUARTERLY)

        copied = copy.deepcopy(original)
        assert copied.fiscal_year_end == 6
        assert copied._fiscal_year_start == 7
        assert copied.current_period == 8

        # New accruals on the copy should use the same fiscal year
        accrual = copied.record_expense_accrual(
            AccrualType.TAXES, 5000.0, PaymentSchedule.QUARTERLY
        )
        assert accrual.payment_dates == [9, 11, 14, 17]

    def test_payments_due_with_fiscal_year(self):
        """Payments due are correctly tracked with non-calendar fiscal year."""
        manager = AccrualManager(fiscal_year_end=6)
        manager.current_period = 6  # July, start of fiscal year
        manager.record_expense_accrual(AccrualType.TAXES, 40000.0, PaymentSchedule.QUARTERLY)

        # Check at October (period 9) - first payment should be due
        payments_due = manager.get_payments_due(period=9)
        assert AccrualType.TAXES in payments_due
        assert payments_due[AccrualType.TAXES] == 10000.0

        # Check at December (period 11) - two payments due
        payments_due = manager.get_payments_due(period=11)
        assert payments_due[AccrualType.TAXES] == 20000.0

    def test_explicit_fiscal_year_end_12(self):
        """Explicit fiscal_year_end=12 is identical to default."""
        default = AccrualManager()
        explicit = AccrualManager(fiscal_year_end=12)

        default.current_period = 2
        explicit.current_period = 2

        default_schedule = default.get_quarterly_tax_schedule(40000.0)
        explicit_schedule = explicit.get_quarterly_tax_schedule(40000.0)

        assert default_schedule == explicit_schedule
