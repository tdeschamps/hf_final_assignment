"""
Math Tools - Safe calculation functions for mathematical agents
Clean, focused arithmetic and mathematical operations
"""

import math
import logging
from typing import Union, List, Dict, Any

logger = logging.getLogger(__name__)


class MathTools:
    """Safe mathematical calculation tools"""

    def basic_arithmetic(self, expression: str) -> Dict[str, Any]:
        """Safe basic arithmetic evaluation"""
        try:
            # Clean and validate expression
            cleaned = self._clean_expression(expression)
            if not cleaned:
                return {"error": "Invalid expression", "result": None}

            # Safe evaluation with restricted operations
            allowed_names = {
                "__builtins__": {},
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "pow": pow
            }

            result = eval(cleaned, allowed_names, {})

            return {
                "expression": expression,
                "cleaned": cleaned,
                "result": result,
                "type": "arithmetic"
            }

        except Exception as e:
            return {"error": str(e), "result": None}

    def percentage_calculation(self, part: float, whole: float) -> Dict[str, Any]:
        """Calculate percentage"""
        try:
            if whole == 0:
                return {"error": "Cannot divide by zero", "result": None}

            percentage = (part / whole) * 100
            return {
                "part": part,
                "whole": whole,
                "percentage": percentage,
                "formatted": f"{percentage:.2f}%",
                "type": "percentage"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def average(self, numbers: List[Union[int, float]]) -> Dict[str, Any]:
        """Calculate average of numbers"""
        try:
            if not numbers:
                return {"error": "Empty list", "result": None}

            avg = sum(numbers) / len(numbers)
            return {
                "numbers": numbers,
                "count": len(numbers),
                "sum": sum(numbers),
                "average": avg,
                "type": "average"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def compound_interest(self, principal: float, rate: float, time: float,
                         compounds_per_year: int = 1) -> Dict[str, Any]:
        """Calculate compound interest"""
        try:
            # A = P(1 + r/n)^(nt)
            amount = principal * (1 + rate/100/compounds_per_year) ** (compounds_per_year * time)
            interest = amount - principal

            return {
                "principal": principal,
                "rate": rate,
                "time": time,
                "compounds_per_year": compounds_per_year,
                "final_amount": amount,
                "interest_earned": interest,
                "type": "compound_interest"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def distance_formula(self, x1: float, y1: float, x2: float, y2: float) -> Dict[str, Any]:
        """Calculate distance between two points"""
        try:
            distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            return {
                "point1": (x1, y1),
                "point2": (x2, y2),
                "distance": distance,
                "type": "distance"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def quadratic_formula(self, a: float, b: float, c: float) -> Dict[str, Any]:
        """Solve quadratic equation ax² + bx + c = 0"""
        try:
            discriminant = b**2 - 4*a*c

            if discriminant < 0:
                return {
                    "a": a, "b": b, "c": c,
                    "discriminant": discriminant,
                    "solutions": "No real solutions",
                    "type": "quadratic"
                }
            elif discriminant == 0:
                x = -b / (2*a)
                return {
                    "a": a, "b": b, "c": c,
                    "discriminant": discriminant,
                    "solutions": [x],
                    "type": "quadratic"
                }
            else:
                x1 = (-b + math.sqrt(discriminant)) / (2*a)
                x2 = (-b - math.sqrt(discriminant)) / (2*a)
                return {
                    "a": a, "b": b, "c": c,
                    "discriminant": discriminant,
                    "solutions": [x1, x2],
                    "type": "quadratic"
                }
        except Exception as e:
            return {"error": str(e), "result": None}

    def trigonometry(self, angle: float, unit: str = "degrees") -> Dict[str, Any]:
        """Calculate trigonometric functions"""
        try:
            # Convert to radians if needed
            if unit == "degrees":
                angle_rad = math.radians(angle)
            else:
                angle_rad = angle

            return {
                "angle": angle,
                "unit": unit,
                "sin": math.sin(angle_rad),
                "cos": math.cos(angle_rad),
                "tan": math.tan(angle_rad),
                "type": "trigonometry"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def statistics(self, numbers: List[Union[int, float]]) -> Dict[str, Any]:
        """Calculate basic statistics"""
        try:
            if not numbers:
                return {"error": "Empty list", "result": None}

            sorted_nums = sorted(numbers)
            n = len(numbers)

            # Mean
            mean = sum(numbers) / n

            # Median
            if n % 2 == 0:
                median = (sorted_nums[n//2 - 1] + sorted_nums[n//2]) / 2
            else:
                median = sorted_nums[n//2]

            # Mode (simple implementation)
            from collections import Counter
            counts = Counter(numbers)
            max_count = max(counts.values())
            modes = [num for num, count in counts.items() if count == max_count]

            # Range
            range_val = max(numbers) - min(numbers)

            # Variance and Standard Deviation
            variance = sum((x - mean) ** 2 for x in numbers) / n
            std_dev = math.sqrt(variance)

            return {
                "numbers": numbers,
                "count": n,
                "mean": mean,
                "median": median,
                "mode": modes[0] if len(modes) == 1 else modes,
                "range": range_val,
                "min": min(numbers),
                "max": max(numbers),
                "variance": variance,
                "standard_deviation": std_dev,
                "type": "statistics"
            }
        except Exception as e:
            return {"error": str(e), "result": None}

    def _clean_expression(self, expression: str) -> str:
        """Clean mathematical expression for safe evaluation"""
        import re

        # Remove whitespace
        cleaned = expression.replace(" ", "")

        # Only allow numbers, basic operators, and parentheses
        if not re.match(r'^[0-9+\-*/.()]+$', cleaned):
            return ""

        # Check for balanced parentheses
        if cleaned.count('(') != cleaned.count(')'):
            return ""

        return cleaned
