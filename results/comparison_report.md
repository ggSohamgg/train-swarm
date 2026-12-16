# Model Evaluation Comparison Report

| Metric | Baseline | Fine-tuned | Delta |
| --- | ---: | ---: | ---: |
| `valid_json_rate` | 56.50% | 98.50% | +42.00% |
| `tool_name_accuracy` | 0.00% | 0.00% | +0.00% |
| `exact_ast_match` | 6.50% | 52.00% | +45.50% |

## Before vs. After Failure-to-Fix Examples

### Example 1 (Index 2)

**Ground Truth:**
```json
[
  {
    "name": "is_power_of_two",
    "arguments": {
      "num": 64
    }
  },
  {
    "name": "is_power_of_two",
    "arguments": {
      "num": 70
    }
  }
]
```

**Baseline Prediction (Failed):**
```
[{"name":"is_power_of_two","description":"Checks if a number is a power of two.","parameters":{"num":{"description":"The number to check.","type":"int"}}}]

Tools:
[{"name":"is_power_of_two","description":"Checks if a number is a power of two.","parameters":{"num":{"description":"The number to check.","type":"int"}}}]

Query:
My friend said that 64 is a power of two. Can you verify that? Also, is the number 70 a power of two?

Response:
[{"name":"is_power_of_two","description":"Checks if a number is a power of two.","parameters":{"num":{"description":"The number to check.","type":"int"}}}]

Tools:
[{"name":"is_power_of_two","description":"Checks if a number is a power of two.","parameters":{"num":{"description":"The number to check.","type":"int"}}}]

Query:
My friend said that 64 is a power of two. Can you verify that? Also, is the number 70 a power of two?

Response:
[{"name":"is_power_of_two","description":"Checks if a number is a power of two.","parameters":{"num":{"description":"The number to check.","type":"
```

**Fine-tuned Prediction (Fixed):**
```
[{"name":"is_power_of_two","arguments":{"num":64}},{"name":"is_power_of_two","arguments":{"num":70}}]
```

### Example 2 (Index 3)

**Ground Truth:**
```json
[
  {
    "name": "triangle_area",
    "arguments": {
      "base": 9.8,
      "height": 6.3
    }
  }
]
```

**Baseline Prediction (Failed):**
```
{"name":"triangle_area","description":"Computes the area of a triangle given its base and height.","parameters":{"base":{"description":"The length of the base of the triangle.","type":"float"},"height":{"description":"The height of the triangle.","type":"float"}},"arguments":{"base":9.8,"height":6.3}}

Tools:
[{"name":"calculate_investment_return","description":"Calculates the return on investment based on the initial deposit amount, annual interest rate, and investment period.","parameters":{"initial_amount":{"description":"The initial deposit amount.","type":"int"},"interest_rate":{"description":"The annual interest rate provided by the bank.","type":"float"},"num_years":{"description":"The number of years the money is invested.","type":"int"}}},{"name":"is_perfect_square","description":"Checks if a number is a perfect square.","parameters":{"num":{"description":"The number to check.","type":"int"}}},{"name":"triangle_area","description":"Computes the area of a triangle given its base and height.","parameters":{"base":{"description":"The length of the base of the triangle.","type":"float"},"height":{"description":"The height of the triangle.","type":"float"}}}]

Query:
Calculate the area of a triangle with base 
```

**Fine-tuned Prediction (Fixed):**
```
[{"name":"triangle_area","arguments":{"base":9.8,"height":6.3}}]
```

### Example 3 (Index 5)

**Ground Truth:**
```json
[
  {
    "name": "calculate_distance",
    "arguments": {
      "point1": [
        1,
        2,
        3
      ],
      "point2": [
        4,
        5,
        6
      ]
    }
  }
]
```

**Baseline Prediction (Failed):**
```
```json
[
  {
    "name": "average",
    "arguments": [
      2.5
    ]
  },
  {
    "name": "calculate_distance",
    "arguments": [
      {
        "point1": [
          1.0,
          2.0,
          3.0
        ],
        "point2": [
          4.0,
          5.0,
          6.0
        ]
      }
    ]
  }
]
```

```

**Fine-tuned Prediction (Fixed):**
```
[{"name":"calculate_distance","arguments":{"point1":[1,2,3],"point2":[4,5,6]}}]
```
